import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class VAEOutput:
    z_latent: torch.Tensor
    z_sample_enc: torch.Tensor
    recons_outputs: torch.Tensor
    loss: torch.Tensor
    loss_ce: torch.Tensor
    loss_kl: torch.Tensor
    loss_classifier: torch.Tensor
    texts: list


class VAEBase(nn.Module):
    """Shared base for VAE and VAESimple. State-dict keys are checkpoint-compatible."""

    def __init__(self, num_classes=2, latent_dim=1024,
                 tokenizer_encoder=None, tokenizer_decoder=None):
        super().__init__()
        from transformers import BertModel, GPT2LMHeadModel

        self.tokenizer_encoder = tokenizer_encoder
        self.tokenizer_decoder = tokenizer_decoder

        self.encoder = BertModel.from_pretrained("google-bert/bert-base-uncased")
        self.decoder = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")

        self.tokenizer_decoder.pad_token = self.tokenizer_decoder.eos_token
        self.decoder.config.pad_token_id = self.tokenizer_decoder.pad_token_id

        self.encoder_hidden_dim = self.encoder.config.hidden_size
        self.decoder_hidden_dim = self.decoder.config.hidden_size
        self.latent_dim = latent_dim

        self.mu_layer = nn.Linear(self.encoder_hidden_dim, self.latent_dim)
        self.logvar_layer = nn.Linear(self.encoder_hidden_dim, self.latent_dim)
        self.latent_to_gptdim = nn.Linear(self.latent_dim, self.decoder_hidden_dim)

        self.num_classes = num_classes
        self.classifier = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim),
            nn.ReLU(),
            nn.Linear(self.latent_dim, self.num_classes),
        )

        self.c_layer = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=1, bias=False)
        self.loss_fct = nn.CrossEntropyLoss()

    def reparameterize(self, mean, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps.mul(std).add_(mean)

    def encode(self, input_ids_enc, atten_mask_enc, mode="VAE"):
        hidden_state_enc = self.encoder(input_ids_enc, atten_mask_enc).last_hidden_state

        if mode == "VAE":
            mean = self.mu_layer(hidden_state_enc)
            log_var = self.logvar_layer(hidden_state_enc)
            sampled_z = self.reparameterize(mean, log_var)
            sampled_z_style = sampled_z.mean(dim=1)

            kl_per_dim = 0.5 * (mean.pow(2) + log_var.exp() - log_var - 1)
            kl = kl_per_dim.sum(dim=-1)
            kl = kl.mean(dim=-1)
            kl_loss = kl.mean()

        elif mode == "AE":
            sampled_z = self.mu_layer(hidden_state_enc)
            sampled_z_style = sampled_z.mean(dim=1)
            kl_loss = torch.tensor(0.0, device=sampled_z.device)

        elif mode == "encoder-decoder":
            sampled_z = hidden_state_enc
            sampled_z_style = sampled_z.mean(dim=1)
            kl_loss = torch.tensor(0.0, device=sampled_z.device)

        return sampled_z, kl_loss, sampled_z_style

    def decode(self, sampled_z, input_ids_dec, atten_mask_dec, sampled_z_style=None, labels=None):
        sampled_z_gpt2 = self.latent_to_gptdim(sampled_z)
        sampled_h_gpt2 = sampled_z_gpt2.unsqueeze(1)

        seq_z = self.decoder.transformer.wte(input_ids_dec)
        seq_z[:, :sampled_z_gpt2.shape[1], :] = sampled_z_gpt2

        recons_outputs = self.decoder.transformer(inputs_embeds=seq_z, attention_mask=atten_mask_dec)

        h = recons_outputs.last_hidden_state
        h = torch.stack([h, sampled_z_gpt2], dim=1)
        h = self.c_layer(h)
        logits = self.decoder.lm_head(h)
        logits = logits.squeeze(1)

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids_dec[..., 1:].contiguous()
        loss_ce = self.loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        logits = logits.squeeze(1)
        token_ids = torch.argmax(logits, dim=-1)
        decoded_texts = self.tokenizer_decoder.batch_decode(token_ids, skip_special_tokens=True)

        return decoded_texts, loss_ce

    def style_classification(self, sampled_z_style, labels):
        z_pred_label = self.classifier(sampled_z_style)
        labels = torch.as_tensor(labels, dtype=torch.long, device=z_pred_label.device)
        loss_class = nn.functional.cross_entropy(z_pred_label, labels, reduction='mean')
        return loss_class

    def decode_sampling_diff(self, sampled_z, input_ids_dec, atten_mask_dec):
        sampled_z_gpt2 = self.latent_to_gptdim(sampled_z)

        seq_z = self.decoder.transformer.wte(input_ids_dec)
        seq_z[:, :sampled_z_gpt2.shape[1], :] = sampled_z_gpt2

        recons_outputs = self.decoder.transformer(inputs_embeds=seq_z, attention_mask=atten_mask_dec)

        h = recons_outputs.last_hidden_state
        h = torch.stack([h, sampled_z_gpt2], dim=1)
        h = self.c_layer(h)
        logits = self.decoder.lm_head(h)
        logits = logits.squeeze(1)

        token_ids = torch.argmax(logits, dim=-1)
        decoded_texts = self.tokenizer_decoder.batch_decode(token_ids, skip_special_tokens=True)
        return decoded_texts


class VAE(VAEBase):
    """Full VAE with AR/NAR decoder and optimized AR decoding with KV cache."""

    def decoder_ar_nar(self, sampled_z, input_ids_dec, atten_mask_dec,
                       sampled_z_style=None, labels=None, is_ar=True):
        if is_ar:
            seq_z = self.decoder.transformer.wte(input_ids_dec)
            recons_outputs = self.decoder.transformer(
                inputs_embeds=seq_z,
                attention_mask=atten_mask_dec,
                use_cache=False,
            )
            h = recons_outputs.last_hidden_state
            logits = self.decoder.lm_head(h)

            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = input_ids_dec[..., 1:].contiguous()
            loss = self.loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
        else:
            pos_emb = self.decoder.transformer.wpe(
                torch.arange(input_ids_dec.size(1)).to(input_ids_dec.device)
            )
            mask_token_emb = self.decoder.transformer.wte(
                torch.full_like(input_ids_dec, fill_value=self.mask_id)
            )
            seq_z = mask_token_emb + pos_emb
            full_attn = torch.ones_like(atten_mask_dec)

            recons_outputs = self.decoder.transformer(
                inputs_embeds=seq_z,
                attention_mask=full_attn,
                use_cache=False,
            )
            h = recons_outputs.last_hidden_state
            logits = self.decoder.lm_head(h)

            loss = self.loss_fct(
                logits.view(-1, logits.size(-1)),
                input_ids_dec.view(-1),
            )
        return loss

    def decode_sampling_diff_fully_AR_optimized(
        self,
        sampled_z,
        max_length=50,
        temperature=1.0,
        top_k=50,
        top_p=0.95,
        repetition_penalty=1.2,
        source_texts=None,
        debug=False,
    ):
        """Optimized AR decoding with KV cache and dedup post-processing."""
        from ..utils.text_postprocess import clean_ar_texts

        batch_size = sampled_z.shape[0]
        device = sampled_z.device

        sampled_z_gpt2 = self.latent_to_gptdim(sampled_z)
        seq_len_z = sampled_z_gpt2.shape[1]

        bos_token_id = self.tokenizer_decoder.eos_token_id
        generated_ids = torch.full(
            (batch_size, seq_len_z + 1), bos_token_id, dtype=torch.long, device=device
        )

        outputs = self.decoder.transformer(
            inputs_embeds=sampled_z_gpt2,
            use_cache=True,
            return_dict=True,
        )

        h = outputs.last_hidden_state
        past_key_values = outputs.past_key_values

        h_combined = torch.stack([h, sampled_z_gpt2], dim=1)
        h_combined = self.c_layer(h_combined).squeeze(1)
        logits = self.decoder.lm_head(h_combined)

        predicted_tokens = torch.argmax(logits, dim=-1)
        generated_ids[:, 1:seq_len_z + 1] = predicted_tokens

        if debug:
            print(f"[Step1] BOS: {bos_token_id}, predicted: {predicted_tokens[0].tolist()}")

        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        z_last = sampled_z_gpt2[:, -1:, :]

        for step in range(max_length):
            last_token = generated_ids[:, -1:]
            last_token_emb = self.decoder.transformer.wte(last_token)

            outputs = self.decoder.transformer(
                inputs_embeds=last_token_emb,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )

            h_new = outputs.last_hidden_state
            past_key_values = outputs.past_key_values

            h_combined = torch.stack([h_new, z_last], dim=1)
            h_combined = self.c_layer(h_combined).squeeze(1)
            logits = self.decoder.lm_head(h_combined)

            next_token_logits = logits[:, 0, :]

            latent_end_pos = seq_len_z + 1
            if repetition_penalty != 1.0 and generated_ids.shape[1] > latent_end_pos:
                for i in range(batch_size):
                    for prev_token in set(generated_ids[i, latent_end_pos:].tolist()):
                        next_token_logits[i, prev_token] /= repetition_penalty

                    recent_window = min(5, generated_ids.shape[1] - latent_end_pos)
                    if recent_window > 0:
                        recent_tokens = generated_ids[i, -recent_window:].tolist()
                        for tok in recent_tokens:
                            next_token_logits[i, tok] /= (repetition_penalty * 2.0)

                    if generated_ids.shape[1] >= latent_end_pos + 2:
                        last_two = generated_ids[i, -2:].tolist()
                        if len(last_two) == 2 and last_two[0] == last_two[1]:
                            next_token_logits[i, last_two[0]] = float('-inf')
                        if generated_ids.shape[1] >= latent_end_pos + 3:
                            last_three = generated_ids[i, -3:].tolist()
                            if len(set(last_three)) == 1:
                                next_token_logits[i, last_three[0]] = float('-inf')

            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature

            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')

            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = float('-inf')

            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            if hasattr(self.tokenizer_decoder, 'eos_token_id') and self.tokenizer_decoder.eos_token_id is not None:
                eos_id = self.tokenizer_decoder.eos_token_id
                next_token = torch.where(
                    finished.unsqueeze(1),
                    torch.full_like(next_token, eos_id),
                    next_token,
                )
                finished = finished | (next_token.squeeze(1) == eos_id)

            generated_ids = torch.cat([generated_ids, next_token], dim=1)
            if finished.all():
                break

        decoded_texts = self.tokenizer_decoder.batch_decode(generated_ids, skip_special_tokens=True)
        cleaned_texts = clean_ar_texts(decoded_texts)

        if debug:
            print(f"[Final] length: {generated_ids.shape[1]}, text: {cleaned_texts[0]}")

        return cleaned_texts


class VAESimple(VAEBase):
    """Simplified VAE without AR decoding (no cluster variant)."""
    pass
