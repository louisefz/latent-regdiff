import math

import torch
import torch.nn as nn


class DiffusionModel(nn.Module):
    """Unified diffusion model supporting all config variants.

    Args:
        latent_dim: Dimension of the latent space.
        hidden_dim: Transformer hidden dimension.
        depth: Number of transformer layers.
        heads: Number of attention heads.
        dropout: Dropout rate.
        max_seq_len: Max sequence length for positional embeddings.
        use_sinusoidal_time: Use sinusoidal (True) or MLP (False) time encoding.
        use_label_embedding: Whether to include label embeddings (benchmark1 variant).
    """

    def __init__(self, latent_dim=256, hidden_dim=1024, depth=12, heads=8,
                 dropout=0.1, max_seq_len=512,
                 use_sinusoidal_time=False, use_label_embedding=False):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.use_sinusoidal_time = use_sinusoidal_time
        self.use_label_embedding = use_label_embedding

        self.input_proj = nn.Linear(latent_dim, hidden_dim)

        if use_sinusoidal_time:
            self.time_proj = nn.Linear(hidden_dim, hidden_dim)
        else:
            self.time_mlp = nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

        self.pos_emb = nn.Embedding(max_seq_len, hidden_dim)

        if use_label_embedding:
            self.label_emb = nn.Embedding(2, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=heads, dropout=dropout, batch_first=True
        )
        self.encoder_uncond = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=heads, dropout=dropout, batch_first=True
        )
        self.decoder_cond = nn.TransformerDecoder(decoder_layer, num_layers=depth)

        self.output_proj = nn.Linear(hidden_dim, latent_dim)

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, 2),
        )

        self.null_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

    def sinusoidal_time_embedding(self, t, dim):
        device = t.device
        half_dim = dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros(t.shape[0], 1, device=device)], dim=1)
        return emb

    def time_embedding(self, t, B, L, device):
        if self.use_sinusoidal_time:
            t_emb = self.sinusoidal_time_embedding(t, self.hidden_dim)
            t_emb = self.time_proj(t_emb).unsqueeze(1)
        else:
            t_normalized = t.view(B, 1).float() / 1000.0
            t_emb = self.time_mlp(t_normalized).unsqueeze(1)
        return t_emb.repeat(1, L, 1).to(device)

    def forward(self, y_t, t, x_0=None, labels=None, training=True, drop_prob=0.2):
        B, L_y, _ = y_t.shape
        device = y_t.device

        y_proj = self.input_proj(y_t)
        y_proj += self.time_embedding(t, B, L_y, device)
        pos_y = torch.arange(L_y, device=device).unsqueeze(0).expand(B, L_y)
        y_proj += self.pos_emb(pos_y)
        y_proj = self.encoder_uncond(y_proj)

        if x_0 is None:
            mem = self.null_token.expand(B, 1, -1)
        else:
            B, L_x, _ = x_0.shape
            mem = self.input_proj(x_0)
            pos_x = torch.arange(L_x, device=device).unsqueeze(0).expand(B, L_x)
            mem += self.pos_emb(pos_x)

            if self.use_label_embedding and labels is not None:
                lbl_emb = self.label_emb(labels).unsqueeze(1)
                mem = mem + lbl_emb

        if training and drop_prob > 0.0 and x_0 is not None:
            use_null = (torch.rand(B, device=device) < drop_prob)
            if use_null.any():
                null_seq = self.null_token.expand(B, mem.size(1), -1)
                mem = torch.where(use_null.view(B, 1, 1), null_seq, mem)

        h = self.decoder_cond(tgt=y_proj, memory=mem)
        return self.output_proj(h)

    def cfg_eps_sampling(self, y_t, t, x_0, cfg_w, labels=None):
        with torch.no_grad():
            eps_u = self.forward(y_t, t, x_0=None, labels=None, training=False)
            if x_0 is None:
                return eps_u
            eps_c = self.forward(y_t, t, x_0=x_0, labels=labels, training=False)
            return eps_u + cfg_w * (eps_c - eps_u)

    def style_classifier(self, sampled_z_style, labels):
        if sampled_z_style.dim() == 3:
            sampled_z_style = sampled_z_style.mean(dim=1)
        style_logits = self.classifier(sampled_z_style)
        labels = labels.to(style_logits.device)
        return nn.functional.cross_entropy(style_logits, labels, reduction='mean')
