import os
import argparse

import torch
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from ..utils.loss_csv import csv_losses_vae


def frange_cycle_linear(n_iter, start=0.0, stop=1.0, n_cycle=4, ratio=0.5):
    L = np.ones(n_iter) * stop
    period = n_iter / n_cycle
    step = (stop - start) / (period * ratio)
    for c in range(n_cycle):
        v, i = start, 0
        while v <= stop and (int(i + c * period) < n_iter):
            L[int(i + c * period)] = v
            v += step
            i += 1
    return L


def train(epochs, start_epoch, model, dataloader_train, dataloader_val,
          optimizer, device, model_save_path, text_save_path, scheduler, config):
    """Unified VAE training loop.

    config keys used:
        mode, alpha, beta, start_printing_texts_epoch, start_saving_model_epoch,
        csv_file_loss, latent_dim, train_data_type, scheduler_step_per ("step"|"epoch")
    """
    scheduler_step_per = config.get("scheduler_step_per", "step")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_kl = 0.0
        total_recon = 0.0
        total_classifier = 0.0
        step = 0

        pbar = tqdm(dataloader_train, desc=f"Epoch {epoch + start_epoch}", leave=False)
        for batch in pbar:
            step += 1
            input_ids_enc = batch["input_id_enc"].to(device)
            attention_mask_enc = batch["attention_mask_enc"].to(device)
            input_ids_dec = batch["input_id_dec"].to(device)
            attention_mask_dec = batch["attention_mask_dec"].to(device)
            labels = batch["label"]
            target_mapping = {"src": 0, "tgt": 1}
            target_numeric = [target_mapping[label] for label in labels]

            optimizer.zero_grad()

            sampled_z, loss_kl, sampled_z_style = model.encode(
                input_ids_enc, attention_mask_enc, mode=config["mode"]
            )
            decoded_texts, loss_ce = model.decode(sampled_z, input_ids_dec, attention_mask_dec)
            loss_class = model.style_classification(sampled_z_style, target_numeric)

            alpha = float(config["alpha"])
            beta = float(config["beta"])
            loss = loss_ce + alpha * loss_kl + beta * loss_class

            loss.backward()
            optimizer.step()

            if scheduler_step_per == "step":
                scheduler.step()

            pbar.set_description(
                f"Epoch {epoch + start_epoch} | Step {step} | "
                f"Loss: {loss.item():.4f} | CE: {loss_ce:.4f} | "
                f"KL: {loss_kl:.4f} | Class: {loss_class:.4f}"
            )

            total_loss += loss.item()
            total_recon += loss_ce.item()
            total_kl += loss_kl.item()
            total_classifier += loss_class.item()

        if scheduler_step_per == "epoch":
            scheduler.step()

        avg_loss = total_loss / len(dataloader_train)
        avg_recon = total_recon / len(dataloader_train)
        avg_kl = total_kl / len(dataloader_train)
        avg_classifier = total_classifier / len(dataloader_train)
        print(
            f"Epoch {epoch + start_epoch} | "
            f"Total: {avg_loss:.4f} | KL: {avg_kl:.4f} | "
            f"CE: {avg_recon:.4f} | Classifier: {avg_classifier:.4f}"
        )

        # Validation
        model.eval()
        total_loss_val = 0.0
        total_kl_val = 0.0
        total_recon_val = 0.0
        total_classifier_val = 0.0
        decoded_records = []

        with torch.no_grad():
            for batch in tqdm(dataloader_val, desc=f"Val {epoch + start_epoch}", leave=False):
                input_ids_enc = batch["input_id_enc"].to(device)
                attention_mask_enc = batch["attention_mask_enc"].to(device)
                input_ids_dec = batch["input_id_dec"].to(device)
                attention_mask_dec = batch["attention_mask_dec"].to(device)
                labels = batch["label"]
                target_mapping = {"src": 0, "tgt": 1}
                label_numeric = [target_mapping[label] for label in labels]

                sampled_z, loss_kl, sampled_z_style = model.encode(
                    input_ids_enc, attention_mask_enc, mode=config["mode"]
                )
                decoded_texts, loss_ce = model.decode(sampled_z, input_ids_dec, attention_mask_dec)
                loss_class = model.style_classification(sampled_z_style, label_numeric)

                alpha = float(config["alpha"])
                beta = float(config["beta"])
                loss = loss_ce + alpha * loss_kl + beta * loss_class

                total_loss_val += loss.item()
                total_recon_val += loss_ce.item()
                total_kl_val += loss_kl.item()
                total_classifier_val += loss_class.item()

                if epoch + start_epoch > config["start_printing_texts_epoch"]:
                    for src, dec, lbl in zip(batch["source_text"], decoded_texts, labels):
                        print(f"Source: {src}")
                        print(f"Decoded: {dec}")
                        print(f"Label: {lbl}\n")
                        decoded_records.append({
                            'source': src, 'decoded': dec, 'label': lbl
                        })

        avg_loss_val = total_loss_val / len(dataloader_val)
        avg_recon_val = total_recon_val / len(dataloader_val)
        avg_kl_val = total_kl_val / len(dataloader_val)
        avg_classifier_val = total_classifier_val / len(dataloader_val)
        print(
            f"Validation | Total: {avg_loss_val:.4f} | KL: {avg_kl_val:.4f} | "
            f"CE: {avg_recon_val:.4f} | Classifier: {avg_classifier_val:.4f}"
        )

        df = pd.DataFrame(decoded_records)
        csv_path = os.path.join(text_save_path, f"epoch_{epoch}_decoded_texts.csv")
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')

        csv_losses_vae(
            csv_file=config["csv_file_loss"],
            epoch=epoch + start_epoch,
            train_total=avg_loss,
            train_vae_kl=avg_kl,
            train_ce=avg_recon,
            train_classifier=avg_classifier,
            val_total=avg_loss_val,
            val_vae_kl=avg_kl_val,
            val_ce=avg_recon_val,
            val_classifier=avg_classifier_val,
        )

        if (epoch + start_epoch + 1) >= config["start_saving_model_epoch"]:
            model_save_name = (
                f'model_seperate_epoch_{epoch + start_epoch}'
                f'_{config["latent_dim"]}_{config["train_data_type"]}.pth'
            )
            save_path = os.path.join(model_save_path, model_save_name)
            torch.save({
                'epoch': epoch + start_epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, save_path)
            print(f"Model saved at {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--gpu_id", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None,
                        choices=["formality", "authorship", "sentiment"])
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    if args.gpu_id is not None:
        config["gpu_id"] = args.gpu_id

    os.environ["CUDA_VISIBLE_DEVICES"] = config['gpu_id']
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(torch.cuda.device_count())
    print(torch.cuda.get_device_name(0))

    learning_rate = float(config["learning_rate"])
    if args.learning_rate is not None:
        learning_rate = args.learning_rate
    weight_decay = float(config["weight_decay"])
    num_epochs = config["num_epochs"]
    if args.num_epochs is not None:
        num_epochs = args.num_epochs
    latent_dim = config["latent_dim"]

    from ..data.dataset_paths import get_dataset_paths
    from ..data.preprocessing import load_src_tgt_files, create_vae_merged_df
    from ..data.datasets import VAEDataset

    dataset_name = args.dataset if args.dataset is not None else "sentiment"
    paths = get_dataset_paths(dataset_name)

    src_train, tgt_train = load_src_tgt_files(paths["src_train"], paths["tgt_train"], 'train')
    src_val, tgt_val = load_src_tgt_files(paths["src_val"], paths["tgt_val"], 'valid')

    import pandas as pd
    df_train = pd.DataFrame({'src_data': src_train, 'tgt_data': tgt_train})
    df_val = pd.DataFrame({'src_data': src_val, 'tgt_data': tgt_val})

    merged_df_train = create_vae_merged_df(df_train)
    merged_df_val = create_vae_merged_df(df_val)

    if config.get("train_data_type", 1) == 0:
        merged_df_train = merged_df_train.sample(n=100000, random_state=42)

    from transformers import AutoTokenizer
    tokenizer_encoder = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    tokenizer_decoder = AutoTokenizer.from_pretrained("openai-community/gpt2")

    from torch.utils.data import DataLoader
    train_ds = VAEDataset(merged_df_train, tokenizer_encoder, tokenizer_decoder)
    val_ds = VAEDataset(merged_df_val, tokenizer_encoder, tokenizer_decoder)

    batch_si = 128
    if args.batch_size is not None:
        batch_si = args.batch_size
    train_loader = DataLoader(train_ds, batch_size=batch_si, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_si, shuffle=False)

    vae_class_name = config.get("vae_class", "VAE")
    from ..models.vae import VAE, VAESimple
    vae_cls = VAE if vae_class_name == "VAE" else VAESimple
    model = vae_cls(
        latent_dim=latent_dim,
        tokenizer_encoder=tokenizer_encoder,
        tokenizer_decoder=tokenizer_decoder,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Number of parameters: {num_params:,}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    start_epoch = 0

    from transformers import get_cosine_schedule_with_warmup
    total_training_steps = len(train_loader) * num_epochs
    num_warmup_steps = int(0.05 * total_training_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=total_training_steps,
    )

    model_path = config["model_saving_path"]
    text_path = config["text_path"]
    os.makedirs(model_path, exist_ok=True)
    os.makedirs(text_path, exist_ok=True)

    train(num_epochs, start_epoch, model, train_loader, val_loader,
          optimizer, device, model_path, text_path, scheduler, config)


if __name__ == '__main__':
    main()
