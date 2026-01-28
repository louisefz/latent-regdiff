import os
import argparse
import time

import torch
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--gpu_id", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None,
                        choices=["formality", "authorship", "sentiment"])
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--diffusion_checkpoint", type=str, default=None)
    parser.add_argument("--output_csv", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    if args.gpu_id is not None:
        config["gpu_id"] = args.gpu_id
    if args.diffusion_checkpoint is not None:
        config["diffusion_checkpoint"] = args.diffusion_checkpoint

    os.environ["CUDA_VISIBLE_DEVICES"] = config["gpu_id"]
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(torch.cuda.device_count())
    print(torch.cuda.get_device_name(0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    latent_dim = config["latent_dim"]

    # Data loading
    from ..data.dataset_paths import get_dataset_paths
    from ..data.preprocessing import load_src_tgt_files, create_diffusion_pairs
    from ..data.datasets import DiffusionStyleDataset

    dataset_name = args.dataset or "sentiment"
    paths = get_dataset_paths(dataset_name)
    src_val, tgt_val = load_src_tgt_files(paths["src_val"], paths["tgt_val"], 'valid')
    df_val = create_diffusion_pairs(src_val, tgt_val)

    # Subsample validation: 300 per label
    label_0 = df_val[df_val['label'] == 0].sample(n=min(300, (df_val['label'] == 0).sum()), random_state=42)
    label_1 = df_val[df_val['label'] == 1].sample(n=min(300, (df_val['label'] == 1).sum()), random_state=42)
    val_diff = pd.concat([label_0, label_1], ignore_index=True)
    print(f"Val samples: {len(val_diff)} (label 0: {(val_diff['label'] == 0).sum()}, label 1: {(val_diff['label'] == 1).sum()})")

    from transformers import AutoTokenizer
    tokenizer_encoder = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    tokenizer_decoder = AutoTokenizer.from_pretrained("openai-community/gpt2")

    from torch.utils.data import DataLoader
    val_ds = DiffusionStyleDataset(val_diff, tokenizer_encoder, max_length=50)
    batch_si = 128
    if args.batch_size is not None:
        batch_si = args.batch_size
    val_loader = DataLoader(val_ds, batch_size=batch_si, shuffle=True)

    # Load VAE
    vae_class_name = config.get("vae_class", "VAE")
    from ..models.vae import VAE, VAESimple
    vae_cls = VAE if vae_class_name == "VAE" else VAESimple
    VAE_model = vae_cls(
        latent_dim=latent_dim,
        tokenizer_encoder=tokenizer_encoder,
        tokenizer_decoder=tokenizer_decoder,
    ).to(device)
    ckpt = torch.load(config["VAE_checkpoint"], map_location='cpu')
    VAE_model.load_state_dict(ckpt['model_state_dict'])
    VAE_model.eval()
    for p in VAE_model.parameters():
        p.requires_grad_(False)

    # Diffusion schedule & model
    from ..models.diffusion_schedule import DiffusionSchedule, p_sample_loop_ddpm, p_sample_loop_ddim
    from ..models.diffusion_model import DiffusionModel

    schedule = DiffusionSchedule(T=config["T"], device=device)
    model = DiffusionModel(
        latent_dim=latent_dim,
        hidden_dim=config["hidden_dim"],
        depth=config["depth"],
        heads=config["heads"],
        use_sinusoidal_time=config.get("use_sinusoidal_time", False),
        use_label_embedding=config.get("use_label_embedding", False),
    ).to(device)

    diff_ckpt = torch.load(config["diffusion_checkpoint"], map_location=device)
    model.load_state_dict(diff_ckpt['model_state_dict'])
    model.eval()

    prediction_type = config.get("prediction_type", "velocity")
    sampler = config.get("sampler", "ddim")
    cfg_w = config.get("cfg_w", 0.3)
    use_ar_decode = config.get("use_ar_decode", True)

    all_texts = []
    all_labels = []
    all_sources = []
    all_references = []

    time_encode = []
    time_diffusion = []
    time_nar = []
    time_ar = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Inference", leave=False):
            x_diff_ids = batch['X_diff_input_ids'].to(device)
            x_diff_attn = batch['X_diff_attention_mask'].to(device)
            y_diff_ids = batch['y_diff_input_ids'].to(device)
            y_diff_attn = batch['y_diff_attention_mask'].to(device)
            labels = batch['labels'].to(device)
            X_diff_text = batch['X_text_diff']
            y_diff_text = batch['y_text_diff']

            # Step 1: VAE Encoding
            t_start = time.time()
            x_0, _, _ = VAE_model.encode(x_diff_ids, x_diff_attn)
            y_0, _, _ = VAE_model.encode(y_diff_ids, y_diff_attn)
            time_encode.append(time.time() - t_start)

            # Step 2: Diffusion Sampling
            shape = y_0.shape
            t_start = time.time()
            if sampler == "ddpm":
                samples = p_sample_loop_ddpm(
                    model, schedule, x_0, shape, cfg_w=cfg_w,
                    prediction_type=prediction_type,
                )
            else:
                samples = p_sample_loop_ddim(
                    model, schedule, x_0, shape, cfg_w=cfg_w,
                    ddim_steps=config.get("ddim_steps", 50),
                    eta=config.get("ddim_eta", 0.0),
                    prediction_type=prediction_type,
                )
            time_diffusion.append(time.time() - t_start)

            # Step 3: NAR decoding
            t_start = time.time()
            texts_nar = VAE_model.decode_sampling_diff(samples, y_diff_ids, y_diff_attn)
            time_nar.append(time.time() - t_start)

            # Step 4: AR decoding (optional)
            if use_ar_decode and hasattr(VAE_model, 'decode_sampling_diff_fully_AR_optimized'):
                t_start = time.time()
                text_ar = VAE_model.decode_sampling_diff_fully_AR_optimized(
                    samples,
                    max_length=config.get("ar_max_length", 10),
                    temperature=config.get("ar_temperature", 0.1),
                    top_k=config.get("ar_top_k", 5),
                    top_p=config.get("ar_top_p", 0.95),
                    source_texts=X_diff_text,
                    debug=False,
                )
                time_ar.append(time.time() - t_start)
                texts = text_ar
            else:
                texts = texts_nar

            all_labels.extend(labels.cpu().tolist())
            all_texts.extend(texts)
            all_sources.extend(X_diff_text)
            all_references.extend(y_diff_text)

            for src, ref, dec, lbl in zip(X_diff_text, y_diff_text, texts, labels):
                print(f"Source: {src}")
                print(f"Reference: {ref}")
                print(f"Decoded: {dec}")
                print(f"Label: {lbl.item()}")
                print("-" * 50)

    # Time statistics
    print("\n" + "=" * 70)
    print("Inference Time Report")
    print("=" * 70)

    def print_time_stats(time_list, step_name):
        if not time_list:
            return 0.0
        arr = np.array(time_list)
        bs = val_loader.batch_size
        mean_batch = arr.mean()
        std_batch = arr.std()
        mean_sample = mean_batch / bs
        print(f"\n{step_name}:")
        print(f"  Per batch: {mean_batch:.4f}s +/- {std_batch:.4f}s")
        print(f"  Per sample: {mean_sample:.4f}s")
        print(f"  Throughput: {1 / mean_sample:.2f} samples/sec")
        return mean_sample

    time_per_sample = {}
    time_per_sample['encode'] = print_time_stats(time_encode, "Step 1: VAE Encoding")
    time_per_sample['diffusion'] = print_time_stats(time_diffusion, "Step 2: Diffusion Sampling")
    time_per_sample['nar'] = print_time_stats(time_nar, "Step 3: NAR Decoding")
    time_per_sample['ar'] = print_time_stats(time_ar, "Step 4: AR Decoding")

    total_time = sum(time_per_sample.values())
    print(f"\n{'=' * 70}")
    print(f"Total per sample: {total_time:.4f}s")
    if total_time > 0:
        print(f"Total throughput: {1 / total_time:.2f} samples/sec")
    print(f"{'=' * 70}")

    print(f"\nTime breakdown:")
    for name, t in time_per_sample.items():
        pct = (t / total_time * 100) if total_time > 0 else 0
        print(f"  {name}: {pct:.1f}%")
    print("=" * 70 + "\n")

    # Save results
    output_csv = args.output_csv or config.get("diff_inference_decode_text", ".") + "/inference_results.csv"
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df = pd.DataFrame({
        "source": all_sources,
        "reference": all_references,
        "decoded": all_texts,
        "label": all_labels,
    })
    df.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"Results saved to {output_csv}")


if __name__ == '__main__':
    main()
