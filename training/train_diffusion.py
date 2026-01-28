import os
import argparse

import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from ..utils.logging_utils import create_logger


def train_diffusion(config, model, VAE_model, schedule, train_loader, val_loader,
                    optimizer, scheduler, device, logger):
    """Unified diffusion training loop.

    Config keys:
        T, drop_prob, style_loss_weight, prediction_type ("velocity"|"noise"),
        use_style_loss, use_label_embedding, start_step, start_epoch,
        log_interval, log_interval_eval, save_interval, experiment_dir
    """
    T = config["T"]
    prediction_type = config.get("prediction_type", "velocity")
    use_style_loss = config.get("use_style_loss", True)
    use_label_embedding = config.get("use_label_embedding", False)
    style_loss_weight = float(config.get("style_loss_weight", 10))
    drop_prob = config.get("drop_prob", 0.2)

    global_step = config.get("start_step", 0)
    start_epoch = config.get("start_epoch", 0)
    log_interval = config.get("log_interval", 100)
    log_interval_eval = config.get("log_interval_eval", 1000)
    save_interval = config.get("save_interval", 5000)
    num_epochs = config.get("num_train_epochs", 5000)

    experiment_dir = config["experiment_dir"]
    checkpoint_dir = f"{experiment_dir}/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(num_epochs):
        pbar = tqdm(train_loader)
        for batch in pbar:
            x_diff_ids = batch['X_diff_input_ids'].to(device)
            x_diff_attn = batch['X_diff_attention_mask'].to(device)
            y_diff_ids = batch['y_diff_input_ids'].to(device)
            y_diff_attn = batch['y_diff_attention_mask'].to(device)
            labels = batch['labels'].to(device).long()
            labels_swap = 1 - labels

            with torch.no_grad():
                x_0, _, _ = VAE_model.encode(x_diff_ids, x_diff_attn)
                y_0, _, _ = VAE_model.encode(y_diff_ids, y_diff_attn)

            model.train()
            t = torch.randint(0, T, (y_0.shape[0],), device=device)
            noise = torch.randn_like(y_0)
            y_t = schedule.q_sample(y_0, t, noise)

            if prediction_type == "velocity":
                v_t = schedule.get_v(y_0, noise, t)
                fwd_labels = labels if use_label_embedding else None
                pred_v_t = model.forward(
                    y_t, t, x_0=x_0, labels=fwd_labels,
                    training=True, drop_prob=drop_prob
                )
                loss_v = F.mse_loss(pred_v_t, v_t)

                y_0_pred = schedule.predict_x0_from_v(y_t, pred_v_t, t)
                loss_y_0 = F.mse_loss(y_0_pred, y_0)
                noise_t_pred = schedule.predict_noise_from_v(y_t, pred_v_t, t)
                loss_noise_t = F.mse_loss(noise_t_pred, noise)

                loss = loss_v
            else:
                fwd_labels = labels if use_label_embedding else None
                pred_noise = model.forward(
                    y_t, t, x_0=x_0, labels=fwd_labels,
                    training=True, drop_prob=drop_prob
                )
                loss_v = F.mse_loss(pred_noise, noise)
                loss_noise_t = loss_v
                loss_y_0 = torch.tensor(0.0, device=device)
                loss = loss_v

            if use_style_loss:
                if prediction_type == "velocity":
                    style_pred = y_0_pred.mean(dim=1)
                else:
                    x_0_pred = schedule.predict_x0_from_noise(y_t, pred_noise, t)
                    style_pred = x_0_pred.mean(dim=1)
                style = y_0.mean(dim=1)
                loss_style_gold = VAE_model.style_classification(style, labels)
                loss_style_pred = VAE_model.style_classification(style_pred, labels_swap)
                loss = loss + style_loss_weight * loss_style_pred
            else:
                loss_style_gold = torch.tensor(0.0, device=device)
                loss_style_pred = torch.tensor(0.0, device=device)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            global_step += 1

            pbar.set_description(
                f"Epoch {epoch + start_epoch} "
                f"Vt {loss_v.item():.4f} "
                f"Noise {loss_noise_t.item():.4f} "
                f"SG {loss_style_gold.item():.4f} "
                f"SP {loss_style_pred.item():.4f} "
                f"Y0 {loss_y_0.item():.4f}"
            )

            if global_step % log_interval == 0:
                torch.cuda.synchronize()
                logger.info(
                    f"[Epoch {epoch + start_epoch} | Step {global_step}] "
                    f"Vt {loss_v.item():.4f} Noise {loss_noise_t.item():.4f} "
                    f"SG {loss_style_gold.item():.4f} SP {loss_style_pred.item():.4f} "
                    f"Y0 {loss_y_0.item():.4f}"
                )

            if global_step % log_interval_eval == 0:
                _validate(
                    model, VAE_model, schedule, val_loader, device,
                    config, global_step, epoch, start_epoch, logger,
                    checkpoint_dir, save_interval, optimizer, scheduler,
                )


def _validate(model, VAE_model, schedule, val_loader, device, config,
              global_step, epoch, start_epoch, logger,
              checkpoint_dir, save_interval, optimizer, scheduler):
    T = config["T"]
    prediction_type = config.get("prediction_type", "velocity")
    use_style_loss = config.get("use_style_loss", True)
    use_label_embedding = config.get("use_label_embedding", False)
    drop_prob = config.get("drop_prob", 0.2)
    style_loss_weight = float(config.get("style_loss_weight", 10))

    model.eval()
    with torch.no_grad():
        val_loss_v = 0.0
        val_loss = 0.0
        val_noise_t = 0.0
        val_y_0 = 0.0
        val_style_gold = 0.0
        val_style_pred = 0.0

        for val_batch in val_loader:
            x_diff_ids = val_batch['X_diff_input_ids'].to(device)
            x_diff_attn = val_batch['X_diff_attention_mask'].to(device)
            y_diff_ids = val_batch['y_diff_input_ids'].to(device)
            y_diff_attn = val_batch['y_diff_attention_mask'].to(device)
            labels = val_batch['labels'].to(device).long()
            labels_swap = 1 - labels

            x_0, _, _ = VAE_model.encode(x_diff_ids, x_diff_attn)
            y_0, _, _ = VAE_model.encode(y_diff_ids, y_diff_attn)

            t = torch.randint(0, T, (y_0.shape[0],), device=device)
            noise = torch.randn_like(y_0)
            y_t = schedule.q_sample(y_0, t, noise)

            if prediction_type == "velocity":
                v_t = schedule.get_v(y_0, noise, t)
                fwd_labels = labels if use_label_embedding else None
                pred_v_t = model.forward(
                    y_t, t, x_0=x_0, labels=fwd_labels,
                    training=True, drop_prob=drop_prob
                )
                y_0_pred = schedule.predict_x0_from_v(y_t, pred_v_t, t)
                noise_t_pred = schedule.predict_noise_from_v(y_t, pred_v_t, t)

                val_loss_v += F.mse_loss(pred_v_t, v_t).item()
                val_noise_t += F.mse_loss(noise_t_pred, noise).item()
                val_y_0 += F.mse_loss(y_0_pred, y_0).item()
            else:
                fwd_labels = labels if use_label_embedding else None
                pred_noise = model.forward(
                    y_t, t, x_0=x_0, labels=fwd_labels,
                    training=True, drop_prob=drop_prob
                )
                val_loss_v += F.mse_loss(pred_noise, noise).item()
                val_noise_t += F.mse_loss(pred_noise, noise).item()

            if use_style_loss:
                style = y_0.mean(dim=1)
                if prediction_type == "velocity":
                    style_pred = y_0_pred.mean(dim=1)
                else:
                    x_0_pred = schedule.predict_x0_from_noise(y_t, pred_noise, t)
                    style_pred = x_0_pred.mean(dim=1)
                loss_sg = VAE_model.style_classification(style, labels)
                loss_sp = VAE_model.style_classification(style_pred, labels_swap)
                val_style_gold += loss_sg.item()
                val_style_pred += loss_sp.item()
                val_loss += val_loss_v + style_loss_weight * loss_sp.item()

        n = len(val_loader)
        torch.cuda.synchronize()
        logger.info(
            f"[Epoch {epoch + start_epoch} | Step {global_step}] Val "
            f"Vt {val_loss_v / n:.4f} Noise {val_noise_t / n:.4f} "
            f"SG {val_style_gold / n:.4f} SP {val_style_pred / n:.4f} "
            f"Y0 {val_y_0 / n:.4f}"
        )

        if global_step % save_interval == 0:
            ckpt_path = f"{checkpoint_dir}/{global_step:07d}.pt"
            torch.save({
                'epoch': epoch + start_epoch,
                'global_step': global_step,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, ckpt_path)
            logger.info(f"Saved checkpoint to {ckpt_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--gpu_id", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None,
                        choices=["formality", "authorship", "sentiment"])
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    if args.gpu_id is not None:
        config["gpu_id"] = args.gpu_id

    os.environ["CUDA_VISIBLE_DEVICES"] = config["gpu_id"]
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(torch.cuda.device_count())
    print(torch.cuda.get_device_name(0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    latent_dim = config["latent_dim"]

    from ..data.dataset_paths import get_dataset_paths
    from ..data.preprocessing import load_src_tgt_files, create_diffusion_pairs
    from ..data.datasets import DiffusionStyleDataset

    dataset_name = args.dataset or "sentiment"
    paths = get_dataset_paths(dataset_name)

    src_train, tgt_train = load_src_tgt_files(paths["src_train"], paths["tgt_train"], 'train')
    src_val, tgt_val = load_src_tgt_files(paths["src_val"], paths["tgt_val"], 'valid')

    df_train = create_diffusion_pairs(src_train, tgt_train)
    df_val = create_diffusion_pairs(src_val, tgt_val)

    from transformers import AutoTokenizer
    tokenizer_encoder = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    tokenizer_decoder = AutoTokenizer.from_pretrained("openai-community/gpt2")

    from torch.utils.data import DataLoader
    train_ds = DiffusionStyleDataset(df_train, tokenizer_encoder, max_length=50)
    val_ds = DiffusionStyleDataset(df_val, tokenizer_encoder, max_length=50)

    batch_si = 128
    if args.batch_size is not None:
        batch_si = args.batch_size
    train_loader = DataLoader(train_ds, batch_size=batch_si, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_si, shuffle=True)

    # Load frozen VAE
    vae_class_name = config.get("vae_class", "VAE")
    from ..models.vae import VAE, VAESimple
    vae_cls = VAE if vae_class_name == "VAE" else VAESimple
    VAE_model = vae_cls(
        latent_dim=latent_dim,
        tokenizer_encoder=tokenizer_encoder,
        tokenizer_decoder=tokenizer_decoder,
    ).to(device)
    checkpoint = torch.load(config["VAE_checkpoint"], map_location='cpu')
    VAE_model.load_state_dict(checkpoint['model_state_dict'])
    VAE_model.eval()
    for p in VAE_model.parameters():
        p.requires_grad_(False)

    # Diffusion schedule
    from ..models.diffusion_schedule import DiffusionSchedule
    schedule = DiffusionSchedule(T=config["T"], device=device)

    # Diffusion model
    from ..models.diffusion_model import DiffusionModel
    model = DiffusionModel(
        latent_dim=latent_dim,
        hidden_dim=config["hidden_dim"],
        depth=config["depth"],
        heads=config["heads"],
        use_sinusoidal_time=config.get("use_sinusoidal_time", False),
        use_label_embedding=config.get("use_label_embedding", False),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    if config.get("whether_train_from_scratch", 1) == 0:
        print("Loading diffusion model from checkpoint")
        ckpt = torch.load(config["diffusion_checkpoint"], map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])

    num_train_epochs = config.get("num_train_epochs", 5000)
    total_steps = num_train_epochs * len(train_loader)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4 / 25)
    lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=5e-4, total_steps=total_steps,
        pct_start=0.1, anneal_strategy='cos',
        div_factor=25.0, final_div_factor=1e4,
    )

    experiment_dir = config["experiment_dir"]
    os.makedirs(experiment_dir, exist_ok=True)
    logger = create_logger(experiment_dir)
    logger.info(f"Experiment directory: {experiment_dir}")

    train_diffusion(
        config, model, VAE_model, schedule,
        train_loader, val_loader, optimizer, lr_scheduler, device, logger,
    )


if __name__ == '__main__':
    main()
