import os
import csv
from datetime import datetime


def csv_losses_vae(csv_file, epoch,
                   train_total, train_vae_kl, train_ce, train_classifier,
                   val_total, val_vae_kl, val_ce, val_classifier):
    data = {
        'epoch': epoch,
        'train_total': train_total,
        'train_vae_kl': train_vae_kl,
        'train_ce': train_ce,
        'train_classifier': train_classifier,
        'val_total': val_total,
        'val_vae_kl': val_vae_kl,
        'val_ce': val_ce,
        'val_classifier': val_classifier,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    _append_csv(csv_file, data)


def csv_losses_diff(csv_file, epoch,
                    train_total, train_diff, train_diff_l2, train_gravity,
                    val_total, val_diff, val_diff_l2, val_gravity):
    data = {
        'epoch': epoch,
        'train_total': train_total,
        'train_diff': train_diff,
        'train_diff_l2': train_diff_l2,
        'train_gravity': train_gravity,
        'val_total': val_total,
        'val_diff': val_diff,
        'val_diff_l2': val_diff_l2,
        'val_gravity': val_gravity,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    _append_csv(csv_file, data)


def _append_csv(csv_file, data):
    file_exists = os.path.exists(csv_file)
    with open(csv_file, mode='a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(data)
