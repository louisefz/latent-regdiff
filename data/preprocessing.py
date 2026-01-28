import ast
import pandas as pd


def load_src_tgt_files(src_path, tgt_path, data_type='train'):
    """Read src/tgt files and return lists of strings."""
    with open(src_path, encoding='utf-8') as f:
        src_data = f.readlines()
    with open(tgt_path, encoding='utf-8') as f:
        tgt_data = f.readlines()

    src_list = []
    tgt_list = []
    for src, tgt in zip(src_data, tgt_data):
        src_list.append(src.strip())
        if data_type == 'train':
            tgt_list.append(tgt.strip())
        else:
            parsed = ast.literal_eval(tgt.strip())
            tgt_list.append(parsed[0])
    return src_list, tgt_list


def load_style_transfer_data(dataset_name, split, dataset_paths=None):
    """Load a style-transfer dataset by name and split ('train'/'val'/'test').

    Returns a DataFrame with columns ['src_data', 'tgt_data'].
    """
    if dataset_paths is None:
        from .dataset_paths import get_dataset_paths
        dataset_paths = get_dataset_paths(dataset_name)

    src_key = f"src_{split}" if split != "valid" else "src_val"
    tgt_key = f"tgt_{split}" if split != "valid" else "tgt_val"
    # Normalize: callers may pass 'val' or 'valid'
    if src_key not in dataset_paths:
        src_key = f"src_val"
        tgt_key = f"tgt_val"

    data_type = 'train' if split == 'train' else split
    src_list, tgt_list = load_src_tgt_files(
        dataset_paths[src_key], dataset_paths[tgt_key], data_type=data_type
    )
    return pd.DataFrame({'src_data': src_list, 'tgt_data': tgt_list})


def create_diffusion_pairs(src_list, tgt_list):
    """Create bidirectional pairs with labels for diffusion training.

    Returns a DataFrame with columns ['src_data', 'tgt_data', 'label'].
    label=1: condition=src, diffusion_input=tgt
    label=0: condition=tgt, diffusion_input=src (swapped)
    """
    df_data = pd.DataFrame({
        'src_data': src_list,
        'tgt_data': tgt_list,
        'label': 1,
    })
    df_swap = pd.DataFrame({
        'src_data': tgt_list,
        'tgt_data': src_list,
        'label': 0,
    })
    return pd.concat([df_data, df_swap], ignore_index=True)


def create_vae_merged_df(df_data):
    """Merge src/tgt columns into a single 'data' column with 'label' (src/tgt).

    Used for VAE training where both src and tgt are treated as training samples.
    """
    return pd.DataFrame({
        'data': pd.concat([df_data['src_data'], df_data['tgt_data']], ignore_index=True),
        'label': ['src'] * len(df_data['src_data']) + ['tgt'] * len(df_data['tgt_data']),
    })
