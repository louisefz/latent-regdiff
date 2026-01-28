import torch
from torch.utils.data import Dataset


class DiffusionStyleDataset(Dataset):
    """Dataset for diffusion-based style transfer.

    Expects a DataFrame with columns: src_data, tgt_data, label.
    Returns tokenized X_diff (condition) and y_diff (diffusion input) pairs.
    """

    def __init__(self, data_frame, tokenizer, max_length=50):
        self.condition_data = data_frame["src_data"]
        self.diff_data = data_frame["tgt_data"]
        self.label = data_frame["label"]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.diff_data)

    def __getitem__(self, idx):
        condition_data = str(self.condition_data.iloc[idx])
        diff_data = str(self.diff_data.iloc[idx])
        label = int(self.label.iloc[idx])

        condition_enc = self.tokenizer(
            condition_data,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors="pt",
        )
        diff_enc = self.tokenizer(
            diff_data,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors="pt",
        )

        return {
            'X_diff_input_ids': condition_enc['input_ids'].squeeze(0),
            'X_diff_attention_mask': condition_enc['attention_mask'].squeeze(0),
            'y_diff_input_ids': diff_enc['input_ids'].squeeze(0),
            'y_diff_attention_mask': diff_enc['attention_mask'].squeeze(0),
            'X_text_diff': condition_data,
            'y_text_diff': diff_data,
            'labels': torch.tensor(label, dtype=torch.long),
        }


class VAEDataset(Dataset):
    """Dataset for VAE training.

    Expects a DataFrame with columns: data, label.
    Returns encoder and decoder tokenized outputs.
    """

    def __init__(self, data_frame, tokenizer_enc, tokenizer_dec, max_length=50):
        self.data = data_frame
        self.tokenizer_enc = tokenizer_enc
        self.tokenizer_dec = tokenizer_dec
        self.tokenizer_dec.pad_token = self.tokenizer_dec.eos_token
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = str(self.data.iloc[idx, 0])
        label = str(self.data.iloc[idx, 1])

        enc = self.tokenizer_enc(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors="pt",
        )
        dec = self.tokenizer_dec(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors="pt",
        )

        return {
            'input_id_enc': enc['input_ids'].squeeze(0),
            'attention_mask_enc': enc['attention_mask'].squeeze(0),
            'input_id_dec': dec['input_ids'].squeeze(0),
            'attention_mask_dec': dec['attention_mask'].squeeze(0),
            'source_text': text,
            'label': label,
        }
