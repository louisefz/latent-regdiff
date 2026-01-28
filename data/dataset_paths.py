DATA_ROOT = "./datasets"

DATASET_PATHS = {
    "formality": {
        "src_train": f"{DATA_ROOT}/Style-Transfer/gyafc_em/train.src",
        "tgt_train": f"{DATA_ROOT}/Style-Transfer/gyafc_em/train.tgt",
        "src_val": f"{DATA_ROOT}/Style-Transfer/gyafc_em/valid.src",
        "tgt_val": f"{DATA_ROOT}/Style-Transfer/gyafc_em/valid.tgt",
        "src_test": f"{DATA_ROOT}/Style-Transfer/gyafc_em/test.src",
        "tgt_test": f"{DATA_ROOT}/Style-Transfer/gyafc_em/test.tgt",
    },
    "authorship": {
        "src_train": f"{DATA_ROOT}/authorship/train_0.txt",
        "tgt_train": f"{DATA_ROOT}/authorship/train_1.txt",
        "src_val": f"{DATA_ROOT}/authorship/dev_0.txt",
        "tgt_val": f"{DATA_ROOT}/authorship/dev_1.txt",
        "src_test": f"{DATA_ROOT}/authorship/test_0.txt",
        "tgt_test": f"{DATA_ROOT}/authorship/test_1.txt",
    },
    "sentiment": {
        "src_train": f"{DATA_ROOT}/sentiment/sentiment.train_neg.0",
        "tgt_train": f"{DATA_ROOT}/sentiment/sentiment.train_pos.1",
        "src_val": f"{DATA_ROOT}/sentiment/sentiment.dev_neg.0",
        "tgt_val": f"{DATA_ROOT}/sentiment/sentiment.dev_pos.1",
    },
}


def get_dataset_paths(dataset_name):
    if dataset_name not in DATASET_PATHS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from: {list(DATASET_PATHS.keys())}")
    return DATASET_PATHS[dataset_name]
