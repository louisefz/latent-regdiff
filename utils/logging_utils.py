import logging
import torch.distributed as dist


def is_main_process():
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def create_logger(logging_dir):
    """Create a logger that writes to a log file and stdout."""
    logger = logging.getLogger("regdiff")
    if is_main_process():
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(f"{logging_dir}/log.txt"),
            ],
        )
    else:
        logger.addHandler(logging.NullHandler())
    return logger
