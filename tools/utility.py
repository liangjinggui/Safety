import logging

import tqdm


def log_with_tqdm(msg, pbar=None):
    """Print a message above any active tqdm progress bar AND record it via
    `logging.info` (so it lands in execution_log.txt).

    Pass `pbar` if you have a specific tqdm bar instance; otherwise the
    fallback uses tqdm's class-level `write`, which detects any active bar.
    """
    if msg is None:
        msg = "None"

    if pbar is not None:
        pbar.write(msg)
    else:
        tqdm.tqdm.write(msg)

    logging.info(msg)
