"""Small shared helpers: hashing, logging, output folders."""
import hashlib
import logging
import sys
from pathlib import Path

import config


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_raw_hash(stage: str, log: logging.Logger) -> str:
    """Verify the raw file is unchanged; stop if not."""
    digest = sha256(config.RAW_FILE)
    if digest != config.RAW_SHA256:
        raise RuntimeError(f"Raw-file SHA-256 mismatch ({stage}): {digest}")
    log.info("Raw-file SHA-256 OK (%s): %s", stage, digest)
    return digest


def setup_logging(name: str) -> logging.Logger:
    config.LOGS.mkdir(exist_ok=True)
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(config.LOGS / f"run_{name}.log", mode="w", encoding="utf-8"),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    return log


def output_dirs(base: Path) -> dict:
    """Create figures/figure_data/tables/raw under an output folder."""
    dirs = {}
    for sub in config.OUTPUT_SUBFOLDERS:
        d = base / sub
        d.mkdir(parents=True, exist_ok=True)
        dirs[sub] = d
    return dirs
