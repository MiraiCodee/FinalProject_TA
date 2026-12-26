"""Baca config.yaml."""
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    d = Path(cfg["data"]["dir"])
    cfg["data"]["dir"] = str(d if d.is_absolute() else ROOT / d)
    o = Path(cfg["output_dir"])
    cfg["output_dir"] = str(o if o.is_absolute() else ROOT / o)
    return cfg


def with_override(cfg, **dotted):
    """Salinan config dengan parameter diganti."""
    c = copy.deepcopy(cfg)
    for key, val in dotted.items():
        node = c
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = val
    return c
