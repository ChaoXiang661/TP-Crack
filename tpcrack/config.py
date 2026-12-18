import copy
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

def read_config(path=None):
    with open(path or ROOT / "configs/default.json", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def dump_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_prototypes(path=None):
    bank = json.loads(Path(path or ROOT / "configs/prototypes.json").read_text(encoding="utf-8"))
    records = bank["prototypes"]
    assert len(records) == 72 and len({r["id"] for r in records}) == 72
    assert len({r["text"] for r in records}) == 72
    assert {l:sum(r["level"]==l for r in records) for l in ("L1","L2","L3","L4")} == {"L1":6,"L2":24,"L3":18,"L4":24}
    assert all(isinstance(r["text"],str) and r["text"].strip() for r in records)
    assert all(r["group"] in ("positive", "negative") for r in records)
    return records
