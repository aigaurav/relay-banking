"""Download the pinned PolyAI BANKING77 splits and preserve their label IDs."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
HASHES = {
    "train": "8dc89b87a188509c42cce5a086e8f7c1ff4a225bdd9ae3f23e6cdfa5806e363a",
    "test": "1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341",
}


def load(split):
    import pyarrow.parquet as pq

    path = ROOT / "data" / f"{split}.parquet"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        url = (
            f"https://huggingface.co/datasets/PolyAI/banking77/resolve/{REVISION}/"
            f"data/{split}-00000-of-00001.parquet"
        )
        with urlopen(url, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != HASHES[split]:
            raise ValueError(f"Unexpected download for {split}")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[split]:
        raise ValueError(f"Checksum failed for {path}")
    table = pq.read_table(path)
    info = json.loads(table.schema.metadata[b"huggingface"])["info"]
    names = info["features"]["label"]["names"]
    assert len(names) == 77 and set(table["label"].to_pylist()) == set(range(77))
    return table["text"].to_pylist(), table["label"].to_numpy(), names
