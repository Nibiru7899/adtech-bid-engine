"""Download the Criteo attribution dataset (CC BY-NC-SA 4.0) into data/raw/criteo/.

Source: Criteo's Hugging Face repo criteo/criteo-attribution-dataset (the official page's
go.criteo.net link was dead on 2026-11-20). The sha256 is the one Hugging Face publishes (LFS oid).
"""

import hashlib
import sys
from pathlib import Path

import httpx

URL = (
    "https://huggingface.co/datasets/criteo/criteo-attribution-dataset"
    "/resolve/main/criteo_attribution_dataset.tsv.gz"
)
SHA256 = "94ac7a465564349bc7ba008602211d5990a3c53cc133abc0aadef61ea2391a98"
SIZE = 653_015_824
ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / "data" / "raw" / "criteo" / "criteo_attribution_dataset.tsv.gz"


def fetch(url: str = URL, dest: Path = DEST) -> str:
    """Stream to a .part file, return its sha256, rename only after the caller verifies."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    part = dest.with_suffix(".gz.part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r, part.open("wb") as f:
        r.raise_for_status()
        for chunk in r.iter_bytes(1 << 20):
            f.write(chunk)
            h.update(chunk)
    digest = h.hexdigest()
    if digest != SHA256 or part.stat().st_size != SIZE:
        raise ValueError(f"checksum/size mismatch: sha256={digest} size={part.stat().st_size}")
    part.replace(dest)
    return digest


if __name__ == "__main__":
    if DEST.exists():
        sys.exit(f"{DEST} already exists; delete it to re-download")
    print(f"downloaded {DEST.name} sha256={fetch()} (verified)")
