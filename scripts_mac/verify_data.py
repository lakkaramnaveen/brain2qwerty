"""Verify the SpanishBCBL data against the Hub's published SHA-256 checksums.

local  : hash every full-size file on disk (one process per core).
recheck: for recordings already replaced by the cache + 500 Hz archive, download
         a random sample again, verify its checksum, regenerate the archive with
         the same deterministic code and require it to be bit-identical to ours.
         (Hashing the Hub copy alone would prove nothing about the bytes we used.)
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = "bcbl190626/SpanishBCBL"
TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/main/MEG?recursive=1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def hub_checksums() -> dict[str, dict]:
    tree = json.load(urllib.request.urlopen(TREE))
    return {
        x["path"]: {"sha256": x["lfs"]["oid"], "size": x["size"]}
        for x in tree
        if x["type"] == "file" and x.get("lfs")
    }


def verify_local(data: Path, workers: int) -> dict[str, str]:
    root, expected = data / "studies", hub_checksums()
    files = [
        rel
        for rel in json.loads((data / "needed_files.json").read_text())
        if rel in expected and (root / rel).exists() and (root / rel).stat().st_size > 0
    ]
    status = {}
    with ProcessPoolExecutor(workers) as pool:
        futs = {pool.submit(sha256, root / rel): rel for rel in files}
        for fut in as_completed(futs):
            rel = futs[fut]
            ok = fut.result() == expected[rel]["sha256"]
            ok &= (root / rel).stat().st_size in (expected[rel]["size"], 0)
            status[rel] = "ok" if ok else "MISMATCH"
    return status


def recheck_archives(data: Path, n: int, seed: int) -> dict[str, str]:
    import mne
    import numpy as np
    from huggingface_hub import hf_hub_download
    from slim_fif import slim

    mne.set_log_level("ERROR")
    expected = hub_checksums()
    archive = data / "archive500"
    sample = random.Random(seed).sample(sorted(archive.rglob("*.fif")), n)
    status = {}
    with tempfile.TemporaryDirectory() as tmp:
        for ours in sample:
            rel = str(ours.relative_to(archive))
            cont = rel.replace(".fif", "-1.fif")
            parts = [rel] + ([cont] if cont in expected else [])
            fresh = [Path(hf_hub_download(REPO, p, repo_type="dataset", local_dir=tmp))
                     for p in parts]  # fmt: skip
            if any(sha256(f) != expected[p]["sha256"] for f, p in zip(fresh, parts)):
                status[rel] = "HUB_CHECKSUM_MISMATCH"
                continue
            regen = Path(tmp) / "regen.fif"
            slim(fresh[0], regen)
            a = mne.io.read_raw_fif(ours, preload=True).get_data()
            b = mne.io.read_raw_fif(regen, preload=True).get_data()
            status[rel] = (
                "ok" if a.shape == b.shape and np.array_equal(a, b) else "DIFFERENT"
            )
            for f in fresh + [regen]:
                f.unlink()
            shutil.rmtree(Path(tmp) / ".cache", ignore_errors=True)
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["local", "recheck"])
    ap.add_argument("--data", type=Path, default=Path.home() / "brain2qwerty_data")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() // 2))
    ap.add_argument("--n", type=int, default=3, help="recordings to recheck")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.mode == "local":
        status = verify_local(a.data, a.workers)
    else:
        status = recheck_archives(a.data, a.n, a.seed)
    for rel, s in sorted(status.items()):
        if s != "ok":
            print(f"!! {s} {rel}")
    counts = {s: list(status.values()).count(s) for s in set(status.values())}
    print(f"{a.mode}: {counts}")
    report = a.data / f"verify_{a.mode}.json"
    report.write_text(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
