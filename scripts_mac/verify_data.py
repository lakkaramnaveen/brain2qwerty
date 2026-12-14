"""Verify downloaded SpanishBCBL files against the Hub's published SHA-256.

local : hash every full-size file on disk (parallel, one process per core).
stream: for 0-byte placeholders (raw already replaced by cache + archive), stream
        the file from the Hub and hash it on the fly -- nothing is written to disk.
A report is written to <data>/verify_report.json (merged across runs).
"""
import argparse
import hashlib
import json
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = "bcbl190626/SpanishBCBL"
TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/main/MEG?recursive=1"
CHUNK = 8 << 20


def sha_local(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def sha_stream(rel: str) -> tuple[str, int]:
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{rel}"
    for attempt in range(8):
        try:
            h, n = hashlib.sha256(), 0
            with urllib.request.urlopen(url, timeout=120) as r:
                while b := r.read(CHUNK):
                    h.update(b)
                    n += len(b)
            return h.hexdigest(), n
        except Exception:
            time.sleep(min(300, 10 * 2**attempt))
    raise RuntimeError(f"could not stream {rel}")


def check(rel: str, root: Path, expected: dict, mode: str) -> dict:
    p = root / rel
    if mode == "local":
        size = p.stat().st_size
        if size == 0:
            return {"status": "placeholder"}
        got = sha_local(p)
        if p.stat().st_size == 0:  # truncated by the pipeline while hashing
            return {"status": "placeholder"}
        n = size
    else:
        got, n = sha_stream(rel)
    ok = got == expected["sha256"] and n == expected["size"]
    return {"status": "ok" if ok else "MISMATCH", "sha256": got, "bytes": n, "mode": mode}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["local", "stream"])
    ap.add_argument("--data", type=Path, default=Path.home() / "brain2qwerty_data")
    ap.add_argument("--workers", type=int, default=os.cpu_count() // 2)
    a = ap.parse_args()
    root = a.data / "studies"
    needed = json.loads((a.data / "needed_files.json").read_text())
    tree = json.load(urllib.request.urlopen(TREE))
    exp = {x["path"]: {"sha256": x["lfs"]["oid"], "size": x["size"]}
           for x in tree if x["type"] == "file" and x.get("lfs")}
    rep_f = a.data / "verify_report.json"
    report = json.loads(rep_f.read_text()) if rep_f.exists() else {}
    todo = []
    for rel in needed:
        if rel not in exp or not (root / rel).exists():
            continue  # logs (.mat, not LFS) or not downloaded yet
        if report.get(rel, {}).get("status") == "ok":
            continue
        size = (root / rel).stat().st_size
        if (a.mode == "local") == (size > 0):
            todo.append(rel)
    print(f"{a.mode}: {len(todo)} files to verify", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        futs = {pool.submit(check, rel, root, exp[rel], a.mode): rel for rel in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            rel = futs[fut]
            try:
                report[rel] = fut.result()
            except Exception as e:
                report[rel] = {"status": "ERROR", "error": str(e)}
            if report[rel]["status"] not in ("ok", "placeholder"):
                print(f"!! {report[rel]['status']} {rel}", flush=True)
            if i % 10 == 0 or i == len(todo):
                rep_f.write_text(json.dumps(report, indent=1))
                print(f"[{i}/{len(todo)}]", flush=True)
    rep_f.write_text(json.dumps(report, indent=1))
    counts: dict = {}
    for r in report.values():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("SUMMARY", counts)


if __name__ == "__main__":
    main()
