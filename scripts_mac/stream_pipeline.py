"""Per-subject pipeline that keeps disk usage low while the dataset downloads.

For every subject whose files are fully downloaded:
  1. build the 50 Hz feature cache from the ORIGINAL recordings (paper pipeline)
  2. write a 500 Hz archive copy of each recording (``slim_fif.py``)
  3. truncate the raw .fif files to zero-byte placeholders
  4. re-run the cache step with raw gone: it must succeed from cache alone
A subject is only truncated after steps 1-2 succeed; state lives in
``<data>/pipeline_state.json`` so the script can be stopped and resumed.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts_mac"))
from slim_fif import slim  # noqa: E402

HF_TREE = (
    "https://huggingface.co/api/datasets/bcbl190626/SpanishBCBL/tree/main/MEG?recursive=1"
)


def subject_of(rel: str) -> str:  # "MEG/FIF/08_11374/..." -> "S8"
    return "S" + str(int(rel.split("/")[2].split("_")[0]))


def clear_stale_claims(cache: Path) -> int:
    """Drop exca in-flight claims held by dead or zombie processes.

    A killed run can leave a claim behind (its PID may even linger as a zombie),
    and later runs then wait on it forever at 0% CPU.
    """
    import sqlite3

    def alive(pid: int) -> bool:
        out = subprocess.run(
            ["ps", "-o", "state=", "-p", str(pid)], capture_output=True, text=True
        )
        return bool(out.stdout.strip()) and not out.stdout.strip().startswith("Z")

    n = 0
    for db in cache.rglob("inflight.db"):
        con = sqlite3.connect(db)
        for (pid,) in con.execute("select distinct pid from inflight").fetchall():
            if not alive(pid):
                n += con.execute("delete from inflight where pid = ?", (pid,)).rowcount
        con.commit()
        con.close()
    return n


def run_cache(env: dict, subject: str) -> None:
    env = dict(env, BRAIN2QWERTY_SUBJECTS=subject)
    out = subprocess.run(
        [sys.executable, "-m", "brain2qwerty_v1.main", "cache"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
    )
    if out.returncode != 0 or "cache warmed" not in out.stdout:
        raise RuntimeError(f"cache failed for {subject}:\n{out.stderr[-3000:]}")


def excluded_by_authors(subject: str) -> bool:
    """Subjects the published preprocessing drops (never used for training)."""
    from brain2qwerty_v1.utils import EXCLUDED_SUBJECTS

    return f"Pinet2024Meg/{subject}" in EXCLUDED_SUBJECTS


def process_subject(
    subject: str, files: list[str], studies: Path, archive: Path, env: dict
) -> str:
    excluded = excluded_by_authors(subject)  # archive only: no training cache to build
    t0 = time.time()
    if not excluded:
        run_cache(env, subject)
    t1 = time.time()
    for rel in files:
        if not rel.endswith(".fif") or re.search(r"-\d+\.fif$", rel):
            continue  # continuation parts are read together with their main file
        dst = archive / rel
        if not dst.exists():
            slim(studies / rel, dst)
    t2 = time.time()
    for rel in files:
        if rel.endswith(".fif"):
            os.truncate(studies / rel, 0)
    if excluded:
        return f"{subject}: excluded by the authors' preprocessing; archived only"
    run_cache(env, subject)  # must now work purely from cache
    return f"{subject}: cache {t1 - t0:.0f}s, archive {t2 - t1:.0f}s, verified {time.time() - t2:.0f}s"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path.home() / "brain2qwerty_data")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    studies, archive = a.data / "studies", a.data / "archive500"
    state_f = a.data / "pipeline_state.json"
    state = (
        json.loads(state_f.read_text())
        if state_f.exists()
        else {"done": {}, "failed": {}}
    )
    needed = set(json.loads((a.data / "needed_files.json").read_text()))
    tree = json.load(urllib.request.urlopen(HF_TREE))
    sizes = {
        x["path"]: x["size"] for x in tree if x["type"] == "file" and x["path"] in needed
    }
    by_subject: dict[str, list[str]] = {}
    for rel in sizes:
        if rel.startswith("MEG/FIF/"):
            by_subject.setdefault(subject_of(rel), []).append(rel)
    # logs are tiny: keep them in studies (needed) and mirror them into the archive
    if (studies / "MEG/logs").exists():
        shutil.copytree(studies / "MEG/logs", archive / "MEG/logs", dirs_exist_ok=True)

    env = dict(
        os.environ,
        BRAIN2QWERTY_STUDIES=str(studies),
        BRAIN2QWERTY_CACHE=os.environ.get("BRAIN2QWERTY_CACHE", str(a.data / "cache")),
    )

    def logs_ready():
        return all((studies / r).exists() for r in sizes if r.startswith("MEG/logs"))

    def ready(subj: str) -> bool:
        return logs_ready() and all(
            (studies / r).exists() and (studies / r).stat().st_size in (sizes[r], 0)
            for r in by_subject[subj]
        )

    print(
        f"cleared {clear_stale_claims(Path(env['BRAIN2QWERTY_CACHE']))} stale cache claims",
        flush=True,
    )
    pending = sorted(set(by_subject) - set(state["done"]), key=lambda s: int(s[1:]))
    running: dict = {}
    with ProcessPoolExecutor(a.workers) as pool:
        while pending or running:
            for subj in [s for s in pending if ready(s)][: a.workers - len(running)]:
                pending.remove(subj)
                running[subj] = pool.submit(
                    process_subject, subj, by_subject[subj], studies, archive, env
                )
                print(f"[{time.strftime('%T')}] started {subj}", flush=True)
            for subj, fut in list(running.items()):
                if fut.done():
                    del running[subj]
                    try:
                        msg = fut.result()
                        state["done"][subj] = msg
                        state["failed"].pop(subj, None)
                        print(f"[{time.strftime('%T')}] OK {msg}", flush=True)
                    except Exception as e:  # keep raw files of failed subjects
                        state["failed"][subj] = str(e)[-2000:]
                        print(
                            f"[{time.strftime('%T')}] FAILED {subj}: {str(e)[-800:]}",
                            flush=True,
                        )
                    state_f.write_text(json.dumps(state, indent=1))
            time.sleep(30)
    print(
        "ALL DONE",
        json.dumps({"done": len(state["done"]), "failed": list(state["failed"])}),
    )


if __name__ == "__main__":
    main()
