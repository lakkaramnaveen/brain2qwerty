"""Crash-resilience guardian for the Mac runs (launchd runs it every 5 min + at login).

1. Journal: per-epoch validation metrics and finished-run results are copied into
   paper/results/progress/ (small text) and committed + pushed whenever they
   change, so no result, however minor, lives only on this disk.
2. Auto-resume: if the active queue (~/brain2qwerty_data/active_queue.json,
   default: the tuning queue) is unfinished and nothing is running (reboot,
   power loss, crash), relaunch run_tuning.sh; it resumes each run from its newest
   intact checkpoint (scripts_mac/pick_ckpt.py) and skips finished runs.
3. Battery guard: on battery below 15 %, stop the queue cleanly (never while a
   checkpoint is being written) instead of letting the Mac die mid-write; it
   restarts once on AC power.

Usage: python scripts_mac/guardian.py [--no-push] [--no-restart]
"""

from __future__ import annotations

import csv
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
D = Path.home() / "brain2qwerty_data"
TUNING = D / "results" / "tuning"
PROGRESS = REPO / "paper" / "results" / "progress"
LOG = D / "guardian.log"
TRAIN_PAT = "brain2qwerty_v1.main train"
QUEUE_PAT = "scripts_mac/run_tuning.sh"
DONE_MARK = "TUNING DONE"
NAME = "tuning"
TLOG = TUNING / "tuning.log"
_active = D / "active_queue.json"
if _active.exists():  # written by the queue script that is current
    _q = json.loads(_active.read_text())
    TUNING, QUEUE_PAT, DONE_MARK, NAME = Path(_q["results"]), _q["script"], _q["done"], _q["name"]
    TLOG = Path(_q["log"])


def log(msg: str) -> None:
    with LOG.open("a") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")


def sh(*cmd: str, timeout: int = 120) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    try:
        return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:  # e.g. a push stuck on a keychain prompt
        return subprocess.CompletedProcess(cmd, 124, "", f"timed out after {timeout}s")


def pids(pattern: str) -> list[int]:
    r = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    return [int(p) for p in r.stdout.split() if int(p) != os.getpid()]


def battery() -> tuple[bool, int]:
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    m = re.search(r"(\d+)%", out)
    return "AC Power" in out, int(m.group(1)) if m else 100


def run_progress(run_dir: Path) -> dict:
    """Validation curve (all CSVLogger versions, i.e. across resumes) + results."""
    epochs: dict[int, dict] = {}
    for csv_path in sorted(run_dir.rglob("logs/version_*/metrics.csv")):
        for row in csv.DictReader(csv_path.open()):
            if row.get("val_CER"):
                epochs[int(row["epoch"])] = {
                    "epoch": int(row["epoch"]),
                    "step": int(row["step"]),
                    "val_CER": round(float(row["val_CER"]), 4),
                    "val_loss": round(float(row["val_loss"]), 4),
                }
            if row.get("test_CER"):
                epochs.setdefault(-1, {})["test_CER"] = round(float(row["test_CER"]), 4)
    test = epochs.pop(-1, {}).get("test_CER")
    curve = [epochs[k] for k in sorted(epochs)]
    out: dict = {"run": run_dir.name, "epochs_done": len(curve), "curve": curve}
    if curve:
        out["best_val_CER"] = min(e["val_CER"] for e in curve)
    if test is not None:
        out["test_CER"] = test
    analysis = run_dir / "analysis.json"
    if analysis.exists():
        a = json.loads(analysis.read_text())
        out["analysis"] = {k: v for k, v in a.items() if k != "examples"}
    return out


def write_progress(state: str, on_ac: bool, pct: int) -> bool:
    """Write progress files; return True if their content changed."""
    PROGRESS.mkdir(parents=True, exist_ok=True)
    runs = [run_progress(p) for p in sorted(TUNING.iterdir()) if p.is_dir() and not p.name.endswith(".ckpt")]
    runs = [r for r in runs if r["epochs_done"] or "analysis" in r]
    path = PROGRESS / f"{NAME}_progress.json"
    new = json.dumps(runs, indent=1)
    changed = not path.exists() or path.read_text() != new
    if changed:
        path.write_text(new)
    lines = [
        "# Run status (auto-written by scripts_mac/guardian.py)",
        "",
        f"Queue `{NAME}`: **{state}**.",
        "",
        "| run | epochs | best val CER | last val CER | test CER (greedy) | test CER (+LM) |",
        "|---|---|---|---|---|---|",
    ]
    for r in runs:
        last = r["curve"][-1]["val_CER"] if r["curve"] else "-"
        lm = r.get("analysis", {}).get("cer_lm_crossfit", ["-"])[0]
        g = r.get("analysis", {}).get("cer_greedy", [r.get("test_CER", "-")])[0]
        fmt = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)  # noqa: E731
        lines.append(f"| {r['run']} | {r['epochs_done']} | {fmt(r.get('best_val_CER', '-'))} | {fmt(last)} | {fmt(g)} | {fmt(lm)} |")
    status = PROGRESS / "STATUS.md"
    body = "\n".join(lines) + "\n"
    old = status.read_text().split("\n_Updated", 1)[0] if status.exists() else ""
    if old != body:  # timestamp alone does not count as a change
        status.write_text(body + f"\n_Updated {datetime.now():%Y-%m-%d %H:%M}_\n")
        changed = True
    return changed


def git_busy() -> bool:
    """A merge/rebase/cherry-pick in progress, or another git process holds the index."""
    g = REPO / ".git"
    return any((g / n).exists() for n in
               ("MERGE_HEAD", "REBASE_HEAD", "CHERRY_PICK_HEAD", "rebase-merge", "rebase-apply", "index.lock"))


def commit_and_push(reason: str) -> None:
    if git_busy():
        log("git busy (merge/rebase in progress): commit deferred")
        return
    sh("git", "add", str(PROGRESS.relative_to(REPO)))
    if sh("git", "diff", "--cached", "--quiet").returncode == 0:
        return
    r = sh("git", "commit", "-q", "-m", f"progress: {reason}\n\nAuto-committed by scripts_mac/guardian.py")
    if r.returncode:
        log(f"commit failed: {r.stderr.strip()}")
        return
    r = sh(*PUSH, timeout=90)
    log("pushed: " + reason if r.returncode == 0 else f"push failed (will retry): {r.stderr.strip()[:200]}")


# gh reads its own keychain item without a prompt; git's osxkeychain helper needs
# an "Always Allow" click under launchd, so pushes use gh's token.
PUSH = ("git", "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
        "push", "-q", "origin", "HEAD")


def unpushed() -> bool:
    r = sh("git", "rev-list", "--count", "@{u}..HEAD")
    return r.returncode == 0 and r.stdout.strip() not in ("", "0")


def ckpt_being_written() -> bool:
    now = time.time()
    return any(now - p.stat().st_mtime < 120 for p in TUNING.rglob("*.ckpt"))


def refresh_bundle() -> None:
    """Whole-repo git bundle in the data dir, so backup_to_mini.sh (which launchd
    cannot point at Desktop) also copies code and write-ups off this Mac.
    Rewritten only when some ref moved."""
    bundle, refs = D / "repo.bundle", D / "repo.bundle.refs"
    now = sh("git", "for-each-ref", "--format=%(objectname) %(refname)").stdout
    if bundle.exists() and refs.exists() and refs.read_text() == now:
        return
    tmp = D / "repo.bundle.tmp"
    r = sh("git", "bundle", "create", str(tmp), "--all", timeout=300)
    if r.returncode == 0:
        tmp.replace(bundle)
        refs.write_text(now)
    else:
        log(f"bundle failed: {r.stderr.strip()[:200]}")


def main() -> None:
    push = "--no-push" not in sys.argv
    restart = "--no-restart" not in sys.argv
    lock = (D / "guardian.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return

    on_ac, pct = battery()
    tlog = TLOG
    done = tlog.exists() and DONE_MARK in tlog.read_text()
    queue, train = pids(QUEUE_PAT), pids(TRAIN_PAT)

    if not on_ac and pct < 15 and (queue or train):
        if ckpt_being_written():
            log(f"battery {pct}%: checkpoint being written, stopping next tick")
        else:
            log(f"battery {pct}% on battery: stopping queue {queue} and training {train}")
            for p in queue:  # stop the queue first so it does not move to the next run
                os.kill(p, signal.SIGTERM)
            time.sleep(2)
            for p in train:
                os.kill(p, signal.SIGKILL)
            queue, train = [], []
    elif restart and not done and not queue and not train and (on_ac or pct > 40):
        log(f"queue unfinished and not running: relaunching {QUEUE_PAT} (auto-resume)")
        subprocess.Popen(
            f"nohup bash {QUEUE_PAT} >> '{tlog}' 2>&1 &",
            shell=True, cwd=REPO, start_new_session=True,
        )
        queue = [0]

    try:
        refresh_bundle()
    except Exception as e:  # never let the backup aid break the guardian
        log(f"bundle error: {e}")
    state = "done" if done else ("running" if (queue or train) else "stopped")
    write_progress(state, on_ac, pct)
    dirty = sh("git", "status", "--porcelain", "--", str(PROGRESS.relative_to(REPO))).stdout.strip()
    if dirty and push:  # compare with git, not the last write: nothing is left uncommitted
        runs = json.loads((PROGRESS / f"{NAME}_progress.json").read_text())
        summary = ", ".join(f"{r['run']} ep{r['epochs_done']} val {r.get('best_val_CER', '-')}" for r in runs)
        commit_and_push(summary)
    elif push and unpushed():  # retry a push that failed earlier (offline, etc.)
        r = sh(*PUSH, timeout=90)
        if r.returncode == 0:
            log("pushed pending commits")


if __name__ == "__main__":
    main()
