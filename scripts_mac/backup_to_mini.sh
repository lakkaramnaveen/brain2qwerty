#!/bin/bash
# Off-machine backup of the research data to the Mac mini (rsync over SSH, key auth).
# Copies only changes; never deletes on the mini (a file removed here stays backed up).
# Skips Lightning checkpoints (*.ckpt, 3-7 GB, transient; fp16 weights are kept).
# Installed copy: ~/brain2qwerty_data/bin/backup_to_mini.sh (launchd cannot read ~/Desktop).
set -uo pipefail
HOST="${MINI:-naveenkumarlakkaram@Naveens-Mac-mini.local}"
DEST="brain2qwerty_backup"
D="$HOME/brain2qwerty_data"
LOG="$D/backup.log"
LOCK="$D/backup.lockdir"  # one backup at a time (a stale lock older than 1 day is cleared)
find "$LOCK" -maxdepth 0 -mtime +1 -exec rmdir {} \; 2>/dev/null
mkdir "$LOCK" 2>/dev/null || { echo "[$(date '+%F %T')] another backup running, skip" >> "$LOG"; exit 0; }
trap 'rmdir "$LOCK"' EXIT
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
echo "[$(date '+%F %T')] backup start" >> "$LOG"
if ! $SSH "$HOST" "mkdir -p $DEST" 2>>"$LOG"; then
  echo "[$(date '+%F %T')] mini unreachable, will retry next run" >> "$LOG"; exit 1
fi
cd "$D" || exit 1
nice -n 10 rsync -a --partial --exclude '*.ckpt' --exclude 'backup.lock' -e "$SSH" \
  archive500 weights results localization lm studies cache \
  pipeline_state.json guardian.log active_queue.json repo.bundle \
  "$HOST:$DEST/" >> "$LOG" 2>&1
rc=$?
used=$($SSH "$HOST" "du -sh $DEST | cut -f1" 2>/dev/null)
echo "[$(date '+%F %T')] backup done rc=$rc (mini copy: $used)" >> "$LOG"
exit $rc
