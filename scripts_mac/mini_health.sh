#!/bin/bash
# 2-hourly Mac mini health check: reachability, uptime, free space, backup size.
H=naveenkumarlakkaram@Naveens-Mac-mini.local; LOG=$HOME/brain2qwerty_data/mini_health.log
out=$(ssh -o BatchMode=yes -o ConnectTimeout=10 $H 'echo "up $(uptime | sed "s/.*up //;s/, [0-9]* user.*//") | free $(df -h / | tail -1 | awk "{print \$4}") | backup $(du -sh ~/brain2qwerty_backup | cut -f1) | awake-holder $(pgrep -x caffeinate >/dev/null && echo yes || echo no)"' 2>&1)
if [ $? -eq 0 ]; then echo "[$(date '+%F %T')] OK $out" >> $LOG
else echo "[$(date '+%F %T')] UNREACHABLE $out" >> $LOG
  osascript -e 'display notification "Mac mini unreachable - check Remote Login / power" with title "brain2qwerty"'
fi
