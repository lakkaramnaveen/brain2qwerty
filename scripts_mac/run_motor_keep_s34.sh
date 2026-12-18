#!/usr/bin/env bash
# Seed-34 replicate of the sufficiency test (wrapper so the guardian can relaunch it by name).
SEED=34 QUEUE_SCRIPT=scripts_mac/run_motor_keep_s34.sh bash "$(dirname "$0")/run_motor_keep.sh"
