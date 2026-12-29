#!/usr/bin/env bash
# GPU BENCH ROOT SIZE SEED
set -euo pipefail
[[ $# == 5 && $3 == /* && $4 =~ ^(4|8)$ && $5 =~ ^(0|[1-9][0-9]{0,9})$ && $5 -le 2147483644 ]] || exit 2
export INA_F_SIZE="$4" INA_TRAIN_SEED="$5"
exec bash "$(dirname "$0")/launch_native.sh" "$1" "$2" "${3%/}/${4}b/$2/seed-$5" F4
