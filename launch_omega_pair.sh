#!/bin/bash
# Launch only after the bounded diagnostic has relinquished both reserved devices.
set -euo pipefail
umask 077
root=$(realpath "$1")
cd "$(dirname "$0")"
exec 7>"$root/pair.lock"
flock -n 7
cache=${RSI_NODE_CACHE:-/tmp/gch-rsi-cache-$UID}
export RSI_NODE_CACHE="$cache"
export PYTHONPATH="$cache/overlay" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PATH="$cache/azr/bin:$PATH"
unset PYTHONHOME
for gpu in 0 1; do
  [[ $(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader) == *A800* ]]
  pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  [[ -z $pids ]]
  arm=v$((2+gpu))
  test "$(basename "$(realpath "$root/$arm/model")")" = Qwen3-8B-Base
  mkdir -p "$root/$arm/logs"
  test ! -e "$root/$arm/runs/omega6/window/formal/config.json"
done
[[ "$(realpath "$root/v2")" != "$(realpath "$root/v3")" ]]
phase(){
  printf '%s\n' "$2" >"$1/.phase.tmp"
  mv "$1/.phase.tmp" "$1/phase"
}
run_one(){
  local gpu=$1 arm=v$((2+$1)) home="$root/v$((2+$1))"
  export INA_OMEGA_VERSION="$arm"
  trap 'phase "$home" "failed_$stage"' ERR
  if [[ "$stage" == trial ]]; then
    phase "$home" trial_6
    bash scale.sh "$gpu" omega6 "$home" trial window 6 >>"$home/logs/trial-6.log" 2>&1
    phase "$home" trial_7
    bash scale.sh "$gpu" omega6 "$home" trial window 7 >>"$home/logs/trial-7.log" 2>&1
    python scale_check.py "$home/runs/omega6/window/trial" omega6 window >"$home/logs/check.log" 2>&1
    phase "$home" passed
  else
    phase "$home" formal
    bash scale.sh "$gpu" omega6 "$home" formal window >>"$home/logs/formal.log" 2>&1
    if [[ -e "$home/runs/omega6/window/formal/DONE" ]]; then
      phase "$home" done
    else
      phase "$home" stopped
    fi
  fi
}
for stage in trial formal; do
  run_one 0 & left=$!
  run_one 1 & right=$!
  rc=0
  wait "$left" || rc=$?
  wait "$right" || rc=$?
  if ((rc)); then echo "$stage failed $rc" >&2; exit "$rc"; fi
  if [[ $stage == trial ]]; then
    for arm in v2 v3; do
      test "$(cat "$root/$arm/phase")" = passed
      cat "$root/$arm/logs/check.log"
    done
  fi
done
