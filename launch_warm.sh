#!/usr/bin/env bash
set -euo pipefail
[[ $# == 8 ]] || { echo 'usage: launch_warm.sh independent|window ADAPTER SHA256 GPU MODEL NEW_ROOT trial|formal LIMIT' >&2; exit 2; }
case "$1" in independent|window) ;; *) exit 2;; esac
export INA_SCHEME=$1 INA_BENCH=fill INA_GRPO_PATH="$(realpath "$2")" INA_GRPO_SHA256="$3"
test -f "$INA_GRPO_PATH"
[[ "$INA_GRPO_SHA256" =~ ^[a-f0-9]{64}$ ]]
shift 3
exec bash "$(dirname "$0")/launch_set.sh" "$@"
