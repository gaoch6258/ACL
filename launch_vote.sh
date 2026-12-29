#!/usr/bin/env bash
# GPU BENCH NEW_ROOT
set -euo pipefail
[[ $# == 3 && $3 == /* ]] || exit 2
exec bash "$(dirname "$0")/launch_seed.sh" "$1" "$2" "${3%/}/vote5/F4" 4 17
