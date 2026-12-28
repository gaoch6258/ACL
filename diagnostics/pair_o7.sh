#!/usr/bin/env bash
# cwd: original O7 checkout. $1 master GPU, $2 peer, $3 existing run home.
set -euo pipefail
[[ $# == 3 && $1 =~ ^[0-9]+$ && $2 =~ ^[0-9]+$ && $1 != "$2" && $3 == /* ]]
export PAIR_GPU="$2" PAIR_SCRIPT="$(realpath "$(dirname "$0")/pair_o7.py")"
test -s "$3/formal/ckpt/LATEST"
test -s "$3/formal/evals.jsonl"
grep -q 'python" -u native_run.py' launch_native.sh
# Keep the native launcher, locking and preflight; an external entry point leaves source pins intact.
exec bash -c "$(sed 's@-u native_run.py@-u "$PAIR_SCRIPT"@; /unset PYTHONPATH/a export PYTHONPATH="$PWD"' launch_native.sh)" "$PWD/launch_native.sh" "$1" omega6 "$3" O7
