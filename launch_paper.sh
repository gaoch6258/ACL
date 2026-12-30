#!/bin/bash
# GPU ARM NEW_ROOT [original formal/pins/r76 directory]
set -euo pipefail
[[ $# == 3 || $# == 4 ]] || exit 2
[[ $1 =~ ^[0-9]+$ && $3 == /* ]] || exit 2
case "$2" in
 R76SHUF|R76FBSHUF|R76ND|R76FB|R76FBND) [[ $4 == /* && -s "$4/READY.json" && -s "$4/state.pt" ]] || exit 2; export PAPER_PIN="$4" ;;
 G4|G16) [[ $# == 3 ]] || exit 2; unset PAPER_PIN ;;
 *) exit 2 ;;
esac
export INA_F_SIZE=4 PAPER_ARM="$2"
exec bash "$(dirname "$0")/launch_native.sh" "$1" crux "${3%/}/paper29/$2" F4
