#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 3 || $# == 4 ]] || exit 2
[[ $1 =~ ^[0-9]+$ && $3 == /* ]] || exit 2
case "$2" in
 B1|B16|B40)
    [[ $# == 4 && $4 == /* && -s "$4/READY.json" && -s "$4/state.pt" ]] || exit 2
    export PAPER_PIN="$4" ;;
 F4L4) [[ $# == 3 ]] || exit 2; unset PAPER_PIN ;;
 *) exit 2 ;;
esac
export INA_F_SIZE=4 PAPER_ARM="$2" INA_H_SAMPLING=E3
unset INA_24GB
exec bash "$(dirname "$0")/launch_native.sh" "$1" crux "${3%/}/sens29/$2" F4
