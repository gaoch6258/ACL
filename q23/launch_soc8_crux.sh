#!/usr/bin/env bash
# Run only after a separately authorized handoff of card 5.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")/.." && pwd -P)

if [[ ${1:-} == audit ]]; then
    for file in q23/online.py q23/runtime.py q23/soc_trial.py q23/soc8_admission.py; do
        python3 -B -c 'import sys; from pathlib import Path; p=Path(sys.argv[1]); compile(p.read_bytes(),str(p),"exec")' "$here/$file"
    done
    PYTHONPATH="$here/q23" python3 -B "$here/q23/soc8_admission.py" --self-check
    exit
fi
[[ ${1:-} == trial || ${1:-} == formal ]] || { echo 'usage: launch_soc8_crux.sh audit|trial|formal' >&2; exit 2; }
test "$#" = 1
test "$(printf %s "$(hostname)" | sha256sum | cut -d " " -f 1)" = e5b6cbd947f4f24663e345d35b762ff9df8d113dbb105ccf5b9561693de6baf1
export C=/tmp/gch-rsi-cache-0
H=/ossfs/gch-q23-62910580
ver=v0.8.5.post1
gpu=5
id=q23-8b-gate2-crux-ppo
model=Qwen3-8B-Base
path="$C/work/$id"
persistent="$H/runs/$id"
mode=$1
src="$path/$mode"
dst="$persistent/$mode"
approval="$persistent/handoff-8b.json"
evidence="$persistent/accepted-4b.json"
commit=$(git -C "$here" rev-parse HEAD)
[[ "$commit" =~ ^[0-9a-f]{40}$ ]]
test -z "$(git -C "$here" status --porcelain --untracked-files=no)"
test -s "$C/models/$model/model.safetensors.index.json"
test -x "$C/$ver/bin/python"
test -d "$C/data"
# Check evidence before touching the destination or taking either lock.
python3 -B "$here/q23/soc8_admission.py" "$mode" "$approval" "$evidence" "$commit" "$persistent/trial"
test "$(cat "$H/runs/q23-8b-vd2-crux/phase")" = 5
test -s "$H/runs/q23-8b-vd2-crux/formal/DONE"
test "$(cat "$H/u24-v1/62910580/reserved-$gpu")" = "$id"
test -f "$C/gpu-$gpu.lock"
exec 8<"$C/gpu-$gpu.lock"
flock -n 8
mkdir -p "$path" "$persistent"
exec 9>>"$persistent/runner.lock"
flock -n 9
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == GPU-* ]]
mkdir -p "$src" "$dst"
if [[ "$mode" == trial ]]; then
    if [[ -e "$persistent/trial-commit.json" ]]; then
        test "$(cat "$persistent/trial-commit.json")" = "\"$commit\""
    else
        printf '"%s"' "$commit" >"$persistent/.trial-commit.tmp"
        mv -T "$persistent/.trial-commit.tmp" "$persistent/trial-commit.json"
    fi
fi

function isolated_q23(){
 local dev=$1 envname=$2 out=$3 repo=$4 models=$5;shift 5
 local j=$(mktemp -d "$C/stage/isolated.XXXXXXXX")
 mkdir -p "$out"
 unshare --mount -n --pid --fork --net --ipc --propagation private /bin/bash -c 'set -euo pipefail
j=$1;gpu=$2;envname=$3;out=$4;repo=$5;models=$6;shift 6
/sbin/ip link set lo up 2>/dev/null || /usr/sbin/ip link set lo up
mount -n -t tmpfs -o mode=755,size=1G tmpfs "$j"
mkdir -p "$j"/{etc,dev/shm,sys,proc,opt,root,tmp,run}
ln -s usr/bin "$j/bin";ln -s usr/sbin "$j/sbin";ln -s usr/lib64 "$j/lib64";ln -s usr/lib "$j/lib"
mount -n -t proc -o nosuid,nodev,noexec proc "$j/proc"
mount -n -t tmpfs -o mode=1777,size=5G tmpfs "$j/dev/shm"
mount -n -t tmpfs -o mode=1777,size=6G tmpfs "$j/tmp"
bind(){
 local src=$1 dst="$j$2"
 if [[ -d $src ]];then mkdir -p "$dst";else mkdir -p "$(dirname "$dst")";touch "$dst";fi
 mount -n --bind "$src" "$dst"
 if [[ "$3" = ro ]];then mount -n -o remount,bind,ro "$src" "$dst";fi
}
for path in /sys /opt/conda /etc/ld.so.cache /etc/localtime /etc/nsswitch.conf /etc/os-release;do if test -e "$path";then bind "$path" "$path" ro;fi;done
mkdir "$j/usr";mount -n --rbind /usr "$j/usr";mount -n -o remount,bind,ro /usr "$j/usr"
for x in null zero random urandom nvidiactl nvidia-uvm nvidia-uvm-tools nvidia-modeset "nvidia$gpu";do if test -e "/dev/$x";then bind "/dev/$x" "/dev/$x" rw;fi;done
ln -s /proc/self/fd "$j/dev/fd";ln -s /proc/self/fd/0 "$j/dev/stdin";ln -s /proc/self/fd/1 "$j/dev/stdout";ln -s /proc/self/fd/2 "$j/dev/stderr"
echo '\''root:x:0:0:root:/root:/bin/bash'\'' >"$j/etc/passwd"
echo '\''root:x:0:'\'' >"$j/etc/group"
echo "127.0.0.1 localhost $(hostname)" > "$j/etc/hosts"
bind "$C/$envname" "$C/$envname" ro
bind "$repo" "$repo" ro
bind "$C/data" "$C/data" ro
bind "$models" /models ro
bind "$out" "$out" rw
exec /usr/sbin/chroot "$j" /usr/bin/setpriv --bounding-set=-all --inh-caps=-all --securebits=+noroot,+noroot_locked --no-new-privs /usr/bin/env -i PATH="$C/$envname/bin:/opt/conda/bin:/usr/local/cuda/bin:/usr/bin:/usr/sbin" LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64 HOME=/root TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=17 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1 VLLM_HOST_IP=127.0.0.1 DO_NOT_TRACK=1 GB_OUT="$out" GB_LORA=1 /bin/bash -c '\''cd "$1/q23";shift;exec "$@"'\'' _ "$repo" "$@"'  _ "$j" "$dev" "$envname" "$out" "$repo" "$models" "$@"
}

function snapshot_q23(){
 local src=$1 dst=$2 name tmp snap captured
 test -s "$src/ckpt/latest.json" || return 0
 name=$(tr -d '"' <"$src/ckpt/latest.json")
 [[ "$name" =~ ^round-[0-9]{6}$ ]] || return 1
 test -s "$src/ckpt/$name/meta.json" || return 1
 mkdir -p "$dst/ckpt" "$src/ckpt/.mirror"
 if [[ -s "$dst/ckpt/latest.json" ]] && cmp -s "$src/ckpt/latest.json" "$dst/ckpt/latest.json";then return 0;fi
 captured="$src/ckpt/.mirror/$name"
 if [[ ! -e "$captured" ]];then
  tmp=$(mktemp -d "$src/ckpt/.mirror/.capture-XXXXXX") || return 1
  cp -al "$src/ckpt/$name/." "$tmp/" || { rm -rf -- "$tmp"; return 1; }
  mv -T "$tmp" "$captured" || return 1
 fi
 if [[ ! -e "$dst/ckpt/$name" ]];then
  tmp=$(mktemp -d "$dst/ckpt/.copy-XXXXXX") || return 1
  (cd "$captured" && sha256sum meta.json *.pt) > "$tmp/SHA256SUMS" || return 1
  cp -a "$captured/." "$tmp/" || return 1
  (cd "$tmp" && sha256sum -c --quiet SHA256SUMS) || return 1
  mv -T "$tmp" "$dst/ckpt/$name" || return 1
 else
  (cd "$dst/ckpt/$name" && sha256sum -c --quiet SHA256SUMS) || return 1
  (cd "$captured" && sha256sum -c --quiet "$dst/ckpt/$name/SHA256SUMS") || return 1
 fi
 metadata_q23 "$src" "$dst" || return 1
 cmp -s "$src/rounds/$name.json" "$dst/rounds/$name.json" || return 1
 printf '"%s"' "$name" >"$dst/ckpt/.latest.$$" || return 1
 mv -T "$dst/ckpt/.latest.$$" "$dst/ckpt/latest.json" || return 1
 # Remove only the temporary hard links after publication.
 rm -rf -- "$captured" || return 1
 echo "PERSISTED $(date +%s) $name"
}
function metadata_q23(){
 local src=$1 dst=$2
 mkdir -p "$dst" || return 1
 rsync -a --exclude='*.tmp' --exclude='*.partial' --exclude='ckpt' --exclude='generations' --exclude='DONE' "$src/" "$dst/" || return 1
}
function monitor_q23(){
 local src=$1 dst=$2 i=0
 while test ! -e "$src/../end-soc8-mirror";do
  if ! snapshot_q23 "$src" "$dst";then echo "MIRROR_RETRY $(date +%s)";fi
  if (( i%15 == 0 ));then metadata_q23 "$src" "$dst" || echo "METADATA_RETRY $(date +%s)";fi
  i=$((i+1))
  sleep 2
 done
 snapshot_q23 "$src" "$dst" && metadata_q23 "$src" "$dst"
}


run_trial_or_formal() {
    # Run the same no-network, single-device launcher used by the resident Knights job.
    isolated_q23 "$gpu" "$ver" "$src" "$here" "$C/models" env \
        GB_Q23=8 GB_MODEL="/models/$model" MAX_SEQ=24 KV_BLOCKS=9600 SOC_PPO=1 SOC8_CRUX=1 EXPECTED="$uuid" \
        bash -c 'set -e; test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$EXPECTED"; exec "$@"' _ \
        python -Bu online.py gate crux "$@"
}

if [[ -s "$dst/ckpt/latest.json" ]]; then
    python3 -B "$here/q23/soc8_admission.py" restore "$dst" "$src"
else
    # A failed initial process can leave a newer local state. Require an explicit
    # inspection in that case instead of treating it as a fresh Base launch.
    test ! -e "$src/ckpt/latest.json"
fi

while true; do
    status=0
    rm -f "$path/end-soc8-mirror"
    monitor_q23 "$src" "$dst" &
    mirror=$!
    if [[ "$mode" == trial ]]; then
        if [[ ! -s "$src/ckpt/latest.json" ]]; then
            run_trial_or_formal --smoke >>"$path/trial.log" 2>&1 || status=$?
            if [[ "$status" == 0 && ! -s "$src/PASS" ]]; then
                run_trial_or_formal --smoke >>"$path/trial.log" 2>&1 || status=$?
            fi
        elif [[ ! -s "$src/PASS" ]]; then
            run_trial_or_formal --smoke >>"$path/trial.log" 2>&1 || status=$?
        fi
    else
        run_trial_or_formal >>"$path/formal.log" 2>&1 || status=$?
    fi
    touch "$path/end-soc8-mirror"
    wait "$mirror" || exit 74
    if [[ "$status" == 75 && "$mode" == formal ]]; then
        python3 -B "$here/q23/soc8_admission.py" restore "$dst" "$src"
        continue
    fi
    if [[ "$status" != 0 ]]; then
        printf '%s\n' "$status" >"$dst/FAILED.$(date +%s)"
        exit "$status"
    fi
    if [[ "$mode" == trial ]]; then
        python3 -B "$here/q23/soc8_admission.py" trial-result "$dst"
    else
        python3 -B "$here/q23/soc8_admission.py" finish "$dst" "$src"
    fi
    exit
done
