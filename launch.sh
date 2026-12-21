#!/usr/bin/env bash
# Run in the target azr environment. Usage: bash launch.sh /absolute/model /persistent/runs
set -euo pipefail
cd "$(dirname "$0")"
MODEL=$(realpath "$1")
OUT=$(realpath -m "$2")
mkdir -p "$OUT"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=17 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_V1=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT TORCHELASTIC_USE_AGENT_STORE
test -s "$MODEL/model.safetensors.index.json"
test -s data/crux/test.jsonl
worker() (
    bench=$1; cards=$2; port=$3; limit=$4; interval=$5
    out="$OUT/$bench"
    mkdir -p "$out"
    exec 8>"$out/train.lock"
    flock -n 8 || { echo "$bench already running"; exit 3; }
    test ! -s "$out/DONE" || exit 0
    echo "$BASHPID" >"$out/supervisor.pid"
    export CUDA_VISIBLE_DEVICES=$cards
    IFS=, read -ra ids <<< "$cards"
    tok=${RSI_MICRO_TOKENS:-6144}
    gc=${RSI_GC:-false}
    mem=${RSI_VLLM_FRACTION:-0.41}
    for attempt in 1 2 3; do
        log="$out/$(date +%Y%m%d-%H%M%S)-$attempt.log"
        ln -sfn "$(basename "$log")" "$out/run.log"
        echo "$(date -Is) $bench cards=$cards tokens=$tok recompute=$gc attempt=$attempt" >>"$out/events"
        if python -u -m torch.distributed.run --nnodes=1 --master-addr=127.0.0.1 --master-port="$port" --nproc-per-node="${#ids[@]}" --module rsi.train.run \
          --config "configs/mt_o1_$bench.yaml" --out "$out" \
          "name=direct60-$bench-s17" "policy.model=$MODEL" run.seed=17 run.question_budget=60000 \
          "run.eval_every_questions=$interval" run.save_every=12 run.archive_evals=true \
          "policy.train_token_budget=$tok" "policy.gradient_checkpointing=$gc" "policy.gpu_memory_utilization=$mem" \
          policy.sleep_between_phases=false policy.dtype=bf16 policy.prefix_caching=true \
          'value.scorers=["learnability","direct_miss"]' \
          "solve.probes=[{\"name\":\"direct\",\"n\":4,\"max_tokens\":$limit,\"mixed_only\":true,\"separate_rng\":true}]" >"$log" 2>&1; then
             if test -s "$out/DONE"; then echo "$(date -Is) done" >>"$out/events";exit 0; fi
             echo "stopped" >>"$out/events"; exit 0
        fi
        if grep -Eqi 'CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED' "$log"; then
            if [[ ${RSI_FIXED_SETTINGS:-0} == 1 ]]; then break; fi
            gc=true; tok=4096
        elif ! grep -Eqi 'Connection reset|SIGKILL|NCCL.*(timeout|error)|Stale file handle' "$log"; then
            break
        fi
        sleep 8
    done
    echo "$(date -Is) failed see $log" >>"$out/events"
    exit 1
)
# Change the device map only before launching. The global root budget is unchanged.
declare -a pids=()
for spec in "knights ${K_CARDS:-0,1} 25400 2048 1024" "erdos ${E_CARDS:-2,3} 25500 1024 1024" "crux ${C_CARDS:-4,5} 25600 512 1024" "omega6 ${O_CARDS:-6,7} 25700 2048 1000"; do
    if [[ " ${ONLY:-knights erdos crux omega6} " == *" ${spec%% *} "* ]]; then
        worker $spec &
        pids+=("$!")
    fi
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
exit "$rc"
