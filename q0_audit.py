"""Offline q23 audit. Detailed token traces stay inside each run directory."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent
CAP = dict(omega6=2048, crux=512, erdos=1024, knights=2048)
EOS = [151645, 151643]


def digest(seq):
    return hashlib.sha256(json.dumps(seq, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def atom(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def zero_lora(model, dest):
    # No model weights need to be duplicated to create a no-op LoRA.
    import torch
    from safetensors.torch import save_file
    from peft import LoraConfig
    cfg = json.loads((Path(model) / 'config.json').read_text())
    d = cfg['hidden_size']
    hd = cfg['head_dim']
    q, k = hd * cfg['num_attention_heads'], hd * cfg['num_key_value_heads']
    shapes = dict(q_proj=(d, q), k_proj=(d, k), v_proj=(d, k), o_proj=(q, d))
    dest.mkdir(exist_ok=True)
    rank = 16
    LoraConfig(r=rank, lora_alpha=32, target_modules=list(shapes), task_type='CAUSAL_LM',
               inference_mode=True, base_model_name_or_path=str(model)).save_pretrained(str(dest))
    state = {}
    rng = torch.Generator().manual_seed(17)
    for i in range(cfg['num_hidden_layers']):
        for name, (a, b) in shapes.items():
            key = f'base_model.model.model.layers.{i}.self_attn.{name}.lora_'
            state[key+'A.weight'] = torch.empty(rank, a).uniform_(-a**-.5, a**-.5, generator=rng)
            state[key+'B.weight'] = torch.zeros(b, rank)
    save_file(state, str(dest/'adapter_model.safetensors'))


def panel(bench, split, tok, limit=0):
    # Load only the frozen grader, leaving the root RSI backend in sys.path.
    sys.path.append(str(ROOT / 'q23'))
    from heldout import Panel
    from contracts import knight_input, PREFILL
    env = Panel(bench)
    tasks = env.holdout(split)
    if limit:
        tasks = tasks[:limit]
    encoded = []
    for t in tasks:
        prompt = env.solver_prompt(t)
        if bench == 'knights':
            prompt = knight_input(prompt)
        if not isinstance(prompt, str):
            prompt = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        encoded.append(tok.encode(prompt, add_special_tokens=False))
    assert len(tasks) == len({str(t.key) for t in tasks}) and tasks
    return env, tasks, encoded, PREFILL if bench == 'knights' else ''


def evaluate(args):
    import fcntl
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (out/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out/'metrics.json').exists():
        raise FileExistsError('Use a new run directory for each replicate.')
    os.environ['VLLM_USE_V1'] = '0'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['VLLM_NO_USAGE_STATS'] = '1'
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, ModelRegistry
    if torch.cuda.device_count() != 1:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to a single GPU.')
    native = 'Qwen3ForCausalLM' in ModelRegistry.get_supported_archs()
    if not native:
        from rsi.policy.vllm_qwen3 import register
        register()
    model = str(Path(args.model).resolve())
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    bench = args.bench
    split = args.split or ('test_in' if bench == 'omega6' else 'test')
    env, tasks, encoded, prefill = panel(bench, split, tok, args.limit)
    cap = CAP[bench]
    if max(map(len, encoded)) + cap > args.context:
        raise ValueError('Input plus completion exceeds configured context.')
    settings = dict(dtype='bfloat16', seed=args.seed, max_num_seqs=args.seq,
                    max_model_len=args.context, gpu_memory_utilization=args.memory,
                    enable_prefix_caching=args.prefix, enforce_eager=args.eager,
                    tensor_parallel_size=1, enable_lora=args.lora or args.lora_engine)
    req = None
    if settings['enable_lora']:
        settings.update(max_lora_rank=16, max_loras=3)
    if args.lora:
        from vllm.lora.request import LoRARequest
        zero_lora(model, out/'zero')
        req = LoRARequest('policy-0', 1, str(out/'zero'))
    config = dict(bench=bench, split=split, cap=cap, lora=args.lora, settings=settings,
                  model=Path(model).name, gpu=torch.cuda.get_device_name(), engine=vllm.__version__,
                  torch_version=str(torch.__version__), native=native, n=len(tasks),
                  input_sha=digest(encoded), key_sha=digest([str(t.key) for t in tasks]),
                  gold_sha=digest([str(t.gold) for t in tasks]), eos=EOS, request_batch=args.batch)
    atom(out/'config.json', config)
    print('Q0_CONFIG', json.dumps(config), flush=True)
    engine = LLM(model=model, **settings)
    batch = args.batch or len(tasks)
    start = time.monotonic()
    rows = []
    for off in range(0, len(tasks), batch):
        prompts = [dict(prompt_token_ids=x) for x in encoded[off:off+batch]]
        params = []
        for j in range(len(prompts)):
            opts = dict(n=1, temperature=0., seed=hash((args.seed, 1, off+j)) & 0x7fffffff,
                        max_tokens=cap, stop_token_ids=EOS, skip_special_tokens=False)
            if prefill:
                opts.update(stop=['</answer>'], include_stop_str_in_output=True)
            else:
                opts['detokenize'] = False
            params.append(SamplingParams(**opts))
        results = engine.generate(prompts, params, lora_request=req, use_tqdm=False)
        assert len(results) == len(prompts)
        for j, result in enumerate(results):
            t = tasks[off+j]
            ans = result.outputs[0]
            ids = list(ans.token_ids)
            assert ids
            raw = tok.decode(ids, skip_special_tokens=True)
            ok = bool(env.grade(t, prefill+raw).correct)
            rows.append(dict(key=str(t.key), ids=ids, sha=digest(ids), correct=ok,
                             reason=ans.finish_reason, truncated=ans.finish_reason=='length'))
    elapsed = time.monotonic()-start
    schedulers = getattr(engine.llm_engine, 'scheduler', None)
    if not isinstance(schedulers, (tuple,list)):
        schedulers = [schedulers]
    pre = [getattr(s, 'num_cumulative_preemption', None) for s in schedulers]
    total = sum(len(r['ids']) for r in rows)
    metrics = dict(n=len(rows), correct=sum(r['correct'] for r in rows),
                   truncated=sum(r['truncated'] for r in rows), tokens=total,
                   output_tps=round(total/elapsed, 2), seconds=round(elapsed, 3),
                   preemptions=sum(pre) if all(isinstance(n, int) for n in pre) else None,
                   reasons=dict(Counter(r['reason'] for r in rows)),
                   trace_sha=digest([r['sha'] for r in rows]))
    if bench == 'omega6':
        metrics['family'] = {}
        for fam in env.families:
            part = [r for r in rows if r['key'].startswith(fam+':')]
            metrics['family'][fam] = [len(part), sum(r['correct'] for r in part), sum(r['truncated'] for r in part)]
    atom(out/'trace.json', rows)
    atom(out/'metrics.json', metrics)
    print('Q0_METRICS', json.dumps(metrics), flush=True)


def load_run(d):
    p = Path(d)
    config, rows, metrics = [json.loads((p/file).read_text()) for file in ('config.json','trace.json','metrics.json')]
    assert len(rows) == config['n'] == metrics['n'] > 0
    assert digest([x['key'] for x in rows]) == config['key_sha']
    assert digest([digest(r['ids']) for r in rows]) == metrics['trace_sha']
    return config, rows


def compare(dirs):
    if len(dirs) < 2:
        raise ValueError('compare requires two or more run directories')
    ref, left = load_run(dirs[0])
    for d in dirs[1:]:
        other, right = load_run(d)
        for k in ('model','bench','split','cap','n','input_sha','key_sha','gold_sha','eos'):
            if ref[k] != other[k]:
                raise ValueError('incompatible runs: ' + k)
        diffs = []
        count = Counter()
        for i, (x,y) in enumerate(zip(left,right)):
            assert x['key'] == y['key']
            a,b = x['ids'],y['ids']
            pos = next((j for j,(u,v) in enumerate(zip(a,b)) if u != v), min(len(a), len(b)))
            count['common_prefix_tokens'] += pos
            count['max_tokens_sum'] += max(len(a), len(b))
            count['same_sequence'] += a == b
            count['hit_flips'] += x['correct'] != y['correct']
            count['trunc_flips'] += x['truncated'] != y['truncated']
            count['losses'] += x['correct'] and not y['correct']
            count['gains'] += y['correct'] and not x['correct']
            if a != b:
                diffs.append([i, pos])
        out = dict(n=len(left), **count, first_diff_median=statistics.median(p for _,p in diffs) if diffs else None,
                   first_token_flips=sum(p == 0 for _,p in diffs), first_diff_under_16=sum(p < 16 for _,p in diffs))
        atom(Path(d)/('diff-'+digest(ref)[:16]+'.json'),dict(summary=out,first_diff_by_index=diffs))
        print('Q0_COMPARE', Path(dirs[0]).name, Path(d).name, json.dumps(out), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    if sys.argv[1:2] == ['compare']:
        compare(sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--out', type=Path, required=True)
        parser.add_argument('--model', required=True)
        parser.add_argument('--bench', choices=list(CAP), default='omega6')
        parser.add_argument('--split', choices=['test','test_in','test_out'])
        parser.add_argument('--seq', type=int, default=24)
        parser.add_argument('--seed', type=int, default=17)
        parser.add_argument('--context', type=int, default=4096)
        parser.add_argument('--limit', type=int, default=0)
        parser.add_argument('--batch', type=int, default=0)
        parser.add_argument('--memory', type=float, default=.41)
        for flag in ('prefix','lora','lora-engine','eager'):
            parser.add_argument('--'+flag, action='store_true')
        args = parser.parse_args()
        if min(args.limit,args.batch) < 0 or args.seq < 1:
            parser.error('invalid count')
        evaluate(args)
