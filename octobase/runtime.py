"""One local validation engine. No proposal API or train/eval data on the training mount."""
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch

OUT = Path(os.getenv('GB_OUT','/out'))
MODEL=os.getenv('GB_MODEL','/model')
CAP = {'knights':2048,'erdos':1024,'crux':512,'omega6':2048}
SEED = 17

def save(p, obj):
    p=Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False))
    os.replace(tmp,p)

def fmt(p):
    return p if p.startswith('<|begin_of_text|>') else '<|begin_of_text|>'+p

class Engine:
    def __init__(self):
        from vllm import LLM
        from transformers import AutoTokenizer
        random.seed(SEED)
        torch.manual_seed(SEED)
        self.tok=AutoTokenizer.from_pretrained(MODEL)
        assert (self.tok.bos_token_id,self.tok.eos_token_id,len(self.tok))==(128000,128001,128256)
        assert self.tok.bos_token=='<|begin_of_text|>'
        self.llm=LLM(model=MODEL,dtype='bfloat16',seed=SEED,gpu_memory_utilization=0.9 if os.getenv('GB_Q23')=='8' else 0.63,swap_space=0,
                     num_gpu_blocks_override=int(os.environ['KV_BLOCKS']) if 'KV_BLOCKS' in os.environ else None,
                     max_model_len=6144,max_num_batched_tokens=6144,block_size=16, max_num_seqs=int(os.getenv("MAX_SEQ","72")), enable_sleep_mode=False,
                     enable_prefix_caching=False, enforce_eager=False)
        assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")==os.environ["INA_EXPECTED_UUID"][4:].lower()
        self.net=self.llm.llm_engine.model_executor.driver_worker.model_runner.model
        self.label='base'
        self.meter=[]
        self.epoch=''
    def chat(self, user, system=None):
        m=[] if not system else [dict(role='system',content=system)]
        if isinstance(user,str):
            m.append(dict(role='user',content=user))
        else:
            m.extend(user)
        return fmt('Question: '+'\n'.join(x['content'] for x in m)+'\nAnswer:\n')
    def gen(self,tag,prompts,n,cap,greedy=False):
        from vllm import SamplingParams
        prompts=list(map(fmt,prompts))
        tag=self.epoch+tag
        key=hashlib.sha256(json.dumps([self.label,tag,prompts,n,cap,greedy,SEED]).encode()).hexdigest()
        cache=OUT/'generations'/(key+'.json')
        if not self.epoch and cache.exists():
            return json.loads(cache.read_text())['rows']
        started=time.time()
        caps=cap if isinstance(cap,list) else [cap]*len(prompts)
        assert len(caps)==len(prompts)
        inp=[self.tok.encode(x,add_special_tokens=False) for x in prompts]
        longest=max(len(x)+k for x,k in zip(inp,caps,strict=True))
        assert longest<=6144,(tag,longest)
        phase=tag.split('/')[-1]
        stops=(['</answer>'] if self.epoch=='eval/' and prompts[0].endswith('<answer>\n(1)') else None) if self.epoch=='eval/' else (
            ['</question>'] if phase in ('curriculum','pool') else ['</answer>','\n```output','\n\nProblem:','\n\nQuestion:'])
        if self.epoch!='eval/' and phase.startswith(('judge-','execute-')) and phase[-1] in '012':
            stops=stops+['\n```\n','\n```\r\n']
        if os.environ['OCTO_ARM']=='OctoAgent0' and os.environ['INA_BENCH']=='crux' and phase=='vote-0':
            stops=['\n','</answer>']
        vd_answer=(self.epoch!='eval/' and os.environ['OCTO_ARM']=='OctoVD'
                   and os.environ['INA_BENCH'] in ('crux','erdos')
                   and phase in ('vd-vote-generate','vd-vote-regenerate','vd-tail-regenerate','solver'))
        if os.environ['OCTO_ARM']!='OctoAgent0':
            stops=['</answer>'] if prompts[0].endswith('<answer>\n(1)') else None
            if (self.epoch!='eval/' and os.environ['OCTO_ARM']=='OctoVD'
                    and phase in ('generate','regenerate')):
                stops=['</question>']
            if vd_answer:
                assert all(p.endswith('<answer>') for p in prompts)
                stops=['</answer>']
            if (self.epoch!='eval/' and os.environ['OCTO_ARM']=='OctoCP'
                    and os.environ['INA_BENCH']=='crux' and phase in ('solver','probe-labels','cp-check')):
                stops=['</answer>']
        params=[SamplingParams(n=n,temperature=0 if greedy else 1.,max_tokens=caps[i],stop=stops,
                               include_stop_str_in_output=True,seed=(int(key[:7],16)+i*n),stop_token_ids=[128001]) for i in range(len(inp))]
        import knights_k2 as k2
        k2.sampling(self.tok,prompts,params,SamplingParams)
        sched=self.llm.llm_engine.scheduler
        assert len(sched)==1
        sc=sched[0].scheduler_config
        n0=sc.max_num_seqs
        kv=self.llm.llm_engine.cache_config
        assert kv.block_size==16 and not kv.enable_prefix_caching
        per=[(len(x)+k+15)//16+1 for x,k in zip(inp,caps,strict=True)]
        limit=24 if self.epoch=='eval/' else min(n0,(kv.num_gpu_blocks-160)//max(per))
        worst=sum(sorted([p for p in per for _ in range(n)],reverse=True)[:limit])
        assert n<=limit<=n0 and worst+160<=kv.num_gpu_blocks,(tag,n,limit,worst,kv.num_gpu_blocks)
        before=sched[0].num_cumulative_preemption
        try:
            sc.max_num_seqs=limit
            outs=self.llm.generate([dict(prompt_token_ids=x) for x in inp],params,use_tqdm=False)
        finally:
            sc.max_num_seqs=n0
        preempt=sched[0].num_cumulative_preemption-before
        if preempt:raise RuntimeError((tag,"KV preemptions",preempt))
        # Scoring sees the full tagged answer. Only sampled ids enter the learner.
        rows=[[dict(y=('<answer>' if vd_answer else '')+o.text,ids=list(o.token_ids),stop=o.finish_reason) for o in s.outputs] for s in outs]
        assert len(rows)==len(prompts) and all(len(r)==n for r in rows)
        k2.unpack(self.tok,prompts,rows)
        info=dict(k2=k2.audit(self.tok,prompts,rows),tag=tag,worst=worst,blocks=kv.num_gpu_blocks,preemptions=preempt,before=n0,limit=limit,restored=sc.max_num_seqs,
                  truncated=sum(x['stop']=='length' for r in rows for x in r),model=self.label,cap=cap,n=n,groups=len(rows),
                  tokens=sum(len(x['ids']) for r in rows for x in r),sec=round(time.time()-started,2))
        print('GENERATED',info,flush=True)
        self.meter.append(info)
        if not self.epoch:save(cache,dict(**info,prompts=prompts,rows=rows))
        return rows
