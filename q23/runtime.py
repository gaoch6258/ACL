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

class Engine:
    def __init__(self):
        from vllm import LLM
        from transformers import AutoTokenizer
        random.seed(SEED)
        torch.manual_seed(SEED)
        if os.getenv('Q23_COMPAT'):
            from compat import register
            register()
        self.tok=AutoTokenizer.from_pretrained(MODEL)
        self.llm=LLM(model=MODEL,dtype='bfloat16',seed=SEED,gpu_memory_utilization=0.9 if os.getenv('GB_Q23')=='8' else 0.63,swap_space=0,
                     num_gpu_blocks_override=int(os.environ['KV_BLOCKS']) if 'KV_BLOCKS' in os.environ else None,
                     max_model_len=6144, max_num_seqs=int(os.getenv("MAX_SEQ","72")), enable_sleep_mode=False,
                     enable_prefix_caching=False, enforce_eager=False)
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
        return self.tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True)
    def gen(self,tag,prompts,n,cap,greedy=False):
        from vllm import SamplingParams
        tag=self.epoch+tag
        key=hashlib.sha256(json.dumps([self.label,tag,prompts,n,cap,greedy,SEED]).encode()).hexdigest()
        cache=OUT/'generations'/(key+'.json')
        if not self.epoch and cache.exists():
            return json.loads(cache.read_text())['rows']
        started=time.time()
        inp=[self.tok.encode(x,add_special_tokens=False) for x in prompts]
        assert max(map(len,inp))+cap<=6144,(tag,max(map(len,inp)),cap)
        params=[SamplingParams(n=n,temperature=0 if greedy else (1. if os.getenv("SOC_PPO")=="1" else .8),max_tokens=cap,
                               stop=['</answer>'] if prompts[i].endswith('<answer>\n(1)') else None,
                               include_stop_str_in_output=True,seed=(int(key[:7],16)+i),stop_token_ids=[151645,151643]) for i in range(len(inp))]
        engine=self.llm.llm_engine
        sched=getattr(engine,"scheduler",[])
        def preemptions():
            return sum(s.num_cumulative_preemption for s in sched) if sched and all(hasattr(s,"num_cumulative_preemption") for s in sched) else None
        before=preemptions()
        cfg=[]
        eval_seqs=None
        # V0, single synchronous caller. Change only the per-step scheduling limit.
        if getattr(self,"limit_eval",False) and self.epoch=="eval/":
            if len(sched)!=1 or not hasattr(sched[0],"scheduler_config"):
                raise RuntimeError("unverified eval scheduler")
            sc=sched[0].scheduler_config
            cfg.append((sc,sc.max_num_seqs))
            sc.max_num_seqs=24
            eval_seqs=sc.max_num_seqs
        try:
            outs=self.llm.generate([dict(prompt_token_ids=x) for x in inp],params,use_tqdm=False)
        finally:
            for sc,old in cfg:sc.max_num_seqs=old
        rows=[[dict(y=o.text,ids=list(o.token_ids),stop=o.finish_reason) for o in s.outputs] for s in outs]
        assert len(rows)==len(prompts) and all(len(r)==n for r in rows)
        info=dict(tag=tag,truncated=sum(x['stop']=='length' for r in rows for x in r),
                  preemptions=preemptions()-before if before is not None else None,model=self.label,cap=cap,n=n,groups=len(rows),
                  tokens=sum(len(x['ids']) for r in rows for x in r),sec=round(time.time()-started,2))
        if cfg:
            info.update(eval_seqs=eval_seqs,train_seqs=cfg[0][1],restored_seqs=cfg[0][0].max_num_seqs)
        print('GENERATED',info,flush=True)
        self.meter.append(info)
        if not self.epoch:save(cache,dict(**info,prompts=prompts,rows=rows))
        return rows
