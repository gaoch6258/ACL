"""Validate a real parent on CPU before scheduling the paired job."""
import os
from pathlib import Path
import freeze_branch as fb, higher
from rsi.core.config import load
import torch
pin=Path(os.environ['INA_PARENT_PIN'])
old=torch.load(pin/'state.pt',weights_only=False,map_location='cpu')['meta']
for arm in ('HFON','HFOFF'):
 cfg=load('configs/mt_o1_erdos.yaml',['name=native-'+arm+'-erdos-formal','policy.model=/tmp/q23-4b','solve.probes=[]','policy.updates_per_round=1','policy.train_token_budget=3072','policy.dtype=bf16','policy.sleep_between_phases=false','policy.gpu_memory_utilization=0.68','policy.prefix_caching=false','policy.gradient_checkpointing=true','policy.lr=0.00001','run.question_budget=30000','run.seed=17','run.eval_every_questions=1024','run.save_every=4','run.eval_limit=0'])
 meta=dict(arm=arm,config=cfg.to_dict(),erdos_sha256=old['erdos_sha256'],versions=old['versions'],seeds=[17,18,19],train_max_seqs=24,eval_max_seqs=24)
 higher.meta_update(meta,True,Path('.'))
 assert meta['delayed']==(arm=='HFON') and meta['student_feedback']
 assert fb.configure(meta,Path('.'))
 s=fb.load(meta)
 assert meta['acceptance_rounds']==[103,110] and s['questions']==6000
 assert higher.active(arm,101)==(True,False,True)
 print('matched',arm,s['round'],s['questions'],meta['delayed'],s['digests'][1][:12])
