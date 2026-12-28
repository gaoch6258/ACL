"""Build train and evaluation records from official releases. See sources.json."""
import argparse
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys




def row(key, prompt, answer):
    return dict(id=str(key), question=prompt, gold=json.dumps(answer,ensure_ascii=False))


def make(root, name):
    src=root/'upstream'
    if name!='crux':import pyarrow.parquet as pq
    if name=='knights':
        for sp in ('train',):
            for f in sorted((src/'logic-rl/instruct').glob('*/'+sp+'.parquet')):
                for i,r in enumerate(pq.read_table(f).to_pylist()):
                    yield sp,row(f'{f.parent.name}-{i}',r['prompt'][0]['content'],r['reward_model']['ground_truth']['solution_text_format'])
    if name=='erdos':
        import networkx as nx
        for sp in ('train',):
            for i,r in enumerate(pq.read_table(src/'Erdos/data'/f'{sp}.parquet').to_pylist()):
                if r['task'] not in ('connected_component_number','diameter','triangles'):continue
                if r['direction']!='undirected':continue
                lo,hi=ast.literal_eval(r['nodes'])
                g=nx.Graph();g.add_nodes_from(range(lo,hi+1));g.add_edges_from(ast.literal_eval(r['edges']))
                if r['task']=='diameter' and not nx.is_connected(g):continue
                value={'connected_component_number':nx.number_connected_components,'diameter':nx.diameter,
                       'triangles':lambda g:nx.triangles(g,int(r['samples']))}[r['task']](g)
                if str(value)!=str(r['answer']):raise ValueError((r['task'],i,value,r['answer']))
                yield sp,row(f"{r['task']}-{i}",r['prompt']+'\nGive your final integer inside <answer>...</answer>.',value)
    if name=='crux':
        def prompt(code,call):
            return 'Predict the exact return value of this Python call. Return only the Python literal in <answer>...</answer>.\n'+code+'\nCall: '+call
        for i,r in enumerate(json.loads((src/'CodeReasoner-Dataset/dataset_rl.json').read_text())):
            if '== ????' not in r['prompt_str']:continue
            try:ast.literal_eval(r['result'].strip())
            except (ValueError,SyntaxError):continue
            try:
                fn=next(n.name for n in ast.parse(r['func_str']).body if isinstance(n,ast.FunctionDef))
            except (SyntaxError,StopIteration):continue
            yield 'train',row(i,prompt(r['func_str'],f"{fn}({r['func_args']})"),r['result'].strip())

# Original code execution audit exclusions (row indices only).
REJECT={18438, 11784, 16908, 16911, 1048, 15386, 8220, 7199, 18464, 16930, 11299, 9765, 10289, 16945, 5687, 13369, 15929, 4690, 14931, 13399, 8796, 2655, 8289, 2664, 4201, 18540, 8309, 9337, 8830, 17023, 2176, 11391, 7808, 6277, 7309, 4753, 15515, 15525, 18597, 3750, 5287, 12969, 1705, 6314, 8875, 6830, 4788, 5301, 4287, 721, 4818, 6866, 15574, 5339, 15072, 10980, 1255, 16114, 8946, 14080, 16131, 1797, 5383, 7944, 11535, 11536, 12058, 10013, 17697, 7973, 7974, 14632, 5416, 13621, 3899, 1345, 4930, 8515, 17732, 13130, 1356, 4435, 13652, 15193, 12636, 13150, 5474, 10093, 12145, 18302, 11661, 18318, 1938, 11672, 1944, 4509, 8098, 14759, 2484, 948, 15802, 16316, 5567, 6082, 14275, 6603, 3533, 10195, 11248, 14321, 13810, 4083, 8187, 18431}
def convert(root,tests,b):
    expected={f:h for h,f in map(str.split,Path('grpo.sha256').read_text().splitlines())}
    dirs=['crux','knights','erdos']
    folders=[b] if b in dirs else sorted({k.split('/')[1] for k in expected}-set(dirs))
    for name in folders:
        dest=root/'data'/name/'train.jsonl'
        target=expected[f'data/{name}/train.jsonl']
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==target:continue
        held=set()
        for key,digest in expected.items():
            if key.startswith('data/'+name+'/test'):
                raw=(tests/key).read_bytes()
                assert hashlib.sha256(raw).hexdigest()==digest,key
                held.update(json.loads(x)['question'] for x in raw.splitlines())
        if b=='omega6':
            import pyarrow.parquet as pq
            file=root/'upstream'/'omega-explorative'/('arithmetic_gcd' if name=='omega' else name)/'train-00000-of-00001.parquet'
            rows=[row(r['id'],r['messages'][0]['content'],int(r['ground_truth'])) for r in pq.read_table(file).to_pylist()]
        else:
            rows=[r for sp,r in make(root,b) if sp=='train' and r['question'] not in held and not (b=='crux' and int(r['id']) in REJECT)]
        data=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode()
        digest=hashlib.sha256(data).hexdigest()
        print(name,len(rows),digest,flush=True)
        if digest!=target:raise ValueError('train mismatch '+name)
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.pending')
        tmp.write_bytes(data)
        tmp.replace(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('test_cache',type=Path)
    p.add_argument('benches',nargs='+',choices=['crux','knights','erdos','omega6'])
    args=p.parse_args()
    for b in args.benches:convert(args.root,args.test_cache,b)
