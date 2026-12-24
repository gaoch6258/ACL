"""Use a pinned GZ2 parent and the original Crater environment. Isolate mixed lanes."""
from pathlib import Path
import json,hashlib,sys,shutil,tarfile,subprocess,tempfile
here=Path(__file__).resolve().parent
old='c5241ceb87d624438851649f769d81e2d7f17efb774346d8da63822961e99836'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build(root,stage):
    src=root.parent/'9ee51f4'
    assert sha(root/'orig.tgz')==old
    assert sha(src/'sha.json')=='69db71bbd4ae1c1d70839aeb395d2d51112e575410aca42105bbdfb3444095ec'
    with tarfile.open(root/'orig.tgz') as t:t.extractall(stage,filter='data')
    ko=stage/'ko'
    for n,h in json.loads((src/'sha.json').read_bytes()).items():
        assert sha(src/n)==h,n
        (ko/n).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src/n,ko/n)
    for n in ('archive_ko.py','tasks_ko.py','test_ko.py','gate_ko.py','start_ko.sh'):
        shutil.copyfile(here/n,ko/n)
    shutil.copyfile(src.parent/'ops2/verify.py',ko/'verify.py')
    for n in ['knights.json','omega6.json','kk_score.py','heldout.py','compat.py']:
        shutil.copyfile(stage/n,ko/n)
    def edit(n,a,b):
        p=ko/(n+'.py') if n!='remote' else stage/'remote.sh'
        s=p.read_text()
        assert s.count(a)==1,(n,a)
        p.write_text(s.replace(a,b))
    edit('remote','  args=(online.py "$m" "$b")','''  if [[ $op == gzero-knights || $op == gzero-omega6 ]];then
   bash ko/start_ko.sh "$b" || return "$?"
   continue
  fi
  args=(online.py "$m" "$b")''')
    edit('gz_policy',"revision='GZ2'","revision='GZ2-KO'")
    edit('gz_tasks','from structure import prompt,canonical,ask,answer,typed,audit_gold','from tasks_ko import prompt,canonical,ask,answer,prefix_for,audit_gold')
    edit('gz_tasks',"""prefix='<question>\\ndef f(' if b=='crux' else '<question>{"n":'""","prefix=prefix_for(b)")
    edit('gz_tasks','if not q or not h or a',"""if any((prefix+a['y']).count(t)!=1 for t in ('<question>','</question>','<hint>','</hint>')) or not q or not h or a""")
    edit('gz_tasks',"""    after='Assistant:' if b=='erdos' else ''
    ps=[e.chat(ask(b,q))+after for _,q,_ in valid]
    hs=[e.chat(ask(b,q,h))+after for _,q,h in valid]""","""    ps=[ask(e,b,q) for _,q,_ in valid]
    hs=[ask(e,b,q,h) for _,q,h in valid]""")
    edit('gz_tasks','typed(audit_gold(b,meta[i][0]))','audit_gold(b,meta[i][0])')
    edit('gz_tasks','typed(v)==y','v==y')
    for a in 'oca':edit('gz_tasks',f'answer(b,{a})',f'answer(b,{a},meta[i][0])')
    edit('gz_tasks',"if (i,j) not in ds","if not a['ids']:err='empty_reject'\n            elif (i,j) not in ds")
    edit('gz_tasks','len(w)>=3','len(w)>=4')
    edit('official_parse','import regex as re','import re')
    edit('online',"b in ('crux','erdos')","b in ('knights','omega6')")
    edit('online',"    ck=OUT/'ckpt'","    import archive_ko\n    archive_ko.drain()\n    ck=OUT/'ckpt'")
    edit('online',"if __name__=='__main__':main(sys.argv[1],sys.argv[2],'--smoke' in sys.argv)","""if __name__=='__main__':
    import archive_ko
    try:main(sys.argv[1],sys.argv[2],'--smoke' in sys.argv)
    finally:archive_ko.drain()""")
    edit('runtime',"if tag.split('/')[-1] in ('generate-hard','regenerate-hard','solver') else None","if tag.split('/')[-1] in ('generate-hard','regenerate-hard','solver') or prompts[i].endswith('<answer>\\n(1)') else None")
    edit('runtime','seed=(int(key[:7],16)+i)',"seed=SEED if self.epoch=='eval/' else (int(key[:7],16)+i)")
    edit('runtime','        info=dict(tag=tag,',"""        if self.epoch=='eval/' and any(a['stop'] not in ('stop','length') for row in rows for a in row):
            raise RuntimeError('incomplete evaluation')
        info=dict(tag=tag,""")
    edit('lora_online',"    def snapshot(self, meta):\n        root = OUT/'ckpt'","""    def snapshot(self,meta):
        import archive_ko
        archive_ko.snapshot(self,meta,OUT/'ckpt')

    @torch.no_grad()
    def _snapshot_local(self,meta,root):""")
    edit('lora_online','    def restore(self, verify=False):',"""    def restore(self, verify=False):
        import archive_ko
        archive_ko.drain()""")
    for p in ko.rglob('*.py'):compile(p.read_text(),p.name,'exec')
    for p in [ko/'start_ko.sh',stage/'remote.sh']:subprocess.run(['bash','-n',str(p)],check=True)
    (ko/'files.sha').write_text(''.join(f'{sha(p)}  {p.relative_to(ko)}\n' for p in sorted(ko.rglob('*')) if p.is_file()))
    subprocess.run([sys.executable,'-B','test_ko.py'],cwd=ko,check=True)
    # Only the exact router insertion may differ in the parent release.
    for p in (root/'orig').rglob('*'):
        if p.is_file() and p.name!='remote.sh' and '__pycache__' not in str(p):
            assert sha(p)==sha(stage/p.relative_to(root/'orig'))
    out=root/(sha(ko/'files.sha')[:12]+'.tgz')
    with tarfile.open(out,'w:gz') as t:
        for p in sorted(stage.iterdir()):t.add(p,arcname=p.name)
    dest=root/(sha(out)+'.tgz')
    out.rename(dest)
    print(dest.name)
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(dir=root) as tmp:build(root,Path(tmp))
