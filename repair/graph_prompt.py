"""Graph induction uses the same field names at training and grading time."""
from pathlib import Path
import sys,shutil,json,hashlib
src,dst=map(Path,sys.argv[1:])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for n,h in json.loads((src/'sha.json').read_bytes()).items():assert sha(src/n)==h
shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__'))
p=dst/'azr_domains_v2.py'
s=p.read_text()
i=s.index("        return ('Problem: '+body+",s.index("if b=='erdos' and k=='induction':"))
j=s.index('    return e.chat(body+',i)
s=s[:i]+r'''        prompt=('Infer the hidden graph operation and parameters from pairs [input, result]. '
                'Your answer is one JSON object. Choose the query and vertex count yourself. '
                'Vertex IDs start at zero. One field must be the literal string "$". '
                'When the input is an edge list, replace the whole edges field, including brackets. '
                'When the input is a vertex, provide actual edges and replace only node. '
                'These are examples of syntax, with arbitrary counts, not solutions.\n'
                '<answer>{"query":"components","edges":"$","n":6}</answer>\n'
                '<answer>{"query":"diameter","edges":"$","n":9}</answer>\n'
                '<answer>{"query":"triangles","node":"$","n":4,"edges":[[0,1],[1,2],[2,0]]}</answer>\n'
                'Description: '+t['msg']+'\nPairs: '+pretty(t['pairs'][:t['public']])+
                '\nContinue the JSON. Close it with }</answer>. It must also work on hidden inputs.')
        return e.chat(prompt)+'<answer>{"query":"'
'''+s[j:]
assert s.count("""s='<answer>{"n":'+s""")==1
p.write_text(s.replace("""s='<answer>{"n":'+s""","""s='<answer>{"query":"'+s"""))
p=dst/'runtime.py'
s=p.read_text()
assert s.count("""'<answer>{"n":'""")==1
p.write_text(s.replace("""'<answer>{"n":'""","""'<answer>{"query":"'"""))
for p in dst.rglob('*.py'):compile(p.read_bytes(),str(p),'exec')
(dst/'sha.json').write_text(json.dumps({str(p.relative_to(dst)):sha(p) for p in dst.rglob('*.py')},sort_keys=True))
