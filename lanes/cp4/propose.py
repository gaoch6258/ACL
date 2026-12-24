"""Only domain descriptions. Do not import any local benchmark training package here."""
import re
from runtime import CAP,OUT,save
TOPIC={
 'crux': 'Python output prediction. Write a complete deterministic short Python function and a specific call. Ask for its return value as one Python literal. No external packages or I/O.',
 'omega6': 'mathematics in one of these topics of your choice: greatest common divisor, second largest distinct prime factor, matrix determinant modulo 1000, matrix rank, solving for the first unknown of a linear system or rotating a colored polygon. The requested result should be a single integer.',
 'knights': 'Knights and Knaves puzzles. Every knight tells the truth, every knave lies. Give all statements in full. Ask for the unique identities of all characters, in order of introduction, as a string of K (knight) and N (knave).',
 'erdos': 'undirected simple graph reasoning. Specify the graph completely. Ask for one integer: number of connected components, diameter of a connected graph, or number of triangles containing a specified vertex.'}
def question(e,m,b,refs=()):
    topic=TOPIC[b]
    if m=='rzero' and b=='knights':
        topic='Knights and Knaves. Use distinct English first names. Every knight tells the truth and every knave lies. State every claim in plain English. Ask for the unique identity of every person.'
    if m=='sqlm' and b!='omega6':
        return e.chat('Write exactly one new self-contained exercise. Topic: '+topic+' Include all inputs. Do not solve it or show an answer. Output the complete question only.')
    if m=='sqlm':
        return e.chat('Create three diverse, challenging, self-contained problems about '+topic+
                      ' Do not solve them. Then select the last one and put it in the format: Selected Question: <question>')
    s=('You are an expert problem setter. Design a brand-new, non-trivial problem about '+topic+
       ' Avoid reusing textbook or famous contest problems. Aim for fewer than 30 percent of advanced high-school students to solve it. '
       r'Return <question>the full problem statement</question> followed by \boxed{final answer}. Do not include any explanations.')
    if refs:
        s+='\nExamples from your own previous generations:\n'+'\n'.join(refs)
    return e.chat('Generate one new, challenging reasoning question now. Use complete inputs. Close the </question> tag before writing the boxed answer.',s)+'<question>\n'
def parse(m,s,b):
    if m=='sqlm':
        if b!='omega6': return s.strip()
        parts=re.split(r'(?i)selected\s+(?:question|problem)\s*\*{0,2}\s*:',s)
        return parts[-1].strip(' *\n') if len(parts)>1 else ''
    s='<question>'+s
    a=re.findall(r'(?is)<question>(.*?)</question>',s)
    return a[-1].strip() if a and r'\boxed{' in s else ''
def first(e,m):
    pr=[question(e,m,b) for b in CAP]
    gs=e.gen(m+'-cold',pr,8 if m!='grsp' else 16,768)
    return {b:(p,g) for b,p,g in zip(CAP,pr,gs)}
def skill_init(e):
    from logical_reasoning.compiler_resources import compiler_authoring_guide
    p=e.chat('Invent one reusable logical skill for designing and solving unique-solution ZebraLogic grid puzzles. '
             'Do not provide a puzzle. Return only JSON with string fields name, description, reference, generator_hints, solver_rules, and a compiler_spec object. '
             'compiler_spec must contain preferred_types (list of supported types), fixed_limit (integer 0-2) and seed_steps (list of objects with op and params). '
             +compiler_authoring_guide())
    return e.gen('skill-induce',[p],8,768)[0]
def azr_request(t):
    # Same task as the AZR source. Declare this validation sandbox's supported Python subset.
    import azr_prompts as ap
    return (t.format(remove_input_from_snippet_prompt=ap.remove_input_from_snippet_prompt,
                     remove_after_return_prompt='')
            .replace('where custom classes are allowed, which should be defined at the top of the code snippet','only plain functions')
            .replace('All imports and class definitions should be at the very top of the code snippet',
                     'Use only pure functions and built-in data types. No imports, classes, objects or top-level assignments.'))
def azr_init(e):
    import azr_prompts as ap
    prompts=[e.chat(azr_request(t)+'\n```python\ndef f(x):\n    return x\n```\n```input\n1\n```')
             for t in (ap.code_output_prompt,ap.code_input_prompt)]
    return prompts,e.gen('azr-seed',prompts,8,1024)
if __name__=='__main__':
    from runtime import Engine
    e=Engine()
    for m in ('sqlm','rzero','grsp'):
        for b,(p,g) in first(e,m).items():
            print(m,b,'parsed',sum(bool(parse(m,x['y'],b)) for x in g))
    skill_init(e)
    azr_init(e)
