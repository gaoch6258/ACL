"""Hide only the solve evidence, preserving prompt history and context truncation."""
import json
def remove_evidence(prompt):
    head,sep,tail=prompt.partition('Your attempts: ')
    if not sep:
        raise ValueError('Missing solve evidence')
    rows,off=json.JSONDecoder().raw_decode(tail)
    assert len(rows)==1 and 'correct_out_of_8' in rows[0]
    src=[{'problem':rows[0]['problem']}]
    out=head+sep+json.dumps(src,separators=(',',':'))+tail[off:]
    assert 'your_answers_correctness_count' not in out
    return out
