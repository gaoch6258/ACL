"""Octo Knights K2. Only the question determines player names/order. No access to gold."""
import re
from functools import lru_cache

VERSION = 'octo-knights-k2'
END = '\nRoles:'
TAG = '\nK2 order: '


def checked(names):
    if not (2 <= len(names) <= 22 and len(set(names)) == len(names)
            and all(re.fullmatch('[A-Za-z]{1,32}', x) for x in names)):
        raise ValueError('ambiguous Knights roster')
    return tuple(names)


def players(q):
    m = re.search(r'\bYou meet (\d+) inhabitants: ([^.]+)\.', q)
    if m:
        names = [v for v in re.findall('[A-Za-z]+', m[2]) if v != 'and']
        if len(names) != int(m[1]):
            raise ValueError('invalid Knights count')
        return checked(names)
    m = re.search(r'(?im)^Speakers: *([A-Za-z ,]+)\.?\s*$', q)
    if m:
        return checked([v for v in re.findall('[A-Za-z]+', m[1]) if v.lower() != 'and'])
    return checked(re.findall(r'(?m)^([A-Za-z]+) says that ', q))


def prompt(q):
    names = players(q)
    return ('Question: ' + q + '\nReturn one letter per person in the listed order. '
            'K = knight (truthful), N = knave (lying).'
            + TAG + ' | '.join(names) + END)


def roster(p):
    if not isinstance(p, str) or not p.endswith(END) or TAG not in p:
        return ()
    return checked(p[:-len(END)].rsplit(TAG, 1)[1].split(' | '))


@lru_cache(maxsize=8)
def tokens(tok):
    pair = tuple(tok.encode(c, add_special_tokens=False) for c in 'KN')
    if any(len(v) != 1 or tok.decode(v) != c for v, c in zip(pair, 'KN')) or pair[0] == pair[1]:
        raise ValueError('Octo K/N tokenizer mismatch')
    return pair[0][0], pair[1][0]


def allowed(tok, p):
    return list(tokens(tok)) if roster(p) else None


def render(p, ids, tok):
    names = roster(p)
    pair = tokens(tok)
    if not names or len(ids) != len(names) or any(i not in pair for i in ids):
        raise ValueError('invalid or incomplete role sequence')
    # Existing verifier supplies the first "(1)" and answer prefix.
    rows = [f"({j}) {name} is a {'knight' if i == pair[0] else 'knave'}"
            for j, (name, i) in enumerate(zip(names, ids, strict=True), 1)]
    return '\n'.join(rows)[3:] + '\n</answer>'


def sampling(tok, prompts, params, constructor):
    for i, p in enumerate(prompts):
        names = roster(p)
        prev = params[i]
        if names:
            if len(names) > prev.max_tokens:
                raise ValueError('K2 exceeds solver budget')
            params[i] = constructor(n=prev.n, temperature=prev.temperature, seed=prev.seed,
                                    min_tokens=len(names), max_tokens=len(names),
                                    allowed_token_ids=list(tokens(tok)), stop_token_ids=[128001])


def unpack(tok, prompts, rows):
    for p, batch in zip(prompts, rows, strict=True):
        if roster(p):
            for item in batch:
                item['y'] = render(p, item['ids'], tok)
                item['stop'] = 'stop'


def audit(tok, prompts, rows):
    ids = [item['ids'] for p, group in zip(prompts, rows, strict=True) if roster(p) for item in group]
    if not ids:
        return {}
    k, n = tokens(tok)
    return dict(protocol=VERSION, samples=len(ids), all_K=sum(set(x)=={k} for x in ids),
                all_N=sum(set(x)=={n} for x in ids), K=sum(x.count(k) for x in ids),
                positions=sum(map(len, ids)))
