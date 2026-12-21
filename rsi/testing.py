"""Fakes for tests and dry runs: char tokenizer, scripted backend, recording learner."""
from pathlib import Path


class CharTokenizer:
    """One token per character; enough for prompts, letters and parsing in tests."""
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr(i) for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return ''.join(f'<{m["role"]}>{m["content"]}</{m["role"]}>' for m in messages) + '<assistant>'


def script(idea_rate=0.0, correct_rate=0.5):
    def run(req, rng):
        prompt = ''.join(chr(i) for i in req.prompt_ids)
        if req.allowed_ids is not None:
            letters = [chr(i) for i in req.allowed_ids]
            if prompt.endswith('Choice: '):
                pick = letters[0] if rng.random() >= idea_rate or len(letters) == 1 else rng.choice(letters[1:])
                return [ord(pick)], False
            return [ord(rng.choice(letters)) for _ in range(req.fixed_length)], False
        if 'Write one short strategy' in prompt:
            text = f'vary the pattern {rng.randint(0, 99)}'
        else:
            text = r'\boxed{%d}' % rng.randint(0, 3)
        return [ord(c) for c in text], False
    return run


class FakeLearner:
    def __init__(self):
        self.samples = []
        self.steps = 0
        self.opt = type('O', (), {'state_dict': lambda self: {}})()

    def accumulate(self, samples):
        self.samples.append(samples)
        return dict(tokens=sum(len(s.completion_ids) for s in samples), samples=len(samples), kl=0.0)

    def step(self, comm):
        self.steps += 1
        return 0.5

    def adapter_state(self):
        return {}

    def load_state(self, a, o):
        pass

    def save_adapter(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        return str(path)


class ThreadComm:
    """In-process stand-in for Comm across threads (one instance per rank, shared board)."""

    def __init__(self, rank: int, world: int, board: dict):
        import threading
        self.rank, self.world = rank, world
        self._board = board
        board.setdefault('cv', threading.Condition())
        board.setdefault('data', {})
        self._step = 0

    @property
    def is_main(self):
        return self.rank == 0

    def all_gather(self, obj):
        import copy
        self._step += 1
        cv, data = self._board['cv'], self._board['data']
        with cv:
            data[(self._step, self.rank)] = copy.deepcopy(obj)
            cv.notify_all()
            cv.wait_for(lambda: all((self._step, r) in data for r in range(self.world)), timeout=60)
            return [copy.deepcopy(data[(self._step, r)]) for r in range(self.world)]

    def broadcast(self, obj, src=0):
        return self.all_gather(obj if self.rank == src else None)[src]

    def barrier(self):
        self.all_gather(None)

    def all_reduce_(self, tensors):
        raise AssertionError('students must not exchange gradients')
