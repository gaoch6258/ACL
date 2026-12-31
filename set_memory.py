"""Historical references from completed rounds only. No solver answers enter the memory."""


class Memory:
    def __init__(self):
        self.data = {}
        self.categories = {}
        self.instances = {}

    def add(self, topic, shape, key, obj, hits, r):
        if key not in self.data:
            cats = self.categories.setdefault(topic, [])
            if (topic, shape) not in self.instances:
                self.instances[topic, shape] = []
                cats.append(shape)
            self.instances[topic, shape].append(key)
        self.data[key] = dict(obj=obj, hits=hits, round=r)

    def refs(self, topic, rng):
        cats = self.categories.get(topic, [])
        if not cats:
            return []
        keys = []
        for shape in rng.sample(cats, min(4, len(cats))):
            keys.append(rng.choice(self.instances[topic, shape]))
        if len(keys) < 4:
            other = [
                k
                for shape in cats
                for k in self.instances[topic, shape]
                if k not in keys
            ]
            keys += rng.sample(other, min(len(other), 4 - len(keys)))
        return [self.data[k] for k in keys]
