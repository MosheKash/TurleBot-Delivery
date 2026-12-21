"""Find a house by color. There is one house per color; house numbers are ignored."""
import json


class FakeHouses:
    def __init__(self, colors):
        self.by_color = {c: dict(color=c, x=0.0, y=0.0, w=0.2, h=0.2) for c in colors}

    ready = True

    def find(self, color):
        return self.by_color.get(color)

    def reset(self):
        pass


class SemanticHouses:
    """Fed with /semantic_map/houses. Not ready until a list arrives for the current map."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.ready, self.by_color = False, {}

    def update(self, text):
        found = {}
        for h in json.loads(text):          # biggest first, so keep the first per color
            found.setdefault(h['color'], h)
        self.by_color, self.ready = found, True

    def find(self, color):
        return self.by_color.get(color)
