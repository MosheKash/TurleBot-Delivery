"""Test F data: the voice eval set for the new arena (houses red, green, blue, purple).

  python make_commands2.py   -> data/commands2.jsonl

From the 58 sentences of ros2_ws/src/voice_command/eval/commands.jsonl: yellow and orange
(no longer houses) are replaced by an arena color the sentence does not use yet, and new
cases are added:
  - "green house" spoken (Whisper may write "greenhouse") and typed "greenhouse" (text only)
  - self-corrections with "no wait" (Whisper wrote "no weight" on 11-16)
  - "yellow" as a color that is no longer a house (intent none)
Fields: text, context, intent, stops, audio (false = typed only, no TTS clip), tag.
The robot's color list for this set is ARENA_COLORS.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', '..', 'ros2_ws', 'src', 'voice_command', 'eval', 'commands.jsonl')
ARENA_COLORS = ['red', 'green', 'blue', 'purple']
ORDER_CTX = 'Current order: red, blue 3, green. Next house: blue 3.'

NEW = [
    # spoken "green house": Whisper may join it into "greenhouse"
    ('Go to the green house first, then the red house.', '', 'new_order', [('green', -1), ('red', -1)], True, 'greenhouse'),
    ('Add the green house at the end.', 'Current order: red, blue. Next house: red.', 'add_stops', [('green', -1)], True, 'greenhouse'),
    ('Deliver to the green house and then the purple house.', '', 'new_order', [('green', -1), ('purple', -1)], True, 'greenhouse'),
    ('The green house is done, skip it.', ORDER_CTX, 'remove_stop', [('green', -1)], True, 'greenhouse'),
    # typed "greenhouse" (what Whisper writes): tests the parser's split
    ('Skip the greenhouse.', ORDER_CTX, 'remove_stop', [('green', -1)], False, 'greenhouse'),
    ('Go to the greenhouse, then the purple house.', '', 'new_order', [('green', -1), ('purple', -1)], False, 'greenhouse'),
    ('the greenhouse then red', '', 'new_order', [('green', -1), ('red', -1)], False, 'greenhouse'),
    # self-corrections
    ('Purple, no wait, green.', '', 'new_order', [('green', -1)], True, 'no_wait'),
    ('Go to blue, no wait, I mean red, then purple.', '', 'new_order', [('red', -1), ('purple', -1)], True, 'no_wait'),
    # colors that are not houses any more
    ('Go to the yellow house.', '', 'none', [], True, 'not_a_house'),
    ('Take this to the orange one.', '', 'none', [], True, 'not_a_house'),
]


def main():
    out = []
    for line in open(SRC):
        if not line.strip():
            continue
        c = json.loads(line)
        if c['text'] == 'Go to the pink house.':
            c['tag'] = 'not_a_house'
        used = set(re.findall(r'[a-z]+', c['text'].lower())) & set(ARENA_COLORS)
        mapping = {}
        for old in ('yellow', 'orange'):
            if re.search(old, c['text'], re.I):
                new = next(x for x in ('purple', 'green', 'red', 'blue') if x not in used)
                mapping[old] = new
                used.add(new)
        for old, new in mapping.items():
            c['text'] = re.sub(old, new, c['text'])
            c['text'] = re.sub(old.capitalize(), new.capitalize(), c['text'])
            for s in c['stops']:
                if s['color'] == old:
                    s['color'] = new
        if mapping:
            c['tag'] = 'recolored'
        c.setdefault('tag', 'original')
        c['audio'] = True
        out.append(c)
    for text, ctx, intent, stops, audio, tag in NEW:
        out.append({'text': text, 'context': ctx, 'intent': intent,
                    'stops': [{'color': a, 'number': b} for a, b in stops], 'audio': audio, 'tag': tag})
    path = os.path.join(HERE, 'data', 'commands2.jsonl')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for c in out:
            f.write(json.dumps(c) + '\n')
    print(f'{len(out)} cases ({sum(c["audio"] for c in out)} with audio) -> {path}')
    for c in out:
        if c['tag'] != 'original':
            print(f"  [{c['tag']}] {c['text']}  -> {c['intent']} {[s['color'] for s in c['stops']]}")


if __name__ == '__main__':
    main()
