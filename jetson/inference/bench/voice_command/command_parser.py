"""Turn a free-form transcript into one validated robot command.

Pure Python (no ROS, standard library only) so it can be tested anywhere.

Steps, cheapest first:
  1. keyword  - a short "stop" / "halt" acts at once, without waiting for the LLM
  2. rules    - plain color lists and yes/no replies (order_parser), no LLM needed
  3. llm      - everything else goes to a local LLM through an OpenAI-style
                /v1/chat/completions endpoint (llama.cpp server, Ollama, ...), with
                the output forced to a JSON schema
Every result is checked by `validate` before it is returned.
"""

from dataclasses import dataclass, field
import json
import time
from typing import List, Optional, Sequence
import urllib.error
import urllib.request

from voice_command.order_parser import (
    DEFAULT_COLORS, NUMBER_ANY, Stop, classify_command, parse_order, tokenize)

INTENTS = (
    'new_order', 'add_stops', 'remove_stop', 'cancel_order', 'stop', 'resume',
    'return_home', 'confirm', 'deny', 'status', 'none',
)
NEEDS_STOPS = frozenset({'new_order', 'add_stops', 'remove_stop'})
POSITION_END = -1

STOP_KEYWORDS = frozenset({'stop', 'halt', 'freeze', 'pause', 'wait'})
KEYWORD_MAX_WORDS = 3
REPLY_MAX_WORDS = 2


@dataclass
class Command:
    intent: str
    stops: List[Stop] = field(default_factory=list)
    position: int = POSITION_END
    source: str = ''
    parse_time_s: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {'intent': self.intent,
                'stops': [{'color': s.color, 'number': s.number} for s in self.stops],
                'position': self.position}


# ---- step 1 and 2 -----------------------------------------------------------------

def keyword_command(text: str) -> Optional[Command]:
    tokens = tokenize(text)
    if 0 < len(tokens) <= KEYWORD_MAX_WORDS and STOP_KEYWORDS & set(tokens):
        return Command('stop', source='keyword')
    return None


def rules_command(text: str, colors: Sequence[str], max_stops: int) -> Optional[Command]:
    tokens = tokenize(text)
    # Only bare replies ("yes", "no", "confirm"); "cancel the whole order" is not a "no".
    if len(tokens) <= REPLY_MAX_WORDS:
        reply = classify_command(text)
        if reply is not None:
            return Command('confirm' if reply == 'confirm' else 'deny', source='rules')
    # Only take a color list when every word is a color, digit or harmless filler;
    # "also green" or "skip blue" must go to the LLM.
    # (parse_order rejects any word that is not one of those.)
    result = parse_order(text, colors, max_stops=max_stops)
    if result.ok:
        return Command('new_order', result.stops, source='rules')
    return None


# ---- step 3 -----------------------------------------------------------------------

def command_schema(colors: Sequence[str], max_stops: int) -> dict:
    return {
        'type': 'object',
        'properties': {
            'intent': {'type': 'string', 'enum': list(INTENTS)},
            'stops': {
                'type': 'array', 'maxItems': max_stops,
                'items': {
                    'type': 'object',
                    'properties': {
                        'color': {'type': 'string', 'enum': list(colors)},
                        # optional: small models copy a -1 placeholder or an example's
                        # number into houses that had none, so "no number" = left out
                        'number': {'type': 'integer', 'minimum': 0, 'maximum': 9},
                    },
                    'required': ['color'],
                },
            },
            'position': {'type': 'integer', 'minimum': -1, 'maximum': max_stops},
        },
        'required': ['intent', 'stops', 'position'],
    }


SYSTEM_PROMPT = """You turn speech heard by a delivery robot into one JSON command.
The robot delivers to colored houses. House colors: {colors}.
A house may have a number 0-9. Give "number" only when the speaker says a number for that house; otherwise leave it out.
The speech may be noisy, have filler words, or correct itself: keep only the corrected version.
A house color that is not in the list means the command is not for this robot: intent none.
Intents:
- new_order: a list of houses to visit, in order. Replaces any current order.
- add_stops: add houses to the current order. position = index to insert at (0 = next), -1 = at the end.
- remove_stop: remove the houses named in stops.
- cancel_order: drop the whole order.
- stop: halt now. resume: continue after a stop.
- return_home: go back to the start.
- confirm / deny: yes or no to the robot's question.
- status: asks where the robot is or what is left.
- none: not a command for the robot (talking to someone else, noise, unrelated).
Use only the listed colors. stops is [] unless the intent needs houses. position is -1 unless add_stops says where.
{context}"""

EXAMPLES = [
    ('um okay so first go to the red house and then uh the yellow one',
     {'intent': 'new_order', 'stops': [{'color': 'red'}, {'color': 'yellow'}], 'position': -1}),
    ('actually also stop at green before you go to blue',
     {'intent': 'add_stops', 'stops': [{'color': 'green'}], 'position': 0}),
    ('forget about the yellow house',
     {'intent': 'remove_stop', 'stops': [{'color': 'yellow'}], 'position': -1}),
    ('take this to purple, oh sorry, I mean orange',
     {'intent': 'new_order', 'stops': [{'color': 'orange'}], 'position': -1}),
    ('drop one at purple house eight and then red',
     {'intent': 'new_order', 'stops': [{'color': 'purple', 'number': 8}, {'color': 'red'}],
      'position': -1}),
    ('yep, perfect',
     {'intent': 'confirm', 'stops': [], 'position': -1}),
    ('bring it to the silver house',
     {'intent': 'none', 'stops': [], 'position': -1}),
    ('did you see the game last night',
     {'intent': 'none', 'stops': [], 'position': -1}),
    ('come on back the customer cancelled everything',
     {'intent': 'cancel_order', 'stops': [], 'position': -1}),
]


class LlmClient:
    """Minimal client for an OpenAI-style chat endpoint with JSON-schema output."""

    def __init__(self, base_url: str = 'http://localhost:8080', model: str = 'local',
                 timeout_s: float = 10.0, api_key: str = ''):
        self.url = base_url.rstrip('/') + '/v1/chat/completions'
        self.model = model
        self.timeout_s = timeout_s
        self.api_key = api_key

    def complete_json(self, messages: List[dict], schema: dict) -> dict:
        body = {
            'model': self.model,
            'messages': messages,
            'temperature': 0,
            'max_tokens': 200,
            'response_format': {'type': 'json_schema',
                                'json_schema': {'name': 'command', 'schema': schema}},
        }
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = 'Bearer ' + self.api_key
        req = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            reply = json.loads(resp.read())
        return json.loads(reply['choices'][0]['message']['content'])


def llm_messages(text: str, colors: Sequence[str], context: str) -> List[dict]:
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT.format(
        colors=', '.join(colors), context=context or 'There is no current order.')}]
    for example_text, example_command in EXAMPLES:
        messages.append({'role': 'user', 'content': example_text})
        messages.append({'role': 'assistant', 'content': json.dumps(example_command)})
    messages.append({'role': 'user', 'content': text})
    return messages


# ---- validation -------------------------------------------------------------------

def validate(raw: dict, colors: Sequence[str], max_stops: int, source: str) -> Command:
    """Check an LLM reply. Returns a Command; `error` is set when it is not usable."""
    intent = raw.get('intent')
    if intent not in INTENTS:
        return Command('none', source=source, error=f'unknown intent {intent!r}')
    stops = []
    for item in raw.get('stops') or []:
        color = str(item.get('color', '')).lower()
        number = item.get('number', NUMBER_ANY)
        if color not in colors:
            return Command('none', source=source, error=f'unknown color {color!r}')
        if not isinstance(number, int) or not -1 <= number <= 9:
            return Command('none', source=source, error=f'bad house number {number!r}')
        stops.append(Stop(color, number))
    position = raw.get('position', POSITION_END)
    if not isinstance(position, int) or position < POSITION_END:
        position = POSITION_END

    if intent in NEEDS_STOPS:
        if not stops:
            return Command('none', source=source, error=f'{intent} without houses')
        if len(stops) > max_stops:
            return Command('none', source=source, error='too many houses')
        if intent == 'new_order' and len(set(stops)) != len(stops):
            return Command('none', source=source, error='house repeated in order')
    else:
        stops, position = [], POSITION_END
    if intent != 'add_stops':
        position = POSITION_END
    return Command(intent, stops, position, source=source)


# ---- all steps --------------------------------------------------------------------

class CommandParser:

    def __init__(self, colors: Sequence[str] = DEFAULT_COLORS, llm: Optional[LlmClient] = None,
                 max_stops: int = 6, use_rules: bool = True):
        self.colors = [c.lower() for c in colors]
        self.llm = llm
        self.max_stops = max_stops
        self.use_rules = use_rules
        self.schema = command_schema(self.colors, max_stops)

    def parse(self, text: str, context: str = '') -> Command:
        """`context` describes the current mission, e.g. "Current order: red, blue 3."."""
        started = time.monotonic()
        command = self._parse(text.strip(), context)
        command.parse_time_s = time.monotonic() - started
        return command

    def _parse(self, text: str, context: str) -> Command:
        if not text:
            return Command('none', source='rules')
        command = keyword_command(text)
        if command is None and self.use_rules:
            command = rules_command(text, self.colors, self.max_stops)
        if command is not None:
            return command
        if self.llm is None:
            return Command('none', source='rules', error='no LLM configured')
        try:
            raw = self.llm.complete_json(llm_messages(text, self.colors, context), self.schema)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError) as e:
            return Command('none', source='llm', error=f'LLM request failed: {e}')
        return validate(raw, self.colors, self.max_stops, source='llm')
