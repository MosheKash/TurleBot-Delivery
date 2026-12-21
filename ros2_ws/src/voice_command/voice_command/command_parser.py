"""Turn a free-form transcript into one validated robot command.

Pure Python (no ROS, standard library only) so it can be tested anywhere.

Steps, cheapest first:
  1. keyword  - a short "stop" / "halt" acts at once, without waiting for the LLM
  2. rules    - plain color lists and yes/no replies (order_parser), no LLM needed
  3. llm      - everything else goes to an LLM through an OpenAI-style
                chat/completions endpoint, with the output forced to JSON. Since
                2026-11-17 a free cloud API (Groq first, Gemini if Groq fails; see
                `cloud_chain`); a local llama.cpp server still works (`LlmClient`).
Every result is checked by `validate` before it is returned.
"""

from dataclasses import dataclass, field
import json
import os
import re
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence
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
    llm: str = ''                 # which LLM answered (provider:model), when source is llm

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
    # Examples use only the arena colors (red, green, blue, purple): a color here that is
    # not in the configured list would contradict the schema's color enum.
    ('um okay so first go to the red house and then uh the purple one',
     {'intent': 'new_order', 'stops': [{'color': 'red'}, {'color': 'purple'}], 'position': -1}),
    ('actually also stop at green before you go to blue',
     {'intent': 'add_stops', 'stops': [{'color': 'green'}], 'position': 0}),
    ('forget about the blue house',
     {'intent': 'remove_stop', 'stops': [{'color': 'blue'}], 'position': -1}),
    ('take this to purple, oh sorry, I mean green',
     {'intent': 'new_order', 'stops': [{'color': 'green'}], 'position': -1}),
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


CHAT_URLS = {
    'groq': 'https://api.groq.com/openai/v1/chat/completions',
    'gemini': 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions',
    'local': 'http://127.0.0.1:8080/v1/chat/completions',
}
KEY_NAMES = {'groq': 'GROQ_API_KEY', 'gemini': 'GEMINI_API_KEY'}

# Extra request fields per model: these models can "think" before answering, which costs
# time and tokens and can cut the JSON off. A field the server rejects is dropped
# automatically (see LlmClient.adjustments).
MODEL_OPTIONS: Dict[str, dict] = {
    'openai/gpt-oss-120b': {'reasoning_effort': 'low'},
    'openai/gpt-oss-20b': {'reasoning_effort': 'low'},
    'qwen/qwen3.8-27b': {'reasoning_effort': 'none'},
    'gemini-3.5-flash-lite': {},   # rejects reasoning_effort (HTTP 400, checked 2026-11-17)
}
# Gemini first: fewest mistakes in the 2026-11-18 overnight test (75/75 in 2.5 h, median 1.4 s);
# Groq gpt-oss is faster (0.9 s) but missed "go for it" / "what are you doing?", so it is the backup.
DEFAULT_CHAIN = 'gemini:gemini-3.5-flash-lite,groq:openai/gpt-oss-120b'
DEFAULT_KEYS_FILE = '~/.config/enee408i/llm_keys.env'
RESPONSE_MODES = ('json_schema', 'json_object', 'none')


class LlmError(Exception):
    """An LLM request failed. `status` is the HTTP code (0 = network), `retry_after` in s."""

    def __init__(self, message: str, status: int = 0, retry_after: float = 0.0):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


def call_with_deadline(fn: Callable[[], dict], timeout_s: float, name: str = 'request'):
    """Run fn() but give up after timeout_s, whatever it is stuck on.

    urlopen's own timeout covers connect and each socket read, but not the DNS lookup
    (getaddrinfo), which took 25-40 s when the lab hotspot lost internet (2026-11-19).
    fn runs on a daemon thread; after the deadline it is abandoned (it ends by itself later).
    """
    result: dict = {}

    def run():
        try:
            result['value'] = fn()
        except BaseException as e:  # handed to the caller
            result['error'] = e

    worker = threading.Thread(target=run, daemon=True, name=f'llm-{name}')
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        raise LlmError(f'{name} timed out after {timeout_s:.1f} s (no answer, DNS or network)', 0)
    if 'error' in result:
        raise result['error']
    return result['value']


def extract_json(content: str) -> dict:
    """The JSON object in a reply; tolerates <think> blocks and ``` fences."""
    text = re.sub(r'<think>.*?</think>', '', content or '', flags=re.S).strip()
    start, end = text.find('{'), text.rfind('}')
    if start < 0 or end < start:
        raise ValueError(f'no JSON object in reply {text[:80]!r}')
    value = json.loads(text[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError('reply is not a JSON object')
    return value


class LlmClient:
    """Client for one OpenAI-style chat endpoint (llama.cpp, Groq, Gemini, ...).

    url: full chat/completions URL. For backward compatibility a base URL without a path
        ("http://127.0.0.1:8080") gets "/v1/chat/completions" added.
    response_mode: json_schema (forced schema) | json_object (any JSON) | none. When the
        server rejects a mode or an extra field with HTTP 400, the client steps down once
        and remembers it (`adjustments` lists what changed).
    """

    def __init__(self, base_url: str = 'http://localhost:8080', model: str = 'local',
                 timeout_s: float = 10.0, api_key: str = '', extra: Optional[dict] = None,
                 response_mode: str = 'json_schema', max_tokens: int = 200, name: str = ''):
        url = base_url.rstrip('/')
        self.url = url if url.endswith('/chat/completions') else url + '/v1/chat/completions'
        self.model = model
        self.timeout_s = timeout_s
        self.api_key = api_key
        self.extra = dict(MODEL_OPTIONS.get(model, {}) if extra is None else extra)
        if response_mode not in RESPONSE_MODES:
            raise ValueError(f'response_mode must be one of {RESPONSE_MODES}')
        self.response_mode = response_mode
        self.max_tokens = max_tokens
        self.name = name or model
        self.adjustments: List[str] = []
        self.last_usage: dict = {}

    def _body(self, messages: List[dict], schema: dict) -> dict:
        body = {'model': self.model, 'messages': messages, 'temperature': 0,
                'max_tokens': self.max_tokens}
        if self.response_mode == 'json_schema':
            body['response_format'] = {'type': 'json_schema', 'json_schema': {
                'name': 'command', 'schema': schema}}
        elif self.response_mode == 'json_object':
            body['response_format'] = {'type': 'json_object'}
        body.update(self.extra)
        return body

    def _post(self, body: dict) -> dict:
        # Hard deadline: a little over timeout_s so urlopen's own timeout usually fires first
        return call_with_deadline(lambda: self._post_once(body), self.timeout_s + 0.5, self.name)

    def _post_once(self, body: dict) -> dict:
        headers ={'Content-Type': 'application/json', 'User-Agent': 'enee408i-robot/1.0'}
        if self.api_key:
            headers['Authorization'] = 'Bearer ' + self.api_key
        req = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode(errors='replace')[:300]
            except OSError:
                detail = ''
            try:
                retry = float(e.headers.get('retry-after') or 0)
            except (TypeError, ValueError):
                retry = 0.0
            raise LlmError(f'HTTP {e.code} from {self.name}: {detail}', e.code, retry) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise LlmError(f'{self.name} unreachable: {e}', 0) from None

    def _step_down(self, err: LlmError) -> bool:
        """After an HTTP 400, drop what the server complained about. False = nothing left."""
        text = str(err).lower()
        for key in list(self.extra):
            if key.lower() in text:
                del self.extra[key]
                self.adjustments.append(f'dropped {key}')
                return True
        named = any(w in text for w in ('response_format', 'json_schema', 'schema', 'json mode',
                                        'structured'))
        if not named and self.extra:
            # A 400 that names nothing (Gemini: "invalid argument"): extras go first
            self.adjustments.append('dropped ' + ','.join(self.extra))
            self.extra = {}
            return True
        if self.response_mode != 'none':
            self.response_mode = RESPONSE_MODES[RESPONSE_MODES.index(self.response_mode) + 1]
            self.adjustments.append(f'response_mode {self.response_mode}')
            return True
        return False

    def complete_json(self, messages: List[dict], schema: dict) -> dict:
        for _ in range(4):
            try:
                reply = self._post(self._body(messages, schema))
                break
            except LlmError as e:
                if e.status != 400 or not self._step_down(e):
                    raise
        else:
            raise LlmError(f'{self.name}: request rejected after adjustments', 400)
        self.last_usage = reply.get('usage') or {}
        choice = reply['choices'][0]
        if choice.get('finish_reason') == 'length':
            raise ValueError(f'{self.name}: reply cut off at max_tokens {self.max_tokens}')
        return extract_json(choice['message'].get('content') or '')


class FallbackLlm:
    """Try several LLM clients in order (e.g. Groq, then Gemini) until one answers.

    A client is skipped on any failure: network error, timeout, HTTP error (429 rate
    limit, 5xx), or a reply that is not JSON. `last_name` is the one that answered,
    `last_errors` what went wrong before it.

    Offline cooldown: when every client fails with a network error (no internet), the
    chain answers "offline" at once for `cooldown_s` instead of waiting on each request
    again, so one outage does not delay every sentence heard during it.
    """

    def __init__(self, clients: Sequence[LlmClient], cooldown_s: float = 0.0,
                 clock: Callable[[], float] = time.monotonic):
        if not clients:
            raise ValueError('need at least one LLM client')
        self.clients = list(clients)
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.offline_until = 0.0
        self.last_name = ''
        self.last_errors: List[str] = []

    @property
    def name(self) -> str:
        return ' -> '.join(c.name for c in self.clients)

    def complete_json(self, messages: List[dict], schema: dict) -> dict:
        self.last_errors = []
        self.last_name = ''
        now = self.clock()
        if now < self.offline_until:
            raise LlmError(f'offline: all LLMs unreachable, next try in '
                           f'{self.offline_until - now:.0f} s')
        network_only = True
        for client in self.clients:
            try:
                raw = client.complete_json(messages, schema)
                if not isinstance(raw, dict):
                    raise ValueError('reply is not a JSON object')
                self.last_name = client.name
                self.offline_until = 0.0
                return raw
            except (LlmError, OSError, ValueError, KeyError, IndexError, TypeError) as e:
                self.last_errors.append(f'{client.name}: {e}'[:200])
                if not ((isinstance(e, LlmError) and e.status == 0) or isinstance(e, OSError)):
                    network_only = False
        if network_only and self.cooldown_s > 0:
            self.offline_until = self.clock() + self.cooldown_s
        raise LlmError('all LLMs failed: ' + ' | '.join(self.last_errors))


def load_env_file(path: str = DEFAULT_KEYS_FILE) -> Dict[str, str]:
    """KEY=VALUE lines (comments, quotes, CR line ends allowed). Missing file -> {}."""
    out: Dict[str, str] = {}
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        return out
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def cloud_client(provider: str, model: str, keys: Dict[str, str],
                 timeout_s: float = 3.0, **kw) -> LlmClient:
    """One client for 'groq', 'gemini' or 'local' (llama.cpp on 127.0.0.1:8080)."""
    if provider not in CHAT_URLS:
        raise ValueError(f'unknown LLM provider {provider!r}; known: {sorted(CHAT_URLS)}')
    key = keys.get(KEY_NAMES.get(provider, ''), '') or os.environ.get(KEY_NAMES.get(provider, ''), '')
    if provider in KEY_NAMES and not key:
        raise ValueError(f'no {KEY_NAMES[provider]} in the keys file or environment')
    return LlmClient(CHAT_URLS[provider], model, timeout_s, key,
                     name=f'{provider}:{model}', **kw)


def cloud_chain(chain: str = DEFAULT_CHAIN, keys_file: str = DEFAULT_KEYS_FILE,
                timeout_s: float = 3.0, keys: Optional[Dict[str, str]] = None,
                cooldown_s: float = 0.0) -> FallbackLlm:
    """FallbackLlm from "provider:model,provider:model" (first = preferred).

    Providers without a key are left out; ValueError when none is left.
    """
    keys = load_env_file(keys_file) if keys is None else keys
    clients, problems = [], []
    for item in chain.split(','):
        item = item.strip()
        if not item:
            continue
        provider, _, model = item.partition(':')
        try:
            clients.append(cloud_client(provider.strip(), model.strip(), keys, timeout_s))
        except ValueError as e:
            problems.append(str(e))
    if not clients:
        raise ValueError('no usable LLM in chain: ' + '; '.join(problems))
    return FallbackLlm(clients, cooldown_s=cooldown_s)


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
            dup = next(s for s in stops if stops.count(s) > 1)
            return Command('none', source=source, error=f'house repeated in order: {dup.spoken()}')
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
        command = self._parse(split_color_words(text.strip(), self.colors), context)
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
        except (LlmError, urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError,
                IndexError, TypeError) as e:
            return Command('none', source='llm', error=f'LLM request failed: {e}')
        command = validate(raw, self.colors, self.max_stops, source='llm')
        command.llm = getattr(self.llm, 'last_name', '') or getattr(self.llm, 'name', '')
        return command


# Colors people may name that are not houses in the arena (for a spoken "there is no
# yellow house" instead of silence).
OTHER_COLORS = ('yellow', 'orange', 'pink', 'white', 'black', 'brown', 'gray', 'grey',
                'silver', 'gold', 'cyan', 'teal', 'maroon', 'magenta', 'turquoise')


def unknown_house_color(text: str, colors: Sequence[str]) -> Optional[str]:
    """A non-arena color the speaker seems to send the robot to, else None.

    Matches "<color> house/one", "to/at/for/by [the] <color>", or a plain color list
    ("orange and red"); a passing "the white board" does not count.
    """
    others = [c for c in OTHER_COLORS if c not in colors]
    if not others:
        return None
    text = split_color_words(text, list(colors) + others)
    alt = '|'.join(others)
    m = (re.search(rf'\b({alt})\s+(?:house|houses|one)\b', text, re.I)
         or re.search(rf'\b(?:to|at|for|by)\s+(?:the\s+)?({alt})\b', text, re.I))
    if m:
        return m.group(1).lower()
    result = parse_order(text, list(colors) + others, max_stops=99)
    if result.ok:
        for s in result.stops:
            if s.color in others:
                return s.color
    return None


def rejection_reason(cmd: Command, text: str, colors: Sequence[str],
                     max_stops: int) -> Optional[str]:
    """What the robot should say when an order-like sentence is dropped, else None.
    (LLM outages have their own message, so they give None here.)"""
    if cmd.intent != 'none':
        return None
    error = cmd.error or ''
    if error.startswith('house repeated in order'):
        house = error.split(':', 1)[1].strip() if ':' in error else 'a house'
        return f'I cannot visit {house} twice. Please say the order again.'
    if error == 'too many houses':
        return f'That is too many houses. The limit is {max_stops}.'
    if error.startswith('unknown color'):
        color = error.split(None, 2)[-1].strip("'\" ")
        return f'There is no {color} house.'
    if error:
        return None
    color = unknown_house_color(text, colors)
    if color:
        return f'There is no {color} house.'
    return None


def split_color_words(text: str, colors: Sequence[str]) -> str:
    """"greenhouse" -> "green house" (Whisper writes "green house" as one word)."""
    if not colors:
        return text
    pattern = r'\b(' + '|'.join(re.escape(c) for c in colors) + r')(house|houses)\b'
    return re.sub(pattern, r'\1 \2', text, flags=re.I)
