"""Turn recognized speech into a delivery order or a confirm/cancel command.

Pure Python (no ROS) so it can be unit tested anywhere.

Accepted order phrasing: a sequence of `<color> [<number>]` items, with filler words
ignored, e.g. "red three then blue and green two". Anything else is rejected with a
reason that the robot can read back to the user.
"""

from dataclasses import dataclass, field
import re
from typing import List, Optional, Sequence

NUMBER_ANY = -1

DEFAULT_COLORS = ('red', 'green', 'blue', 'yellow', 'orange', 'purple')

DIGIT_WORDS = {
    'zero': 0, 'oh': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9,
}

# Words a recognizer often writes for a digit. Only used right after a color,
# where a digit is expected ("red to" -> red 2), never on their own.
DIGIT_HOMOPHONES = {'won': 1, 'to': 2, 'too': 2, 'for': 4, 'fore': 4, 'ate': 8}

FILLER_WORDS = frozenset({
    'the', 'a', 'an', 'and', 'then', 'next', 'after', 'that', 'go', 'to', 'house',
    'houses', 'number', 'please', 'deliver', 'visit', 'first', 'second', 'third',
    'last', 'finally', 'um', 'uh',
})

# Filler words that may sit between a color and its number.
NUMBER_LEAD_WORDS = frozenset({'house', 'number'})

CONFIRM_WORDS = frozenset({'confirm', 'confirmed', 'yes', 'correct'})
CANCEL_WORDS = frozenset({'cancel', 'no', 'stop', 'wrong'})

# Vosk marks out-of-grammar audio with this token.
UNKNOWN_TOKEN = '[unk]'


@dataclass(frozen=True)
class Stop:
    color: str
    number: int = NUMBER_ANY

    def spoken(self) -> str:
        return self.color if self.number == NUMBER_ANY else f'{self.color} {self.number}'


@dataclass
class ParseResult:
    stops: List[Stop] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


def tokenize(text: str) -> List[str]:
    text = text.lower().replace(UNKNOWN_TOKEN, ' unk_token ')
    tokens = re.findall(r"[a-z_]+|\d+", text)
    return [UNKNOWN_TOKEN if t == 'unk_token' else t for t in tokens]


def classify_command(text: str) -> Optional[str]:
    """Return 'confirm', 'cancel' or None. A reply must contain exactly one of the two kinds."""
    tokens = set(tokenize(text))
    has_confirm = bool(tokens & CONFIRM_WORDS)
    has_cancel = bool(tokens & CANCEL_WORDS)
    if has_confirm == has_cancel:
        return None
    return 'confirm' if has_confirm else 'cancel'


def parse_order(text: str,
                colors: Sequence[str] = DEFAULT_COLORS,
                require_numbers: bool = False,
                max_stops: int = 6) -> ParseResult:
    colors = tuple(c.lower() for c in colors)
    tokens = tokenize(text)
    stops: List[Stop] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in colors:
            # "red three", "red number three", "red house number three"
            j = i + 1
            while j < len(tokens) and tokens[j] in NUMBER_LEAD_WORDS:
                j += 1
            number = _digit(tokens[j], after_color=True) if j < len(tokens) else NUMBER_ANY
            if number != NUMBER_ANY:
                i = j
            stops.append(Stop(tok, number))
        elif tok == UNKNOWN_TOKEN:
            return ParseResult(error='I did not understand part of that.')
        elif _digit(tok, after_color=False) != NUMBER_ANY:
            return ParseResult(error=f'I heard the number {tok} without a color before it.')
        elif tok not in FILLER_WORDS:
            return ParseResult(error=f'{tok} is not a house color I know.')
        i += 1

    if not stops:
        return ParseResult(error='I did not hear any house colors.')
    if len(stops) > max_stops:
        return ParseResult(error=f'That is {len(stops)} houses. The limit is {max_stops}.')
    if require_numbers:
        missing = [s.color for s in stops if s.number == NUMBER_ANY]
        if missing:
            return ParseResult(error=f'Please give a house number for {missing[0]}.')
    if len(set(stops)) != len(stops):
        dup = next(s for s in stops if stops.count(s) > 1)
        return ParseResult(error=f'{dup.spoken()} is in the order twice.')
    return ParseResult(stops=stops)


def describe_order(stops: Sequence[Stop]) -> str:
    """Sentence the robot reads back before asking for confirmation."""
    if len(stops) == 1:
        listing = stops[0].spoken()
    else:
        listing = ', '.join(s.spoken() for s in stops[:-1]) + f', then {stops[-1].spoken()}'
    return f'I will deliver to {listing}. Say confirm or cancel.'


def grammar_words(colors: Sequence[str] = DEFAULT_COLORS) -> List[str]:
    """Vocabulary for a restricted-grammar recognizer such as Vosk."""
    words = set(c.lower() for c in colors) | set(DIGIT_WORDS) | FILLER_WORDS
    words |= CONFIRM_WORDS | CANCEL_WORDS
    # Leave out digit sound-alikes so the recognizer has to pick the digit itself.
    words -= set(DIGIT_HOMOPHONES)
    return sorted(words) + [UNKNOWN_TOKEN]


def _digit(token: str, after_color: bool) -> int:
    if token.isdigit() and len(token) == 1:
        return int(token)
    if token in DIGIT_WORDS:
        return DIGIT_WORDS[token]
    if after_color and token in DIGIT_HOMOPHONES:
        return DIGIT_HOMOPHONES[token]
    return NUMBER_ANY
