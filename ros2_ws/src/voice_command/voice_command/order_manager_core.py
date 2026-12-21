"""Mission-side handling of voice commands: keeps the order, asks for confirmation.

Pure Python (no ROS) so it can be unit tested anywhere. `handle` returns a list of
actions for the ROS wrapper to carry out:
  ('say', sentence)         speak to the user
  ('order', [Stop, ...])    publish the new confirmed order (empty list = no order)
  ('control', word)         tell navigation: stop | resume | return_home

Rules (since 2026-11-05): changes to the mission are read back and need
"confirm"; "stop" and "resume" act at once; "status" just answers.

Navigation (delivery_nav, 2026-12-03) reports back:
  /mission/state        mapping | idle | driving | delivering | going_home | stopped
                        -> `nav_state`. While the arena is unmapped, nav ignores orders and
                        return_home, so they are refused here too. Before any state arrives
                        (nav not running) everything is accepted, as in voice-only tests.
  /mission/house_done   -> `house_done`;  /mission/house_failed -> `house_failed`
  /slam/map_reset       -> `map_reset` (a reset while stopped never shows "mapping")
After each house report the remaining order is published again, so the latched
/delivery_order never lists finished houses.
"""

from dataclasses import dataclass
import time
from typing import List, Optional, Sequence, Tuple

from voice_command.command_parser import POSITION_END, Command
from voice_command.order_parser import Stop

NEEDS_CONFIRM = frozenset({'new_order', 'add_stops', 'remove_stop', 'cancel_order',
                           'return_home'})
NEEDS_MAP = frozenset({'new_order', 'add_stops', 'return_home'})
MAPPED_STATES = frozenset({'idle', 'driving', 'delivering', 'going_home'})
STILL_MAPPING = 'I am still mapping the arena. Please wait.'


def spoken_list(stops: Sequence[Stop]) -> str:
    if not stops:
        return 'nothing'
    if len(stops) == 1:
        return stops[0].spoken()
    return ', '.join(s.spoken() for s in stops[:-1]) + f', then {stops[-1].spoken()}'


@dataclass
class Pending:
    command: Command
    result: Optional[List[Stop]]   # the order after the change (None for return_home)
    since: float


class OrderManager:

    def __init__(self, confirm_timeout_s: float = 20.0, max_stops: int = 6,
                 clock=time.monotonic):
        self.order: List[Stop] = []     # houses still to visit, in order
        self.pending: Optional[Pending] = None
        self.stopped = False            # after "stop", until resume / return home
        self.nav_state: Optional[str] = None   # last /mission/state; None = nav not heard
        self.mapped = True              # False from "mapping" until a mapped state
        self.confirm_timeout_s = confirm_timeout_s
        self.max_stops = max_stops
        self.clock = clock

    # ---- what the parser should know -------------------------------------------------

    def context(self) -> str:
        if self.pending is not None:
            return f'You asked the user to confirm: {self._describe(self.pending)}'
        if not self.order:
            text = 'There is no current order.'
        else:
            text = (f'Current order: {spoken_list(self.order)}. '
                    f'Next house: {self.order[0].spoken()}.')
        if self.stopped:
            # so "sounds good, go for it" is read as resume, not confirm
            text += ' The robot is stopped, waiting to be told to continue.'
        return text

    # ---- inputs ----------------------------------------------------------------------

    def handle(self, cmd: Command) -> List[Tuple[str, object]]:
        intent = cmd.intent
        if intent == 'none':
            return []
        if intent == 'stop':
            self.stopped = True
            return [('control', 'stop'), ('say', 'Stopping.')]
        if intent == 'resume':
            return self._resume()
        if intent == 'status':
            return [('say', STILL_MAPPING if not self.mapped else self._status())]
        if intent in ('confirm', 'deny'):
            return self._answer(intent == 'confirm')
        if intent in NEEDS_MAP and not self.mapped:
            return [('say', STILL_MAPPING)]
        if intent in NEEDS_CONFIRM:
            return self._propose(cmd)
        return []

    # ---- navigation reports ------------------------------------------------------------

    def house_done(self, stop: Stop) -> List[Tuple[str, object]]:
        """Navigation delivered a house: drop it from the order and republish the rest."""
        return self._drop(stop) + [('say', f'Delivered to {stop.spoken()}.')]

    def house_failed(self, stop: Stop, reason: str) -> List[Tuple[str, object]]:
        """Navigation gave up on a house (it has already dropped it from its own order)."""
        known = self._find(self.order, stop) is not None
        if reason == 'time_limit':
            # nav reports every remaining house at once and is already going home. Republish
            # and speak only when the last one goes: a partial order in between would look
            # like a new order and send nav back out.
            acts = self._drop(stop)
            if self.order:
                return [a for a in acts if a[0] != 'order']
            return acts + ([('say', 'Time is up. Going home.')] if acts else [])
        if reason == 'unreachable':
            sentence = f'I cannot reach the {stop.color} house.'
        elif reason == 'no_such_house' and known:
            # a color the parser accepted, but nav has no such house on its map
            sentence = f'I could not find the {stop.color} house.'
        elif reason == 'no_such_house':
            sentence = f'There is no {stop.color} house.'
        else:
            sentence = f'I could not deliver to {stop.spoken()}.'
        return self._drop(stop) + [('say', sentence)]

    def nav_state_changed(self, state: str) -> List[Tuple[str, object]]:
        """A new /mission/state. "stopped" can hide "mapping", so it changes nothing here."""
        previous, self.nav_state = self.nav_state, state
        if state == 'mapping':
            return self._unmapped()
        acts: List[Tuple[str, object]] = []
        if state in MAPPED_STATES and not self.mapped:
            self.mapped = True
            acts.append(('say', 'The map is done. I am ready for orders.'))
        if previous == 'going_home' and state == 'idle':
            acts.append(('say', 'I am home.'))
        return acts

    def map_reset(self) -> List[Tuple[str, object]]:
        """SLAM cleared the map: nav explores again and has dropped its order."""
        return self._unmapped()

    def tick(self) -> List[Tuple[str, object]]:
        """Call regularly; drops an unanswered confirmation."""
        if self.pending and self.clock() - self.pending.since > self.confirm_timeout_s:
            self.pending = None
            return [('say', 'No answer, so I kept the order as it was.')]
        return []

    # ---- internals -------------------------------------------------------------------

    def _drop(self, stop: Stop) -> List[Tuple[str, object]]:
        """Remove a house nav is finished with; republish the remaining order."""
        if self.pending is not None and self.pending.result:
            # a change read back before this report must not bring the house back
            done = self._find(self.pending.result, stop)
            if done is not None:
                self.pending.result.remove(done)
        match = self._find(self.order, stop)
        if match is None:
            return []
        self.order.remove(match)
        return [('order', list(self.order))]

    def _unmapped(self) -> List[Tuple[str, object]]:
        """The arena is (again) unmapped: nav dropped its order, so drop ours too."""
        self.mapped = False
        had_something = bool(self.order) or self.pending is not None
        had_order = bool(self.order)
        self.order, self.pending = [], None
        acts: List[Tuple[str, object]] = []
        if had_order:
            acts.append(('order', []))      # clear the latched /delivery_order
        if had_something:
            acts.append(('say', 'I have to map the arena again, so I dropped the order.'))
        return acts

    def _propose(self, cmd: Command) -> List[Tuple[str, object]]:
        result, problem = self._apply(cmd)
        if problem:
            return [('say', problem)]
        self.pending = Pending(cmd, result, self.clock())
        return [('say', f'{self._describe(self.pending)}. Say confirm or cancel.')]

    def _resume(self) -> List[Tuple[str, object]]:
        self.stopped = False
        return [('control', 'resume'), ('say', 'Continuing.')]

    def _answer(self, yes: bool) -> List[Tuple[str, object]]:
        if self.pending is None:
            if yes and self.stopped:
                # Nothing to confirm while stopped: "yes" / "go for it" means carry on
                return self._resume()
            return [('say', 'There is nothing to confirm.')] if yes else []
        pending, self.pending = self.pending, None
        if not yes:
            return [('say', 'Okay, no change.')]
        if pending.command.intent == 'return_home':
            self.order = []
            self.stopped = False
            return [('order', []), ('control', 'return_home'), ('say', 'Going home.')]
        self.order = list(pending.result)
        if not self.order:
            # since 2026-12-08 a cancel stays put (no going home) and clears a stop
            self.stopped = False
            return [('order', []), ('say', 'Order cancelled. I am ready for more orders.')]
        sentence = f'Confirmed. Delivering to {spoken_list(self.order)}.'
        if self.stopped:
            sentence += ' Say resume to start.'   # nav stays stopped until resume
        return [('order', list(self.order)), ('say', sentence)]

    def _apply(self, cmd: Command) -> Tuple[Optional[List[Stop]], Optional[str]]:
        """The order after `cmd`, or a reason it cannot be done."""
        intent, order = cmd.intent, list(self.order)
        if intent == 'new_order':
            order = list(cmd.stops)
        elif intent == 'add_stops':
            new = [s for s in cmd.stops if s not in order]
            if not new:
                return None, f'{spoken_list(cmd.stops)} is already in the order.'
            at = len(order) if cmd.position == POSITION_END else min(cmd.position, len(order))
            order[at:at] = new
        elif intent == 'remove_stop':
            for s in cmd.stops:
                match = self._find(order, s)
                if match is None:
                    return None, f'{s.spoken()} is not in the order.'
                order.remove(match)
        elif intent == 'cancel_order':
            if not order:
                return None, 'There is no order to cancel.'
            order = []
        elif intent == 'return_home':
            return None, None
        if len(order) > self.max_stops:
            return None, f'That makes {len(order)} houses. The limit is {self.max_stops}.'
        return order, None

    @staticmethod
    def _find(order: List[Stop], stop: Stop) -> Optional[Stop]:
        # "skip blue" removes blue 3 when there is only one blue house in the order.
        if stop in order:
            return stop
        same_color = [s for s in order if s.color == stop.color]
        if stop.number == -1 and len(same_color) == 1:
            return same_color[0]
        return None

    def _describe(self, pending: Pending) -> str:
        intent = pending.command.intent
        if intent == 'return_home':
            return 'Return home and drop the order'
        if intent == 'cancel_order':
            return 'Cancel the whole order'
        return f'New route: {spoken_list(pending.result)}'

    def _status(self) -> str:
        if not self.order:
            return 'I have no deliveries.'
        n = len(self.order)
        return (f'{n} {"house" if n == 1 else "houses"} left: {spoken_list(self.order)}. '
                f'Next is {self.order[0].spoken()}.')
