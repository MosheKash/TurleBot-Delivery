"""Mission state machine. Pure Python (no ROS), so it can be tested anywhere.

Each input method returns actions for the node to carry out, in order:
  ('explore',)  ('drive', stop)  ('home',)  ('cancel',)     motion
  ('done', stop)  ('failed', stop, reason)                  reports

A stop is any comparable object with a `color`. It is reported back unchanged, because
order_manager matches it by equality.

Mapping needs a person's go: start() does nothing, and the robot explores only after
on_explore_request() (the drive window's "Start auto-mapping" button). A failed exploration
stays in MAPPING and waits for the next request; a map reset goes back to waiting.
`explore_state` says which: waiting | active | failed | done.

Going home (since 2026-12-08): home is where the robot was at Start (the driver keeps
it; a map reset N clears it, 2026-12-09, so the next Start sets it again). After the last house is done or failed the robot goes home by itself. An
order cancelled to empty by voice does NOT go home: the robot stops where it is (idle).
Time limit: a fallback. The clock starts when an order begins (empty -> non-empty), pauses
while stopped, and stops when the order empties. At `time_limit_s` every remaining house is
reported failed with reason 'time_limit' and the robot goes home.
"""

MAPPING, IDLE, DRIVING, DELIVERING, GOING_HOME, STOPPED = (
    'mapping', 'idle', 'driving', 'delivering', 'going_home', 'stopped')
STOPPED_MAPPING = 'stopped_mapping'     # stopped before the map is ready


class Mission:
    def __init__(self, house_exists, dwell_s, clock, time_limit_s=300.0):
        self.house_exists = house_exists    # color -> bool
        self.dwell_s = dwell_s
        self.clock = clock
        self.time_limit_s = time_limit_s    # None or <= 0: no limit
        self.order_s = None                 # running time of the current order; None = no clock
        self.t_last = None
        self.order = []
        self.mapped = False
        self.stopped = False
        self.homing = False
        self.phase = MAPPING                # what the robot is doing, ignoring `stopped`
        self.dwell_end = None
        self.exploring = False              # a person asked to explore this map
        self.explore_error = None           # why the last exploration failed

    @property
    def state(self):
        if self.stopped:
            return STOPPED if self.mapped else STOPPED_MAPPING
        return self.phase

    @property
    def explore_state(self):
        if self.mapped:
            return 'done'
        if self.explore_error:
            return 'failed'
        return 'active' if self.exploring else 'waiting'

    def start(self):
        """Nothing moves at launch: wait for on_explore_request()."""
        return []

    def on_explore_request(self):
        """Start (or restart) exploring. A person pressed it, so it also clears a stop.
        Ignored once the map is ready (the caller logs it); a map reset re-arms it."""
        if self.mapped:
            return []
        self.exploring, self.explore_error, self.stopped = True, None, False
        return self._go()

    def on_explore_failed(self, why):
        """The driver gave up. Stay in MAPPING, keep the driver's 'failed' visible (no cancel)
        and wait for the next on_explore_request()."""
        if self.mapped or self.stopped or not self.exploring:
            return []
        self.exploring, self.explore_error = False, why or 'failed'
        return []

    # ---- voice ----

    def on_order(self, stops):
        """`stops` is the full remaining order. Ignored (not queued) while mapping."""
        if not self.mapped:
            return []
        old = self.order[0] if self.order else None
        acts = []
        self.order = []
        for s in stops:
            if self.house_exists(s.color):
                self.order.append(s)
            else:
                acts.append(('failed', s, 'no_such_house'))
        if not stops and not self.homing:
            self.stopped = False            # a voice cancel: stay put, ready for orders
        if self.order:
            self.homing = False
            if old is None:                 # a new order begins: start its clock
                self.order_s, self.t_last = 0.0, self.clock()
        else:
            self.order_s = None
        # An empty order must not cancel return_home: the two arrive on separate topics,
        # in either order.
        if self.homing or self.stopped:
            return acts
        if self.order and self.order[0] == old and self.phase in (DRIVING, DELIVERING):
            return acts
        return acts + self._go()

    def on_control(self, word):
        if word == 'stop':
            self.stopped = True
            self.dwell_end = None
            return [('cancel',)]
        if word == 'resume':
            if not self.stopped:
                return []
            self.stopped = False
            return self._go()
        if word == 'return_home' and self.mapped:
            self.order, self.stopped, self.homing = [], False, True
            self.order_s = None
            return self._go()
        return []

    # ---- driver and map ----

    def on_map_ready(self):
        if self.mapped or self.stopped:
            return []
        self.mapped, self.exploring, self.explore_error = True, False, None
        return self._go()

    def on_map_reset(self):
        """Old poses mean nothing in the new map: drop the order and wait for a new
        on_explore_request() (no automatic exploring). A stop stays in force."""
        self.order, self.mapped, self.homing = [], False, False
        self.exploring, self.explore_error = False, None
        self.order_s = None
        return self._go()

    def on_arrived(self):
        if self.stopped:
            return []
        if self.phase == GOING_HOME:
            self.homing = False
            return self._go()
        if self.phase == DRIVING:
            self.phase = DELIVERING
            self.dwell_end = self.clock() + self.dwell_s
        return []

    def on_interrupted(self):
        """Manual driving took over: same as a spoken stop. Keeps the order, and waits for
        resume (which is interrupted again if manual driving is still on)."""
        return [] if self.stopped else self.on_control('stop')

    def on_drive_failed(self):
        if self.stopped:
            return []
        if self.phase == GOING_HOME:
            self.homing = False
            return self._go()
        if self.phase == DRIVING:
            return [('failed', self.order.pop(0), 'unreachable')] + self._finished() + self._go()
        return []

    def tick(self):
        now = self.clock()
        if self.order_s is not None:
            if not self.stopped:
                self.order_s += now - self.t_last
            self.t_last = now
            if (self.time_limit_s and self.time_limit_s > 0 and self.order
                    and self.order_s >= self.time_limit_s):
                acts = [('failed', s, 'time_limit') for s in self.order]
                self.order, self.stopped = [], False
                return acts + self._finished() + self._go()
        if self.phase == DELIVERING and not self.stopped and now >= self.dwell_end:
            return [('done', self.order.pop(0))] + self._finished() + self._go()
        return []

    def _finished(self):
        """After a house report: the last one ends the order, and the robot goes home."""
        if not self.order:
            self.homing, self.order_s = True, None
        return []

    def _go(self):
        """(Re)start whatever should be happening now."""
        self.dwell_end = None
        if not self.mapped:
            self.phase, act = MAPPING, ('explore',) if self.exploring else None
        elif self.homing:
            self.phase, act = GOING_HOME, ('home',)
        elif self.order:
            self.phase, act = DRIVING, ('drive', self.order[0])
        else:
            self.phase, act = IDLE, None
        if self.stopped or act is None:
            return [('cancel',)]
        return [('cancel',), act]
