"""mission_node's logic without ROS, so it can be tested with FakeDriver.

The node feeds ROS messages in (on_*), calls tick() at 10 Hz and status() at 2 Hz.
emit(kind, *args) publishes: ('done', stop), ('failed', stop, reason), ('state', text).
log(level, text) with level info | warn | error.

The map counts as ready when the houses list has arrived AND either the driver's explore
ended 'arrived' (arena_nav: map frozen) or /slam/frozen is true (e.g. mapped by hand).
After a map reset /slam/frozen must read false once before a true counts again (the
latched true from the old map can arrive late).
"""
from delivery_nav.mission_core import MAPPING


class Runner:
    def __init__(self, driver, houses, mission, emit, log):
        self.driver, self.houses, self.mission = driver, houses, mission
        self.emit, self.log = emit, log
        self.frozen = self.need_false = False
        self.last_state = None

    def start(self):
        self.run(self.mission.start())

    # ---- inputs ----

    def on_explore(self):
        m = self.mission
        if m.mapped:
            self.log('warn', 'start ignored: the map is ready (%s); press N to map again' % m.state)
            return
        self.log('info', 'explore requested')
        self.run(m.on_explore_request())

    def on_order(self, stops):
        if not self.mission.mapped and stops:
            self.log('warn', 'order ignored: still mapping')
        self.run(self.mission.on_order(list(stops)))

    def on_control(self, word):
        self.log('info', 'control: %s' % word)
        self.run(self.mission.on_control(word))

    def on_reset(self):
        self.log('info', 'map reset: waiting for Start')
        self.houses.reset()
        self.frozen, self.need_false = False, True
        self.run(self.mission.on_map_reset())

    def on_houses(self, text):
        try:
            self.houses.update(text)
        except (ValueError, KeyError, TypeError) as e:
            self.log('error', 'bad /semantic_map/houses: %r' % e)

    def on_frozen(self, v):
        if not v:
            self.need_false = False
        self.frozen = bool(v) and not self.need_false

    # ---- periodic ----

    def tick(self):
        result, m = self.driver.poll(), self.mission
        if result == 'interrupted':
            self.run(m.on_interrupted())
        elif m.phase == MAPPING:
            if (result == 'arrived' or self.frozen) and self.houses.ready:
                self.run(m.on_map_ready())
            elif result == 'failed' and m.exploring and not m.stopped:
                why = getattr(self.driver, 'why', '') or 'failed'
                self.log('warn', 'exploration failed: %s; press Start to retry' % why)
                self.run(m.on_explore_failed(why))
        elif result == 'arrived':
            self.run(m.on_arrived())
        elif result == 'failed':
            self.run(m.on_drive_failed())
        self.run(m.tick())

    def status(self, enabled):
        """/arena/status: explore_node's fields (enabled, poll, why, mode, view) + mission."""
        d, m = self.driver, self.mission
        try:
            view = d.view_status()
        except Exception:
            view = None
        return dict(enabled=enabled, poll=d.poll(), why=getattr(d, 'why', ''),
                    mode=getattr(d, 'mode', None), view=view, mission=m.state,
                    explore=m.explore_state, explore_error=m.explore_error,
                    order=[s.color for s in m.order])

    def run(self, actions):
        for act in actions:
            kind = act[0]
            if kind == 'cancel':
                self.driver.cancel()
            elif kind == 'explore':
                self.driver.explore()
            elif kind == 'home':
                self.driver.go_home()
            elif kind == 'drive':
                house = self.houses.find(act[1].color)
                if house is None:           # the house left the semantic map
                    self.run(self.mission.on_drive_failed())
                else:
                    self.driver.go_to_house(house)
            elif kind == 'done':
                self.log('info', 'done: %s' % act[1].color)
                self.emit('done', act[1])
            elif kind == 'failed':
                self.log('warn', 'failed: %s (%s)' % (act[1].color, act[2]))
                self.emit('failed', act[1], act[2])
        if self.mission.state != self.last_state:
            self.last_state = self.mission.state
            self.log('info', 'state: %s' % self.last_state)
            self.emit('state', self.last_state)
