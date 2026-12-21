from collections import namedtuple
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from delivery_nav.driver import FakeDriver  # noqa: E402
from delivery_nav.houses import FakeHouses, SemanticHouses  # noqa: E402
from delivery_nav.mission_core import Mission  # noqa: E402
from delivery_nav.runner import Runner  # noqa: E402

Stop = namedtuple('Stop', 'color number', defaults=[-1])
R, G, B = Stop('red'), Stop('green'), Stop('blue')
RAINBOW = Stop('rainbow')


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def make(mapped=True):
    c = Clock()
    m = Mission(lambda color: color in ('red', 'green', 'blue'), 3.0, c)
    assert m.start() == [] and m.state == 'mapping' and m.explore_state == 'waiting'
    assert m.on_explore_request() == [('cancel',), ('explore',)]
    if mapped:
        m.on_map_ready()
    return m, c


def test_orders_ignored_while_mapping():
    m, _ = make(mapped=False)
    assert m.on_order([R]) == [] and m.on_control('return_home') == []
    m.on_map_ready()
    assert m.state == 'idle' and m.order == []


def test_stop_and_resume_while_mapping():
    m, _ = make(mapped=False)
    assert m.on_control('stop') == [('cancel',)] and m.state == 'stopped_mapping'
    assert m.on_map_ready() == [] and not m.mapped
    assert m.on_control('resume') == [('cancel',), ('explore',)] and m.state == 'mapping'


def test_full_delivery():
    m, c = make()
    assert m.on_order([R, G]) == [('cancel',), ('drive', R)]
    m.on_arrived()
    assert m.state == 'delivering' and m.tick() == []
    m.on_arrived()                      # poll keeps saying arrived: dwell is not extended
    c.t = 3.0
    assert m.tick() == [('done', R), ('cancel',), ('drive', G)]
    m.on_arrived()
    c.t = 6.0
    assert m.tick() == [('done', G), ('cancel',), ('home',)] and m.state == 'going_home'
    m.on_arrived()
    assert m.state == 'idle'


def test_last_house_failed_goes_home_too():
    m, c = make()
    m.on_order([R])
    assert m.on_drive_failed() == [('failed', R, 'unreachable'), ('cancel',), ('home',)]


def test_cancel_stays_put():
    m, c = make()
    m.on_order([R, G])
    assert m.on_order([]) == [('cancel',)] and m.state == 'idle' and not m.homing


def test_time_limit_pauses_while_stopped_then_goes_home():
    m, c = make()
    m.on_order([R, G])
    c.t = 100.0; m.tick()
    m.on_control('stop')
    c.t = 500.0; assert m.tick() == []          # stopped time does not count
    m.on_control('resume')
    c.t = 699.0; assert m.tick() == []
    m.on_order([R, G, B])                       # a change mid-run keeps the same clock
    c.t = 700.5
    assert m.tick() == [('failed', R, 'time_limit'), ('failed', G, 'time_limit'),
                        ('failed', B, 'time_limit'), ('cancel',), ('home',)]
    assert m.state == 'going_home' and m.order == []
    m.on_arrived()
    m.on_order([G])                             # a new order gets a fresh clock
    c.t = 900.0; assert m.tick() == []


def test_missing_house_reported_at_once_and_dropped():
    m, _ = make()
    assert m.on_order([RAINBOW, R]) == [('failed', RAINBOW, 'no_such_house'),
                                        ('cancel',), ('drive', R)]
    m, _ = make()
    assert m.on_order([RAINBOW])[0][0] == 'failed' and m.state == 'idle'


def test_order_change_retargets_only_if_first_stop_changed():
    m, _ = make()
    m.on_order([R])
    assert m.on_order([R, G]) == []
    assert m.on_order([B, R]) == [('cancel',), ('drive', B)]
    assert m.on_order([]) == [('cancel',)] and m.state == 'idle'


def test_repeated_order_during_dwell_does_not_restart_it():
    m, c = make()
    m.on_order([R])
    m.on_arrived()
    assert m.on_order([R, G]) == []
    c.t = 3.0
    assert m.tick()[0] == ('done', R)


def test_new_order_while_stopped_waits_for_resume():
    m, _ = make()
    m.on_order([R])
    m.on_control('stop')
    assert m.on_order([G]) == [] and m.state == 'stopped'
    assert m.on_arrived() == [] and m.on_drive_failed() == []
    assert m.on_control('resume') == [('cancel',), ('drive', G)]


def test_stop_during_dwell():
    m, c = make()
    m.on_order([R])
    m.on_arrived()
    m.on_control('stop')
    c.t = 10.0
    assert m.tick() == []
    assert m.on_control('resume') == [('cancel',), ('drive', R)]


def test_return_home_in_either_message_order():
    for first in ('order', 'control'):
        m, _ = make()
        m.on_order([R])
        if first == 'order':
            m.on_order([])
            m.on_control('return_home')
        else:
            m.on_control('return_home')
            m.on_order([])
        assert m.state == 'going_home'
        m.on_arrived()
        assert m.state == 'idle'


def test_return_home_after_stop_and_new_order_replaces_it():
    m, _ = make()
    m.on_control('stop')
    assert m.on_control('return_home') == [('cancel',), ('home',)]
    assert m.on_order([G]) == [('cancel',), ('drive', G)] and not m.homing


def test_stop_resume_going_home():
    m, _ = make()
    m.on_control('return_home')
    m.on_control('stop')
    assert m.on_control('resume') == [('cancel',), ('home',)]


def test_unreachable_goes_to_next():
    m, _ = make()
    m.on_order([R, G])
    assert m.on_drive_failed() == [('failed', R, 'unreachable'), ('cancel',), ('drive', G)]


def test_manual_interrupt_keeps_order_until_resume():
    m, c = make()
    m.on_order([R, G])
    for _ in range(2):                  # resume while still manual: interrupted again
        assert m.on_interrupted() == [('cancel',)] and m.state == 'stopped'
        assert m.on_interrupted() == []
        assert m.order == [R, G]
        assert m.on_control('resume') == [('cancel',), ('drive', R)]
    m.on_arrived()
    m.on_interrupted()                  # driven away during the dwell: not delivered
    c.t = 10.0
    assert m.tick() == [] and m.order == [R, G]
    m, _ = make(mapped=False)
    m.on_interrupted()
    assert m.on_control('resume') == [('cancel',), ('explore',)]
    m, _ = make()
    m.on_control('return_home')
    m.on_interrupted()
    assert m.on_control('resume') == [('cancel',), ('home',)]


def test_map_reset_waits_for_start_and_respects_stop():
    m, _ = make()
    m.on_order([R])
    assert m.on_map_reset() == [('cancel',)] and m.order == [] and m.state == 'mapping'
    m.on_explore_request()
    m.on_map_ready()
    m.on_control('stop')
    assert m.on_map_reset() == [('cancel',)] and m.state == 'stopped_mapping'


def test_nothing_moves_until_start_and_reset_waits_again():
    m = Mission(lambda c: True, 3.0, Clock())
    assert m.start() == [] and m.on_control('resume') == []
    assert m.on_control('stop') == [('cancel',)]
    assert m.on_control('resume') == [('cancel',)] and m.explore_state == 'waiting'
    assert m.on_explore_request() == [('cancel',), ('explore',)]
    assert m.on_explore_request() == [('cancel',), ('explore',)]     # again: restart
    m.on_map_ready()
    assert m.on_explore_request() == [] and m.explore_state == 'done'
    assert m.on_map_reset() == [('cancel',)] and m.explore_state == 'waiting'
    assert m.state == 'mapping' and m.on_control('resume') == []


def test_start_clears_stop_while_mapping():
    m, _ = make(mapped=False)
    m.on_interrupted()
    assert m.state == 'stopped_mapping'
    assert m.on_explore_request() == [('cancel',), ('explore',)] and m.state == 'mapping'


def test_failed_exploration_waits_for_retry():
    m, _ = make(mapped=False)
    assert m.on_explore_failed('nothing left') == [] and m.explore_state == 'failed'
    assert m.explore_error == 'nothing left' and m.state == 'mapping'
    assert m.on_explore_failed('again') == [] and m.explore_error == 'nothing left'
    assert m.on_control('stop') and m.on_control('resume') == [('cancel',)]   # no auto retry
    assert m.on_explore_request() == [('cancel',), ('explore',)]
    assert m.explore_state == 'active' and m.explore_error is None


# ---- Runner (mission_node without ROS) ----

class Rig:
    def __init__(self, houses=None):
        self.c = Clock()
        self.d = FakeDriver(5.0, 2.0, self.c)
        self.h = houses or FakeHouses(['red', 'green'])
        m = Mission(lambda c: self.h.find(c) is not None, 3.0, self.c)
        self.out, self.logs = [], []
        self.r = Runner(self.d, self.h, m, lambda *a: self.out.append(a),
                        lambda lv, t: self.logs.append((lv, t)))
        self.r.start()

    def run_until(self, t):
        while self.c.t < t:
            self.c.t += 0.1
            self.r.tick()


def test_runner_waits_for_start_then_maps_and_delivers():
    g = Rig()
    assert g.out == [('state', 'mapping')]
    g.run_until(20.0)
    assert g.d.poll() == 'idle' and g.r.mission.state == 'mapping'
    g.r.on_order([R])
    assert g.d.poll() == 'idle' and g.logs[-1][0] == 'warn'
    g.r.on_explore()
    assert g.d.poll() == 'active'
    g.run_until(25.5)
    assert g.r.mission.state == 'idle' and g.d.poll() == 'idle'
    st = g.r.status(False)
    assert st['explore'] == 'done' and st['mission'] == 'idle'
    assert set(st) >= {'enabled', 'poll', 'why', 'mode', 'view'}
    g.r.on_explore()                                    # ignored once mapped
    assert g.d.poll() == 'idle' and 'ignored' in g.logs[-1][1]
    g.r.on_order([R])
    g.run_until(31.0)
    assert ('done', R) in g.out and g.r.mission.state == 'going_home'
    g.run_until(33.5)
    assert g.r.mission.state == 'idle'


def test_runner_reset_goes_back_to_waiting():
    g = Rig()
    g.r.on_explore()
    g.run_until(2.0)
    g.r.on_reset()
    assert g.d.poll() == 'idle' and g.r.mission.explore_state == 'waiting'
    g.run_until(20.0)
    assert g.d.poll() == 'idle' and g.r.mission.state == 'mapping'


def test_runner_explore_failure_and_retry():
    g = Rig()
    g.r.on_explore()
    g.d.end, g.d.poll = None, lambda: 'failed'          # driver gives up
    g.d.why = 'nothing left to explore'
    g.run_until(1.0)
    assert g.r.mission.explore_state == 'failed' and g.r.mission.state == 'mapping'
    assert sum('exploration failed' in t for _, t in g.logs) == 1      # logged once
    st = g.r.status(True)
    assert st['poll'] == 'failed' and st['explore_error'] == 'nothing left to explore'
    del g.d.poll
    g.r.on_explore()
    assert g.d.poll() == 'active' and g.r.mission.explore_state == 'active'


def test_runner_frozen_by_hand_counts_but_not_stale_after_reset():
    g = Rig(SemanticHouses())
    g.r.on_frozen(True)
    g.run_until(1.0)
    assert g.r.mission.state == 'mapping'               # no houses list yet
    g.r.on_houses(json.dumps([dict(color='red', x=1, y=0)]))
    g.run_until(2.0)
    assert g.r.mission.state == 'idle'
    g.r.on_reset()
    g.r.on_houses(json.dumps([dict(color='red', x=1, y=0)]))
    g.r.on_frozen(True)                                 # stale latched true from the old map
    g.run_until(3.0)
    assert g.r.mission.state == 'mapping'
    g.r.on_frozen(False)
    g.r.on_frozen(True)
    g.run_until(4.0)
    assert g.r.mission.state == 'idle'


def test_fake_driver():
    c = Clock()
    d = FakeDriver(5.0, 2.0, c)
    assert d.poll() == 'idle'
    d.go_home()
    assert d.poll() == 'active'
    c.t = 2.0
    assert d.poll() == 'arrived'
    d.cancel()
    assert d.poll() == 'idle'


def test_semantic_houses_keep_biggest_and_reset():
    h = SemanticHouses()
    assert not h.ready
    h.update(json.dumps([dict(color='red', x=1), dict(color='red', x=2)]))
    assert h.ready and h.find('red')['x'] == 1 and h.find('blue') is None
    h.reset()
    assert not h.ready and h.find('red') is None
