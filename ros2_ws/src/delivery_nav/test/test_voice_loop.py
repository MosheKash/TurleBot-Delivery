"""Voice + mission end to end, without ROS: voice_command's OrderManager and delivery_nav's
Runner/Mission joined by fake topics, FakeDriver, fake clock (desk test: no robot, no ROS).

Messages are queued and delivered in order after each step, like ROS callbacks on one thread.
"""
import os
import sys
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '../../voice_command'))
from delivery_nav.driver import FakeDriver  # noqa: E402
from delivery_nav.houses import SemanticHouses  # noqa: E402
from delivery_nav.mission_core import Mission  # noqa: E402
from delivery_nav.runner import Runner  # noqa: E402
from voice_command.command_parser import Command  # noqa: E402
from voice_command.order_manager_core import OrderManager  # noqa: E402
from voice_command.order_parser import Stop  # noqa: E402

R, G, B, P = Stop('red'), Stop('green'), Stop('blue'), Stop('purple')
HOUSES = '[{"color": "red", "x": 1, "y": 0, "w": 0.2, "h": 0.2},' \
         ' {"color": "green", "x": 0, "y": 1, "w": 0.2, "h": 0.2},' \
         ' {"color": "blue", "x": 1, "y": 1, "w": 0.2, "h": 0.2}]'      # no purple house


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


class Loop:
    def __init__(self, explore_s=5.0, drive_s=2.0, dwell_s=3.0):
        self.c = Clock()
        self.d = FakeDriver(explore_s, drive_s, self.c)
        self.h = SemanticHouses()
        self.q = deque()
        self.said, self.states, self.orders = [], [], []
        m = Mission(lambda col: self.h.find(col) is not None, dwell_s, self.c)
        self.r = Runner(self.d, self.h, m, lambda *a: self.q.append(('nav',) + a),
                        lambda lv, t: None)
        self.om = OrderManager(clock=self.c)
        self.r.start()
        self.pump()

    # topics
    def pump(self):
        while self.q:
            src, kind, *args = self.q.popleft()
            if src == 'nav':
                if kind == 'state':
                    self.states.append(args[0])
                    self.voice(self.om.nav_state_changed(args[0]))
                elif kind == 'done':
                    self.voice(self.om.house_done(args[0]))
                elif kind == 'failed':
                    self.voice(self.om.house_failed(args[0], args[1]))
            elif kind == 'order':
                self.orders.append([s.color for s in args[0]])
                self.r.on_order(args[0])
            elif kind == 'control':
                self.r.on_control(args[0])

    def voice(self, acts):
        for a in acts:
            if a[0] == 'say':
                self.said.append(a[1])
            else:
                self.q.append(('voice',) + a)

    def say(self, intent, stops=(), **k):
        self.voice(self.om.handle(Command(intent, list(stops), **k)))
        self.pump()

    def run_until(self, t):
        while self.c.t < t - 1e-9:
            self.c.t = round(self.c.t + 0.1, 6)
            self.r.tick()
            self.voice(self.om.tick())
            self.pump()

    def map_it(self):
        self.r.on_explore()
        self.pump()
        self.r.on_houses(HOUSES)
        self.run_until(self.c.t + 6)
        assert self.r.mission.state == 'idle', self.r.mission.state

    def heard(self, text):
        return any(text in s for s in self.said)


def test_order_while_mapping_is_refused_then_ready():
    g = Loop()
    g.say('new_order', [R])
    assert g.heard('still mapping') and g.orders == []
    g.map_it()
    assert g.heard('The map is done')
    g.say('new_order', [R])
    assert g.r.mission.order == []                  # needs confirm
    g.say('confirm')
    assert g.r.mission.state == 'driving' and g.orders[-1] == ['red']


def test_three_houses_in_order_with_reports():
    g = Loop()
    g.map_it()
    g.say('new_order', [R, G, B])
    g.say('confirm')
    g.run_until(g.c.t + 30)
    assert [s for s in g.said if s.startswith('Delivered')] == \
        ['Delivered to red.', 'Delivered to green.', 'Delivered to blue.']
    assert g.orders[-1] == [] and g.om.order == [] and g.r.mission.state == 'idle'
    # every republished order is consistent with what the mission had left
    assert g.orders[1:] == [['green', 'blue'], ['blue'], []]


def test_skip_a_house_mid_run():
    g = Loop()
    g.map_it()
    g.say('new_order', [R, G, B])
    g.say('confirm')
    g.run_until(g.c.t + 1)
    g.say('remove_stop', [G])
    g.say('confirm')
    g.run_until(g.c.t + 30)
    assert not g.heard('Delivered to green') and g.heard('Delivered to blue')


def test_stop_and_resume():
    g = Loop()
    g.map_it()
    g.say('new_order', [R])
    g.say('confirm')
    g.run_until(g.c.t + 1)
    g.say('stop')
    assert g.r.mission.state == 'stopped' and g.d.poll() == 'idle'
    g.run_until(g.c.t + 10)
    assert not g.heard('Delivered')
    g.say('resume')
    g.run_until(g.c.t + 10)
    assert g.heard('Delivered to red')


def test_return_home_mid_run():
    g = Loop()
    g.map_it()
    g.say('new_order', [R, G])
    g.say('confirm')
    g.run_until(g.c.t + 1)
    g.say('return_home')
    g.say('confirm')
    assert 'going_home' in g.states
    g.run_until(g.c.t + 5)
    assert g.r.mission.state == 'idle' and g.heard('I am home')


def test_missing_house_reported():
    g = Loop()
    g.map_it()
    g.say('new_order', [P, R])
    g.say('confirm')
    assert g.heard('purple') and g.r.mission.order == [R]
    g.run_until(g.c.t + 10)
    assert g.heard('Delivered to red') and g.om.order == []


def test_unreachable_house_goes_to_next():
    g = Loop()
    g.map_it()
    g.say('new_order', [R, G])
    g.say('confirm')
    g.d.end = None                                  # make the drive to red fail
    g.d.poll = (lambda orig: lambda: 'failed' if g.r.mission.order[:1] == [R] else orig())(g.d.poll)
    g.run_until(g.c.t + 0.2)
    assert g.heard('cannot reach the red') and g.om.order == [G]
    g.d.poll = FakeDriver.poll.__get__(g.d)
    g.d.go_to_house(None)
    g.run_until(g.c.t + 10)
    assert g.heard('Delivered to green')


def test_map_reset_mid_delivery():
    g = Loop()
    g.map_it()
    g.say('new_order', [R, G])
    g.say('confirm')
    g.run_until(g.c.t + 1)
    g.r.on_reset()
    g.voice(g.om.map_reset())
    g.pump()
    assert g.r.mission.state == 'mapping' and g.d.poll() == 'idle'
    assert g.om.order == [] and g.heard('map the arena again')
    g.say('new_order', [R])
    assert g.heard('still mapping')
    g.run_until(g.c.t + 20)
    assert g.d.poll() == 'idle'                     # waits for Start, does not explore alone


def test_stop_while_mapping_after_reset_keeps_orders_refused():
    g = Loop()
    g.map_it()
    g.r.on_reset()
    g.voice(g.om.map_reset())
    g.pump()
    g.say('stop')
    assert g.states[-1] == 'stopped_mapping'
    g.say('new_order', [R])
    assert g.om.order == [] and g.said[-1].startswith('I am still mapping')


def test_goes_home_after_last_house_and_says_so():
    g = Loop()
    g.map_it()
    g.say('new_order', [R])
    g.say('confirm')
    g.run_until(g.c.t + 6)
    assert 'going_home' in g.states and g.heard('Delivered to red')
    g.run_until(g.c.t + 3)
    assert g.r.mission.state == 'idle' and g.said[-1] == 'I am home.'


def test_cancel_stays_put_and_is_ready():
    g = Loop()
    g.map_it()
    g.say('new_order', [R, G])
    g.say('confirm')
    g.run_until(g.c.t + 1)
    g.say('stop')
    g.say('cancel_order')
    g.say('confirm')
    assert g.said[-1] == 'Order cancelled. I am ready for more orders.'
    assert g.r.mission.state == 'idle' and 'going_home' not in g.states and g.d.poll() == 'idle'
    g.say('new_order', [G])                     # the stop was cleared: drives at once
    g.say('confirm')
    assert g.r.mission.state == 'driving' and not g.said[-1].endswith('Say resume to start.')


def test_time_limit_goes_home_and_speaks_once():
    g = Loop(drive_s=1000.0)                    # never arrives
    g.map_it()
    g.say('new_order', [R, G, B])
    g.say('confirm')
    n = len(g.said)
    g.run_until(g.c.t + 301)
    assert g.said[n:] == ['Time is up. Going home.'] and g.om.order == []
    assert g.r.mission.state == 'going_home' and g.orders[-1] == []
