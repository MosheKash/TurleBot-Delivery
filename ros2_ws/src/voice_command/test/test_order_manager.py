from voice_command.command_parser import Command
from voice_command.order_manager_core import OrderManager
from voice_command.order_parser import Stop

R, B, G = Stop('red'), Stop('blue', 3), Stop('green')


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def confirmed(m, cmd):
    m.handle(cmd)
    return m.handle(Command('confirm'))


def test_new_order_needs_confirm():
    m = OrderManager()
    acts = m.handle(Command('new_order', [R, B]))
    assert acts == [('say', 'New route: red, then blue 3. Say confirm or cancel.')]
    assert m.order == []
    acts = m.handle(Command('confirm'))
    assert ('order', [R, B]) in acts and m.order == [R, B]


def test_deny_keeps_order():
    m = OrderManager()
    confirmed(m, Command('new_order', [R]))
    m.handle(Command('new_order', [G]))
    assert m.handle(Command('deny')) == [('say', 'Okay, no change.')]
    assert m.order == [R]


def test_stop_and_resume_act_at_once():
    m = OrderManager()
    assert ('control', 'stop') in m.handle(Command('stop'))
    assert ('control', 'resume') in m.handle(Command('resume'))
    assert m.pending is None


def test_confirm_while_stopped_means_resume():
    m = OrderManager()
    confirmed(m, Command('new_order', [R]))
    m.handle(Command('stop'))
    assert m.context().endswith('The robot is stopped, waiting to be told to continue.')
    # "Sounds good, go for it" read as confirm, with nothing to confirm -> carry on
    assert m.handle(Command('confirm')) == [('control', 'resume'), ('say', 'Continuing.')]
    assert not m.stopped and 'stopped' not in m.context()
    assert m.handle(Command('confirm')) == [('say', 'There is nothing to confirm.')]


def test_confirm_while_stopped_with_pending_confirms_the_change():
    m = OrderManager()
    m.handle(Command('stop'))
    m.handle(Command('new_order', [G]))
    acts = m.handle(Command('confirm'))
    assert ('order', [G]) in acts and m.stopped      # confirms the order, still stopped
    m.handle(Command('deny'))                        # "no" while stopped: nothing happens
    assert m.stopped


def test_resume_and_return_home_clear_stopped():
    m = OrderManager()
    m.handle(Command('stop'))
    m.handle(Command('resume'))
    assert not m.stopped
    m.handle(Command('stop'))
    confirmed(m, Command('return_home'))
    assert not m.stopped


def test_add_at_position_and_end():
    m = OrderManager()
    confirmed(m, Command('new_order', [R, B]))
    confirmed(m, Command('add_stops', [G], position=0))
    assert m.order == [G, R, B]
    confirmed(m, Command('add_stops', [Stop('yellow')]))
    assert m.order[-1] == Stop('yellow')


def test_remove_by_color_only():
    m = OrderManager()
    confirmed(m, Command('new_order', [R, B]))
    confirmed(m, Command('remove_stop', [Stop('blue')]))
    assert m.order == [R]


def test_remove_missing_house_is_refused():
    m = OrderManager()
    confirmed(m, Command('new_order', [R]))
    assert m.handle(Command('remove_stop', [G])) == [('say', 'green is not in the order.')]
    assert m.pending is None


def test_cancel_and_return_home():
    m = OrderManager()
    confirmed(m, Command('new_order', [R]))
    acts = confirmed(m, Command('cancel_order'))
    assert ('order', []) in acts and m.order == []
    confirmed(m, Command('new_order', [R]))
    acts = confirmed(m, Command('return_home'))
    assert ('control', 'return_home') in acts and m.order == []


def test_confirm_timeout():
    clock = Clock()
    m = OrderManager(confirm_timeout_s=20, clock=clock)
    m.handle(Command('new_order', [R]))
    clock.t = 25
    assert m.tick() and m.pending is None
    assert m.handle(Command('confirm')) == [('say', 'There is nothing to confirm.')]


def test_context_and_house_done():
    m = OrderManager()
    assert m.context() == 'There is no current order.'
    confirmed(m, Command('new_order', [R, B]))
    assert m.context() == 'Current order: red, then blue 3. Next house: red.'
    m.house_done(R)
    assert m.order == [B]
    m.handle(Command('add_stops', [G]))
    assert m.context().startswith('You asked the user to confirm: New route: blue 3, then green')


def mapped_manager():
    m = OrderManager()
    m.nav_state_changed('mapping')
    m.nav_state_changed('idle')
    return m


def test_no_nav_state_accepts_orders():
    m = OrderManager()
    assert m.nav_state is None and m.mapped
    assert ('order', [R]) in confirmed(m, Command('new_order', [R]))


def test_mapping_refuses_orders_and_return_home():
    m = OrderManager()
    assert m.nav_state_changed('mapping') == []          # nothing to drop: silent
    for cmd in (Command('new_order', [R]), Command('add_stops', [G]), Command('return_home')):
        assert m.handle(cmd) == [('say', 'I am still mapping the arena. Please wait.')]
        assert m.pending is None
    assert m.handle(Command('status')) == [('say', 'I am still mapping the arena. Please wait.')]
    # stop and resume still work
    assert ('control', 'stop') in m.handle(Command('stop'))
    assert ('control', 'resume') in m.handle(Command('resume'))


def test_map_ready_is_announced_once():
    m = OrderManager()
    m.nav_state_changed('mapping')
    assert m.nav_state_changed('idle') == [('say', 'The map is done. I am ready for orders.')]
    assert m.nav_state_changed('driving') == []
    assert ('order', [R]) in confirmed(m, Command('new_order', [R]))


def test_idle_without_mapping_is_not_announced():
    m = OrderManager()          # order_manager started after nav finished mapping
    assert m.nav_state_changed('idle') == []


def test_stopped_hides_mapping():
    m = OrderManager()
    m.nav_state_changed('mapping')
    m.nav_state_changed('stopped')
    assert not m.mapped
    assert m.handle(Command('new_order', [R])) == [
        ('say', 'I am still mapping the arena. Please wait.')]
    m.nav_state_changed('mapping')
    assert m.nav_state_changed('idle')[0][1].startswith('The map is done')


def test_mapping_again_drops_order_and_pending():
    m = mapped_manager()
    confirmed(m, Command('new_order', [R, B]))
    m.handle(Command('add_stops', [G]))
    acts = m.nav_state_changed('mapping')
    assert acts == [('order', []),
                    ('say', 'I have to map the arena again, so I dropped the order.')]
    assert m.order == [] and m.pending is None and not m.mapped


def test_map_reset_while_stopped_drops_order_once():
    m = mapped_manager()
    confirmed(m, Command('new_order', [R]))
    m.handle(Command('stop'))
    m.nav_state_changed('stopped')
    assert ('order', []) in m.map_reset()       # state stays "stopped": only the reset tells us
    assert not m.mapped and m.order == []
    assert m.nav_state_changed('mapping') == []    # already dropped: not said twice


def test_house_done_republishes_and_announces():
    m = mapped_manager()
    confirmed(m, Command('new_order', [R, B]))
    assert m.house_done(R) == [('order', [B]), ('say', 'Delivered to red.')]
    assert m.house_done(B) == [('order', []), ('say', 'Delivered to blue 3.')]


def test_house_done_removed_from_pending_change():
    m = mapped_manager()
    confirmed(m, Command('new_order', [R, B]))
    m.handle(Command('add_stops', [G]))             # read back as red, blue 3, then green
    m.house_done(R)
    assert ('order', [B, G]) in m.handle(Command('confirm'))


def test_house_failed():
    m = mapped_manager()
    confirmed(m, Command('new_order', [R, B, G]))
    assert m.house_failed(Stop('red'), 'unreachable') == [
        ('order', [B, G]), ('say', 'I cannot reach the red house.')]
    # nav echoes the stop it was sent, but a color-only match is enough
    assert m.house_failed(Stop('blue'), 'no_such_house') == [
        ('order', [G]), ('say', 'I could not find the blue house.')]
    assert m.house_failed(Stop('rainbow'), 'no_such_house') == [
        ('say', 'There is no rainbow house.')]
    assert m.order == [G]


def test_back_home_is_announced():
    m = mapped_manager()
    confirmed(m, Command('return_home'))
    m.nav_state_changed('going_home')
    assert m.nav_state_changed('idle') == [('say', 'I am home.')]


def test_confirm_while_stopped_says_resume():
    m = mapped_manager()
    m.handle(Command('stop'))
    m.handle(Command('new_order', [R]))
    assert m.handle(Command('confirm'))[-1] == (
        'say', 'Confirmed. Delivering to red. Say resume to start.')


def test_status_and_none():
    m = OrderManager()
    assert m.handle(Command('none')) == []
    confirmed(m, Command('new_order', [R, B]))
    assert m.handle(Command('status')) == [
        ('say', '2 houses left: red, then blue 3. Next is red.')]


def test_time_limit_republishes_and_speaks_once():
    m = OrderManager()
    confirmed(m, Command('new_order', [R, B, G]))
    assert m.house_failed(R, 'time_limit') == []
    assert m.house_failed(B, 'time_limit') == []
    assert m.house_failed(G, 'time_limit') == [('order', []), ('say', 'Time is up. Going home.')]


def test_cancel_says_ready_and_clears_stop():
    m = OrderManager()
    confirmed(m, Command('new_order', [R]))
    m.handle(Command('stop'))
    acts = confirmed(m, Command('cancel_order'))
    assert acts == [('order', []), ('say', 'Order cancelled. I am ready for more orders.')]
    assert not m.stopped
