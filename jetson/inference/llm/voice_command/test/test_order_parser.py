from voice_command.order_parser import (
    NUMBER_ANY, Stop, UNKNOWN_TOKEN, classify_command, describe_order, grammar_words,
    parse_order)


def test_colors_only():
    r = parse_order('red then blue and green')
    assert r.ok
    assert r.stops == [Stop('red'), Stop('blue'), Stop('green')]


def test_colors_with_numbers_words_and_digits():
    r = parse_order('Red 3, blue two, then green house number 7.')
    assert r.ok
    assert r.stops == [Stop('red', 3), Stop('blue', 2), Stop('green', 7)]


def test_homophone_after_color_is_digit():
    assert parse_order('red to blue for').stops == [Stop('red', 2), Stop('blue', 4)]


def test_filler_to_before_color_is_ignored():
    assert parse_order('go to the yellow house').stops == [Stop('yellow')]


def test_unknown_word_rejected():
    r = parse_order('red then magenta')
    assert not r.ok
    assert 'magenta' in r.error


def test_vosk_unknown_token_rejected():
    assert not parse_order(f'red {UNKNOWN_TOKEN} blue').ok


def test_number_without_color_rejected():
    r = parse_order('three red')
    assert not r.ok
    assert 'without a color' in r.error


def test_empty_rejected():
    assert not parse_order('').ok
    assert not parse_order('the house please').ok


def test_require_numbers():
    assert not parse_order('red 1 blue', require_numbers=True).ok
    assert parse_order('red 1 blue 2', require_numbers=True).ok


def test_duplicate_rejected_but_same_color_different_number_ok():
    assert not parse_order('red red').ok
    assert parse_order('red 1 red 2').ok


def test_max_stops():
    assert not parse_order('red blue green yellow', max_stops=3).ok


def test_custom_colors():
    r = parse_order('pink then red', colors=['pink', 'red'])
    assert r.stops == [Stop('pink'), Stop('red')]


def test_classify_command():
    assert classify_command('Confirm.') == 'confirm'
    assert classify_command('yes') == 'confirm'
    assert classify_command('cancel that') == 'cancel'
    assert classify_command('yes no') is None
    assert classify_command('red') is None


def test_describe_order():
    assert describe_order([Stop('red', 3)]) == 'I will deliver to red 3. Say confirm or cancel.'
    text = describe_order([Stop('red'), Stop('blue', 2), Stop('green')])
    assert text == 'I will deliver to red, blue 2, then green. Say confirm or cancel.'


def test_grammar_words():
    words = grammar_words(['red'])
    assert 'red' in words and 'two' in words and 'confirm' in words
    assert 'to' not in words
    assert words[-1] == UNKNOWN_TOKEN
    assert NUMBER_ANY == -1
