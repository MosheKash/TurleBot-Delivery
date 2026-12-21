import json
import urllib.error

from voice_command.command_parser import (
    CommandParser, command_schema, keyword_command, llm_messages, validate)
from voice_command.order_parser import Stop

COLORS = ['red', 'green', 'blue']


class FakeLlm:
    def __init__(self, reply=None, fail=False):
        self.reply, self.fail, self.calls = reply, fail, []

    def complete_json(self, messages, schema):
        self.calls.append(messages)
        if self.fail:
            raise urllib.error.URLError('connection refused')
        return self.reply


def test_keyword_stop_skips_llm():
    llm = FakeLlm()
    cmd = CommandParser(COLORS, llm).parse('Stop!')
    assert (cmd.intent, cmd.source) == ('stop', 'keyword')
    assert llm.calls == []


def test_long_sentence_with_stop_is_not_keyword():
    assert keyword_command('stop at the red house then blue') is None


def test_rules_color_list_and_replies():
    p = CommandParser(COLORS, FakeLlm())
    assert p.parse('red then blue 2').to_dict()['stops'] == [
        {'color': 'red', 'number': -1}, {'color': 'blue', 'number': 2}]
    assert p.parse('Yes.').intent == 'confirm'
    assert p.parse('cancel').intent == 'deny'
    assert p.llm.calls == []


def test_cancel_order_sentence_goes_to_llm():
    llm = FakeLlm({'intent': 'cancel_order', 'stops': [], 'position': -1})
    cmd = CommandParser(COLORS, llm).parse('Cancel the whole order.')
    assert (cmd.intent, cmd.source) == ('cancel_order', 'llm')


def test_llm_order_and_context_in_prompt():
    llm = FakeLlm({'intent': 'add_stops', 'stops': [{'color': 'green', 'number': -1}],
                   'position': 0})
    cmd = CommandParser(COLORS, llm).parse('also swing by green first', 'Current order: red.')
    assert cmd.intent == 'add_stops' and cmd.stops == [Stop('green')] and cmd.position == 0
    assert 'Current order: red.' in llm.calls[0][0]['content']


def test_llm_failure_gives_none_with_error():
    cmd = CommandParser(COLORS, FakeLlm(fail=True)).parse('please go somewhere nice')
    assert cmd.intent == 'none' and 'LLM request failed' in cmd.error


def test_validate_rejects_bad_replies():
    assert validate({'intent': 'fly'}, COLORS, 6, 'llm').error
    assert validate({'intent': 'new_order', 'stops': [{'color': 'pink', 'number': -1}]},
                    COLORS, 6, 'llm').error
    assert validate({'intent': 'new_order', 'stops': []}, COLORS, 6, 'llm').error
    assert validate({'intent': 'new_order', 'stops': [{'color': 'red', 'number': 1}] * 2},
                    COLORS, 6, 'llm').error


def test_validate_clears_stops_for_other_intents():
    cmd = validate({'intent': 'stop', 'stops': [{'color': 'red', 'number': 1}],
                    'position': 2}, COLORS, 6, 'llm')
    assert cmd.error is None and cmd.stops == [] and cmd.position == -1


def test_schema_and_messages_are_json_ready():
    schema = command_schema(COLORS, 6)
    assert schema['properties']['stops']['items']['properties']['color']['enum'] == COLORS
    messages = llm_messages('hello', COLORS, '')
    json.dumps(messages)
    assert messages[-1] == {'role': 'user', 'content': 'hello'}
    assert 'red, green, blue' in messages[0]['content']
