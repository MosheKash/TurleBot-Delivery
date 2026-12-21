import json
import urllib.error

from voice_command.command_parser import (
    Command, CommandParser, FallbackLlm, LlmClient, LlmError, cloud_chain, command_schema,
    extract_json, keyword_command, llm_messages, load_env_file, rejection_reason,
    split_color_words, validate)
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


ARENA = ['red', 'green', 'blue', 'purple']


def test_repeated_house_is_explained():
    llm = FakeLlm({'intent': 'new_order', 'position': -1, 'stops': [
        {'color': 'blue'}, {'color': 'purple'}, {'color': 'green'}, {'color': 'blue'}]})
    text = 'Go to blue, then purple, then green, then blue.'
    cmd = CommandParser(ARENA, llm).parse(text)
    assert cmd.intent == 'none' and cmd.error == 'house repeated in order: blue'
    assert rejection_reason(cmd, text, ARENA, 6) == \
        'I cannot visit blue twice. Please say the order again.'


def test_too_many_and_unknown_color_errors_are_explained():
    assert rejection_reason(Command('none', error='too many houses'), 'x', ARENA, 6) == \
        'That is too many houses. The limit is 6.'
    cmd = validate({'intent': 'new_order', 'stops': [{'color': 'pink'}]}, ARENA, 6, 'llm')
    assert rejection_reason(cmd, 'pink house', ARENA, 6) == 'There is no pink house.'


def test_non_arena_color_is_explained():
    say = lambda t: rejection_reason(Command('none'), t, ARENA, 6)
    assert say('Go to the yellow house.') == 'There is no yellow house.'
    assert say('Go to yellow house.') == 'There is no yellow house.'
    assert say('Orange and red.') == 'There is no orange house.'
    assert say('take it to the pink one') == 'There is no pink house.'
    assert say('go to the yellowhouse') == 'There is no yellow house.'
    # chatter is still silent
    assert say('Did you finish the lab report?') is None
    assert say('Write it on the white board.') is None
    assert say('The green one looks nice.') is None


def test_no_reason_for_llm_outage_or_real_commands():
    assert rejection_reason(Command('none', error='LLM request failed: x'),
                            'go to the yellow house', ARENA, 6) is None
    assert rejection_reason(Command('new_order', [Stop('red')]), 'red', ARENA, 6) is None


def test_validate_clears_stops_for_other_intents():
    cmd = validate({'intent': 'stop', 'stops': [{'color': 'red', 'number': 1}],
                    'position': 2}, COLORS, 6, 'llm')
    assert cmd.error is None and cmd.stops == [] and cmd.position == -1


def test_greenhouse_is_split_before_rules():
    p = CommandParser(COLORS, FakeLlm())
    assert split_color_words('Skip the greenhouse', COLORS) == 'Skip the green house'
    assert split_color_words('Greenhouses', COLORS) == 'Green houses'
    assert split_color_words('a greenhorn house', COLORS) == 'a greenhorn house'
    cmd = p.parse('the greenhouse then red')
    assert cmd.source == 'rules' and [s.color for s in cmd.stops] == ['green', 'red']


def test_extract_json_tolerates_think_and_fences():
    assert extract_json('<think>hmm {no}</think>```json\n{"intent": "stop"}\n```') == {'intent': 'stop'}
    try:
        extract_json('sorry')
        assert False
    except ValueError:
        pass


class FakeClient:
    def __init__(self, name, reply=None, error=None):
        self.name, self.reply, self.error, self.calls = name, reply, error, 0

    def complete_json(self, messages, schema):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


def test_fallback_uses_second_on_rate_limit():
    a = FakeClient('groq:x', error=LlmError('HTTP 429', 429, 2.0))
    b = FakeClient('gemini:y', reply={'intent': 'stop', 'stops': [], 'position': -1})
    chain = FallbackLlm([a, b])
    cmd = CommandParser(COLORS, chain).parse('please halt right now, robot friend')
    assert (cmd.intent, cmd.llm) == ('stop', 'gemini:y') and a.calls == b.calls == 1
    assert '429' in chain.last_errors[0]


def test_fallback_all_fail_gives_error():
    chain = FallbackLlm([FakeClient('a', error=LlmError('timeout')),
                         FakeClient('b', reply='not a dict')])
    cmd = CommandParser(COLORS, chain).parse('please go somewhere nice')
    assert cmd.intent == 'none' and 'LLM request failed' in cmd.error


def test_client_steps_down_on_400():
    c = LlmClient('https://example.invalid/v1beta/openai/chat/completions', 'm', extra={'reasoning_effort': 'low'})
    assert c.url.endswith('/v1beta/openai/chat/completions')
    assert LlmClient('http://127.0.0.1:8080').url == 'http://127.0.0.1:8080/v1/chat/completions'
    sent = []

    def post(body):
        sent.append(body)
        if 'reasoning_effort' in body:
            raise LlmError('HTTP 400: unknown field reasoning_effort', 400)
        if body.get('response_format', {}).get('type') == 'json_schema':
            raise LlmError('HTTP 400: json_schema not supported for this model', 400)
        return {'choices': [{'finish_reason': 'stop', 'message': {'content': '{"intent": "stop"}'}}]}
    c._post = post
    assert c.complete_json([], {}) == {'intent': 'stop'}
    assert c.adjustments == ['dropped reasoning_effort', 'response_mode json_object']
    assert len(sent) == 3
    c2 = LlmClient('http://x', 'm', extra={'reasoning_effort': 'none'})
    c2._post = lambda body: (_ for _ in ()).throw(LlmError('HTTP 400: invalid argument', 400)) \
        if 'reasoning_effort' in body else post(body)
    assert c2.complete_json([], {}) == {'intent': 'stop'}
    assert c2.adjustments == ['dropped reasoning_effort', 'response_mode json_object']


def test_env_file_and_chain(tmp_path=None):
    import os
    import tempfile
    d = tmp_path or tempfile.mkdtemp()
    path = os.path.join(str(d), 'k.env')
    with open(path, 'w', newline='') as f:
        f.write('# keys\r\nGROQ_API_KEY="abc"\r\nGEMINI_API_KEY=def\r\n')
    keys = load_env_file(path)
    assert keys == {'GROQ_API_KEY': 'abc', 'GEMINI_API_KEY': 'def'}
    chain = cloud_chain('groq:openai/gpt-oss-120b,gemini:gemini-3.5-flash-lite', keys_file=path)
    assert [c.name for c in chain.clients] == ['groq:openai/gpt-oss-120b', 'gemini:gemini-3.5-flash-lite']
    assert chain.clients[1].url.endswith('/v1beta/openai/chat/completions')
    assert chain.clients[0].extra == {'reasoning_effort': 'low'}
    only = cloud_chain('groq:a,gemini:b', keys={'GEMINI_API_KEY': 'x'})
    assert [c.name for c in only.clients] == ['gemini:b']


def test_deadline_gives_up_on_a_hung_request():
    import time
    from voice_command.command_parser import call_with_deadline
    started = time.monotonic()
    try:
        call_with_deadline(lambda: time.sleep(5), 0.2, 'slow')
        assert False, 'should have timed out'
    except LlmError as e:
        assert e.status == 0 and 'timed out' in str(e)
    assert time.monotonic() - started < 1.0
    assert call_with_deadline(lambda: {'ok': 1}, 1.0) == {'ok': 1}
    try:
        call_with_deadline(lambda: (_ for _ in ()).throw(LlmError('HTTP 429', 429)), 1.0)
        assert False
    except LlmError as e:
        assert e.status == 429


def test_client_post_has_hard_deadline():
    import time
    c = LlmClient('http://x', 'm', timeout_s=0.1)
    c._post_once = lambda body: time.sleep(5)      # e.g. a DNS lookup that never returns
    started = time.monotonic()
    try:
        c.complete_json([], {})
        assert False
    except LlmError as e:
        assert e.status == 0
    assert time.monotonic() - started < 1.5


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_fallback_goes_offline_after_network_failures_and_recovers():
    clock = Clock()
    a = FakeClient('a', error=LlmError('a unreachable: DNS', 0))
    b = FakeClient('b', error=LlmError('b timed out', 0))
    chain = FallbackLlm([a, b], cooldown_s=10.0, clock=clock)
    for _ in range(2):          # first call tries both and fails; second is instant
        try:
            chain.complete_json([], {})
            assert False
        except LlmError:
            pass
    assert (a.calls, b.calls) == (1, 1)
    assert chain.offline_until == 110.0
    cmd = CommandParser(COLORS, chain).parse('please go somewhere nice')
    assert cmd.intent == 'none' and 'offline' in cmd.error and a.calls == 1
    # rules and keyword still work offline
    assert CommandParser(COLORS, chain).parse('red then blue').intent == 'new_order'
    assert CommandParser(COLORS, chain).parse('stop').intent == 'stop'
    clock.t = 111.0             # cooldown over, network back
    a.error = None
    a.reply = {'intent': 'stop', 'stops': [], 'position': -1}
    assert chain.complete_json([], {})['intent'] == 'stop'
    assert chain.offline_until == 0.0 and a.calls == 2


def test_fallback_no_cooldown_on_rate_limit_or_bad_reply():
    clock = Clock()
    a = FakeClient('a', error=LlmError('HTTP 429', 429))
    b = FakeClient('b', error=LlmError('b unreachable', 0))
    chain = FallbackLlm([a, b], cooldown_s=10.0, clock=clock)
    try:
        chain.complete_json([], {})
        assert False
    except LlmError:
        pass
    assert chain.offline_until == 0.0
    chain2 = FallbackLlm([FakeClient('c', reply='not a dict')], cooldown_s=10.0, clock=clock)
    try:
        chain2.complete_json([], {})
        assert False
    except LlmError:
        pass
    assert chain2.offline_until == 0.0
    # default: no cooldown at all
    chain3 = FallbackLlm([FakeClient('d', error=LlmError('x', 0))], clock=clock)
    try:
        chain3.complete_json([], {})
    except LlmError:
        pass
    assert chain3.offline_until == 0.0


def test_schema_and_messages_are_json_ready():
    schema = command_schema(COLORS, 6)
    assert schema['properties']['stops']['items']['properties']['color']['enum'] == COLORS
    messages = llm_messages('hello', COLORS, '')
    json.dumps(messages)
    assert messages[-1] == {'role': 'user', 'content': 'hello'}
    assert 'red, green, blue' in messages[0]['content']
