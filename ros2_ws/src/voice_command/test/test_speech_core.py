from voice_command.speech_core import MAX_CHARS, clean_text, commands, mixer_command


def test_mixer_command():
    assert mixer_command('plughw:CARD=UACDemoV10,DEV=0', 70) == [
        'amixer', '-q', '-c', 'UACDemoV10', 'sset', 'PCM', '70%']
    assert mixer_command('default', 70) is None
    assert mixer_command('plughw:CARD=X,DEV=0', -1) is None


def test_clean_text_one_line():
    assert clean_text('  Red,\n then\tblue.  ') == 'Red, then blue.'
    assert clean_text('') == '' and clean_text(None) == '' and clean_text(' \n ') == ''
    assert clean_text('a\x00b\x07c') == 'a b c'


def test_clean_text_cuts_long_text_at_a_word():
    text = clean_text('word ' * 200)
    assert len(text) <= MAX_CHARS and text.endswith('word')


def test_commands_keep_text_as_one_argument():
    espeak, aplay = commands('-stop; rm -rf / "quoted"', device='plughw:CARD=Device,DEV=0')
    assert espeak[0] == 'espeak-ng' and espeak[-2:] == ['--', '-stop; rm -rf / "quoted"']
    assert '--stdout' in espeak
    assert aplay == ['aplay', '-q', '-D', 'plughw:CARD=Device,DEV=0']


def test_commands_numbers_are_strings():
    espeak, _ = commands('hi', speed_wpm=150.0, amplitude=120)
    assert espeak[espeak.index('-s') + 1] == '150' and espeak[espeak.index('-a') + 1] == '120'
