#!/usr/bin/env python3
"""Run the house_vision unit tests without pytest.

    python tools/run_tests.py
"""

import importlib.util
import pathlib
import sys
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

failed = passed = 0
for path in sorted((ROOT / 'test').glob('test_*.py')):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in sorted(n for n in dir(module) if n.startswith('test_')):
        try:
            getattr(module, name)()
            passed += 1
        except Exception:
            failed += 1
            print(f'FAIL {path.stem}.{name}')
            traceback.print_exc()
print(f'{passed} passed, {failed} failed')
sys.exit(1 if failed else 0)
