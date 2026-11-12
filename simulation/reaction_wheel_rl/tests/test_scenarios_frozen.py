"""The held-out E1-E9 suite is frozen: any change to scenarios, seeds or options fails this test.

If the suite ever has to change for a legitimate reason, that must be a reviewed decision made
before looking at RL results, with the new fingerprint recorded here and in the README.
"""
import hashlib
import json

from rwrl.scenarios import build

FULL = "18f480b4e79343921d206166a8d9c7dab4bf691cb5e594e9442d000afa4d8872"
QUICK = "42df1339451577e670320ae06027225ef3093793dc5447b45791de3cd5e11a7f"


def fingerprint(quick):
    return hashlib.sha256(json.dumps(build(quick), sort_keys=True, default=str).encode()).hexdigest()


def test_full_suite_unchanged():
    assert fingerprint(False) == FULL


def test_quick_suite_unchanged():
    assert fingerprint(True) == QUICK
