"""Checks of the choice of the baseline file in tests/fingerprint.py. No simulation is run.

1. Without a file for the platform the reference baseline is chosen, and reported as not this platform's own.
2. With one, that file is chosen; the file of another platform is ignored.
3. The file --save writes is never the reference, and the key has the form <system>-<machine> in lower case.
4. differences() lists changed and missing hashes, and ignores new outputs.
5. versions_note() names a numpy, scipy or Python version that differs from the recorded one, and is empty otherwise.

    python3 tests/test_fingerprint_baseline.py           (about a second)
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fingerprint import BASE, KEY, choose_baseline, differences, platform_file, versions_note  # noqa: E402


def main():
    results = []

    def ck(name, ok):
        results.append(bool(ok))
        print(f"{'PASS' if ok else 'FAIL'}  {name}")

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "fingerprint_baseline.json"
        base.write_text("{}")
        ck("no platform file: the reference is chosen", choose_baseline("sysa-m1", base) == (base, False))
        own = Path(tmp) / "fingerprint_baseline.sysa-m1.json"
        own.write_text("{}")
        ck("platform file present: it is chosen", choose_baseline("sysa-m1", base) == (own, True))
        ck("the file of another platform is ignored", choose_baseline("sysa-m2", base) == (base, False))
    ck("--save does not write the reference", platform_file() != BASE and platform_file().parent == BASE.parent)
    ck("key is <system>-<machine> in lower case", KEY.startswith(sys.platform + "-") and KEY == KEY.lower()
       and not KEY.endswith("-"))
    ref = {"d": {"a": "1", "b": "2", "c": "3"}, "gone": {"a": "4"}}
    got = {"d": {"a": "1", "b": "x", "new": "5"}}
    ck("differences: changed and missing hashes, not new outputs", differences(ref, got) ==
       [("d", "b", "2", "x"), ("d", "c", "3", None), ("gone", "a", "4", None)])
    ck("differences: none for equal hashes", differences(ref, ref) == [])
    now = {"python": "3.9.6", "numpy": "2.0.2", "scipy": "1.13.1"}
    ck("versions note: empty for the recorded versions and for a baseline without them",
       versions_note(dict(now), now) == "" and versions_note({}, now) == "")
    ck("versions note: names the version that changed",
       "scipy 1.13.0 -> 1.13.1" in versions_note(dict(now, scipy="1.13.0"), now)
       and "numpy" not in versions_note(dict(now, scipy="1.13.0"), now))

    print(f"{len(results)} checks: " + ("all passed" if all(results) else "FAILURES"))
    return 0 if all(results) else 1


def test_fingerprint_baseline():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
