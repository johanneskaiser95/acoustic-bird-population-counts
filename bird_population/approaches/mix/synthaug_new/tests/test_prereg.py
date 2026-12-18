"""prereg.json is written once, carries hash and timestamp, and any later edit of it or of the code is caught."""
import json, sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arms as AR, prereg as PR  # noqa: E402


def test_write_once_and_check(tmp_path):
    p = tmp_path / "prereg.json"
    rec = PR.write(p)
    assert rec["sha256"] and rec["created"] and PR.check(p)["sha256"] == rec["sha256"]
    with pytest.raises(SystemExit):
        PR.write(p)


def test_edit_is_caught(tmp_path):
    p = tmp_path / "prereg.json"
    rec = PR.write(p)
    rec["seeds"]["flamingo"]["C"] = [0]
    p.write_text(json.dumps(rec))
    with pytest.raises(SystemExit):
        PR.check(p)


def test_evaluation_needs_prereg(tmp_path):
    with pytest.raises(SystemExit):
        PR.check(tmp_path / "missing.json")


@pytest.mark.skipif(not AR.PREREG.exists(), reason="not frozen yet (first step of the full run)")
def test_frozen_record_intact():
    rec = PR.check()
    assert rec["created"] and len(rec["sha256"]) == 64
