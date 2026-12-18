"""WP-003: the eval lock. Runs on a copy of custom_1 in tmp, so a real freeze is never touched."""
import json, shutil, sys
from pathlib import Path
import pytest
import config as C
import count
import freeze

HERE = Path(__file__).resolve().parents[1]
DEFAULTS = {k: count.parser().get_default(k) for k in freeze.COUNT_ARGS}


@pytest.fixture
def copy(tmp_path):
    for p in HERE.glob("*.py"):
        shutil.copy(p, tmp_path)
    r = tmp_path / "results/hadada"; r.mkdir(parents=True)
    for f in ("encoder.pt", "counter.pt"):
        (r / f).write_bytes(f.encode())
    (r / "cluster.json").write_text(json.dumps({"agglomerative": {"param": 0.5}}))
    return tmp_path


def run_eval(monkeypatch, here, *extra):
    monkeypatch.setattr(C, "HERE", here)
    monkeypatch.setattr(sys, "argv", ["count.py", "--species", "hadada", *extra])
    with pytest.raises(SystemExit) as e:
        count.main()
    return str(e.value)


def test_eval_without_freeze_aborts(monkeypatch, copy):
    assert "no pre-registration" in run_eval(monkeypatch, copy, "--split", "eval")
    assert "no pre-registration" in run_eval(monkeypatch, copy, "--aviaries", "eval_aviary_6")


def test_changed_file_after_freeze_aborts(monkeypatch, copy):
    freeze.freeze_species("hadada", "set_counter", DEFAULTS, here=copy)
    assert freeze.check_species("hadada", DEFAULTS, here=copy)["meta"]["method"] == "set_counter"
    with open(copy / "config.py", "a") as f:
        f.write("\n# tuned after freeze\n")
    assert "changed since freeze" in run_eval(monkeypatch, copy, "--split", "eval")


@pytest.mark.parametrize("change", ["checkpoint", "new_module", "count_args"])
def test_other_changes_abort(copy, change):
    freeze.freeze_species("hadada", "agglomerative", DEFAULTS, here=copy)
    args = dict(DEFAULTS)
    if change == "checkpoint":
        (copy / "results/hadada/counter.pt").write_bytes(b"retrained")
    elif change == "new_module":
        (copy / "helper.py").write_text("x = 1\n")
    else:
        args["k"] = 2.5
    with pytest.raises(freeze.Unfrozen):
        freeze.check_species("hadada", args, here=copy)


def test_generic_and_refreeze(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    out = freeze.freeze(tmp_path, ["*.py"], name="main", meta={"method": "tail"})
    assert out == tmp_path / "results/main/preregistration.json"
    assert freeze.check(tmp_path, "main", log=True)["meta"]["method"] == "tail"
    assert len(json.loads(out.read_text())["eval_runs"]) == 1
    (tmp_path / "a.py").write_text("x = 2\n")
    with pytest.raises(freeze.Unfrozen):
        freeze.check(tmp_path, "main")
    with pytest.raises(freeze.Unfrozen):                                              # no silent overwrite
        freeze.freeze(tmp_path, ["*.py"], name="main")
    freeze.freeze(tmp_path, ["*.py"], name="main", reason="bug fix before eval")
    rec = freeze.check(tmp_path, "main")
    assert rec["history"][0]["eval_runs"] and rec["reason"]                           # the earlier eval run stays visible
