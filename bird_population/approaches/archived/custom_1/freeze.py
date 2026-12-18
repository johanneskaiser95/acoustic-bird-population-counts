#!/usr/bin/env python3
"""Pre-registration lock: no eval aviary before code and parameters are frozen.

The project has no git, so "I did not tune on eval" needs its own evidence: a
SHA-256 of every file that decides a prediction, written *before* the first
eval run, and re-checked at every eval run. A changed or new file aborts.

    ./freeze.py --species hadada --method set_counter        custom_1 -> results/hadada/preregistration.json
    ./freeze.py --approach approaches/archived/custom_3 --name main --files '*.py' results/params.json
    ./freeze.py --approach approaches/archived/custom_3 --name main --check

Other approaches import it by path (their own `config` would clash with ours):

    spec = importlib.util.spec_from_file_location("freeze", ROOT / "approaches/archived/custom_1/freeze.py")
    freeze = importlib.util.module_from_spec(spec); spec.loader.exec_module(freeze)
    freeze.check("approaches/archived/custom_3", "main")         # raises Unfrozen, else returns the record

Relative file paths are resolved against the approach folder (globs too); a
re-freeze needs --reason and keeps the old record in `history`, and every
eval run that passes the check is logged in `eval_runs`.
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


class Unfrozen(RuntimeError):
    pass


def _dir(approach) -> Path:
    p = Path(approach)
    return (p if p.is_absolute() or p.exists() else ROOT / p).resolve()


def path_for(approach, name: str | None = None) -> Path:
    r = _dir(approach) / "results"
    return r / name / "preregistration.json" if name else r / "preregistration.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def expand(approach, files) -> list[Path]:
    base, out = _dir(approach), []
    for f in map(str, files):
        if any(c in f for c in "*?["):
            hits = sorted(base.glob(f))
            if not hits:
                raise Unfrozen(f"pattern matches nothing in {base}: {f}")
            out += hits
            continue
        p = Path(f)
        p = p if p.is_absolute() else base / p if (base / p).exists() else Path.cwd() / p
        if not p.is_file():
            raise Unfrozen(f"missing file: {f}")
        out.append(p.resolve())
    return sorted(set(out))


def freeze(approach, files, name: str | None = None, meta: dict | None = None, out: Path | None = None,
           reason: str | None = None) -> Path:
    base, out = _dir(approach), Path(out) if out else path_for(approach, name)
    history = []
    if out.exists():
        if not reason:
            raise Unfrozen(f"{out} exists; a re-freeze needs a reason (--reason), the old record is kept")
        old = json.loads(out.read_text())
        history = old.pop("history", []) + [old]
    rec = dict(approach=os.path.relpath(base, ROOT), name=name, date=dt.datetime.now().isoformat(timespec="seconds"),
               files={os.path.relpath(p, base): sha256(p) for p in expand(base, files) if p != out.resolve()},
               meta=meta or {}, reason=reason, eval_runs=[], history=history)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, default=str))
    return out


def check(approach, name: str | None = None, path: Path | None = None, current=None, log: bool = False) -> dict:
    """Raise Unfrozen unless every frozen file still hashes the same.

    current: files that must be covered by the freeze (e.g. all *.py now in the
    folder) -> a module added after the freeze aborts as well.
    """
    base, path = _dir(approach), Path(path) if path else path_for(approach, name)
    if not path.exists():
        raise Unfrozen(f"no pre-registration at {path}: freeze first (approaches/archived/custom_1/freeze.py)")
    rec = json.loads(path.read_text())
    bad = [f for f, h in rec["files"].items() if not (base / f).is_file() or sha256(base / f) != h]
    new = sorted({os.path.relpath(p, base) for p in expand(base, current)} - set(rec["files"])) if current else []
    if bad or new:
        raise Unfrozen(f"{path}: changed since freeze {rec['date']}: {bad}" + (f"; not frozen: {new}" if new else ""))
    if log:
        _log(path, rec)
    return rec


def _log(path: Path, rec: dict):
    rec["eval_runs"].append(dt.datetime.now().isoformat(timespec="seconds"))
    path.write_text(json.dumps(rec, indent=2, default=str))


# ---- custom_1: one record per species -------------------------------------------------------------
HERE = Path(__file__).resolve().parent
COUNT_ARGS = ("min_conf", "k", "max_calls", "seed")          # count.py parameters that change a prediction


def species_record(species: str, here: Path = HERE) -> Path:
    return here / "results" / species / "preregistration.json"


def freeze_species(species: str, method: str, count_args: dict, here: Path = HERE, reason: str | None = None) -> Path:
    """count_args = count.py defaults: parameters live in count.py, whose hash is frozen with the rest."""
    sys.path.insert(0, str(here))
    import config as C, cluster
    res = f"results/{species}/"
    fitted = json.loads((here / res / "cluster.json").read_text()) if (here / res / "cluster.json").exists() else None
    known = [*cluster.METHODS, *(fitted or {}), "set_counter", "set_counter_contam"]     # cluster.json keys (sets.py)
    if method not in known:
        raise Unfrozen(f"unknown method {method}")
    meta = dict(species=species, method=method, config=C.SPECIES[species], count_args=count_args, cluster=fitted)
    files = ["*.py"] + [res + f for f in ("encoder.pt", "counter.pt", "cluster.json")]
    files += [res + f for f in ("counter_contam.pt",) if (here / res / f).exists()]
    return freeze(here, files, meta=meta, out=species_record(species, here), reason=reason)


def check_species(species: str, count_args: dict, here: Path = HERE, log: bool = False) -> dict:
    rec = check(here, path=species_record(species, here), current=["*.py"])
    frozen = rec["meta"]["count_args"]
    diff = {k: (frozen.get(k), count_args[k]) for k in COUNT_ARGS if frozen.get(k) != count_args[k]}
    if diff:
        raise Unfrozen(f"count.py arguments differ from the freeze (frozen, now): {diff}")
    if log:
        _log(species_record(species, here), rec)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--species", help="custom_1 mode: freeze code, config, checkpoints and method of one species")
    ap.add_argument("--method", help="custom_1: the one counter reported on eval (set_counter or a cluster method)")
    ap.add_argument("--approach", help="generic mode: approach folder, e.g. approaches/archived/custom_3")
    ap.add_argument("--name", help="generic mode: tag -> <approach>/results/<name>/preregistration.json")
    ap.add_argument("--files", nargs="*", default=[], help="files or quoted globs, relative to the approach folder")
    ap.add_argument("--meta", nargs="*", default=[], help="key=value pairs stored with the record (method, params)")
    ap.add_argument("--out", help="explicit record path instead of the default")
    ap.add_argument("--reason", help="required to replace an existing record")
    ap.add_argument("--check", action="store_true", help="only verify, exit 1 on mismatch")
    a = ap.parse_args()
    try:
        if a.species:
            import count                                                               # its defaults = the frozen ones
            d = {k: count.parser().get_default(k) for k in COUNT_ARGS}
            if a.check:
                check_species(a.species, d)
                print(f"ok: {a.species} unchanged since freeze")
            elif not a.method:
                ap.error("--method is required")
            else:
                print(freeze_species(a.species, a.method, d, reason=a.reason))
        elif a.approach:
            if a.check:
                rec = check(a.approach, a.name, a.out)
                print(f"ok: {len(rec['files'])} files unchanged since {rec['date']}")
            elif not a.files:
                ap.error("--files is required")
            else:
                print(freeze(a.approach, a.files, a.name, dict(kv.split("=", 1) for kv in a.meta), a.out, a.reason))
        else:
            ap.error("--species or --approach")
    except Unfrozen as e:
        sys.exit(f"freeze: {e}")


if __name__ == "__main__":
    main()
