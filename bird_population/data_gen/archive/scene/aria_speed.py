#!/usr/bin/env python3
"""WP-A-06: Wo verbringt ARIA seine Zeit, und geht es paralleler, ohne dass sich die Detektionen ändern?
300 Clips einer fertigen Voliere, verglichen mit ihren Detektionen aus WP-A-02. Die Zeiten dienen nur der Planung, nicht dem Paper.
Ein Perch-Fehler landet in ARIA stillschweigend als Nullvektor (ensemble.predict_file), darum zählt `perch_errors` und der Vergleich.
    $PY data_gen/archive/scene/aria_speed.py -> data_gen/results/wp_f/WP-A-02/aria_speed.csv"""
import json, os, subprocess, sys, threading, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import config as C

AV, N = "dev_flamingo_N005_a025_r1", 300
SET = C.ROOT / "data/data_gen/challenge_v5/dev"
WORK = C.ROOT / "data_gen/work/aria_speed"
OUT = C.ROOT / "data_gen/results/wp_f/WP-A-02/aria_speed.csv"
RUNS = [("wie bisher", ""), ("Wiederholung", ""), ("Grenze 4 GB", "4096"), ("Grenze 2 GB", "2048"), ("Perch auf CPU", "cpu")]
CHILD_S = 300     # 1 GB reicht Perch nicht: Jeder Clip läuft dann durch die OOM-Wiederholungen, 168/300 Clips in 90 min. Darum Grenze 1 GB raus und eine Zeitgrenze.


def wait(p: subprocess.Popen, seconds: int = CHILD_S) -> int:
    try:
        return p.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        p.kill()
        return p.wait()


def subset() -> Path:
    d = WORK / "clips"
    d.mkdir(parents=True, exist_ok=True)
    files = sorted((SET / "aviaries" / AV).rglob("*.wav"))
    for f in files[:: len(files) // N][:N]:
        link = d / f.name
        if not link.is_symlink():
            link.symlink_to(f)
    return d


def compare(new: Path, names: set) -> dict:
    ref = pd.read_csv(SET / "detections" / f"{AV}_detections.csv")     # normalisiert (File, Start), frische Läufe im Rohformat von aria-inference
    ref = ref[ref["File"].isin(names)].rename(columns={"File": "File name", "Start": "Start (s)"})
    a = pd.read_csv(new)
    ref["Start (s)"], a["Start (s)"] = ref["Start (s)"].round(2), a["Start (s)"].round(2)
    m = ref.merge(a, how="outer", on=["File name", "Start (s)", "Species"], suffixes=("_ref", "_neu"), indicator=True)
    both = m[m._merge == "both"]
    return dict(rows_ref=len(ref), rows_neu=len(a), nur_ref=int((m._merge == "left_only").sum()), nur_neu=int((m._merge == "right_only").sum()),
                conf_max_diff=float((both.Confidence_ref - both.Confidence_neu).abs().max()) if len(both) else np.nan)


def watch(pid: int, stop: threading.Event, peak: list) -> None:
    while not stop.wait(1):
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            p, _, mib = line.partition(",")
            if p.strip() == str(pid) and mib.strip().isdigit():
                peak[0] = max(peak[0], int(mib))


def child_detect(cap: str, csv: str, clips: str) -> None:
    import tensorflow as tf
    if cap.isdigit():
        tf.config.set_logical_device_configuration(tf.config.list_physical_devices("GPU")[0], [tf.config.LogicalDeviceConfiguration(memory_limit=int(cap))])
    import aria_inference.ensemble as E
    spent, errors = {}, [0]

    def timed(name, fn):
        def wrap(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            except Exception:
                if name == "perch":
                    errors[0] += 1
                raise
            finally:
                spent[name] = spent.get(name, 0.0) + time.perf_counter() - t
        return wrap
    E.load_audio_for_perch = timed("audio", E.load_audio_for_perch)
    E.BirdNETRuntime.analyze_file = timed("birdnet", E.BirdNETRuntime.analyze_file)
    E.PERCHRuntime.extract_embedding = timed("perch", E.PERCHRuntime.extract_embedding)
    E.ARIAInference._fusion_predictions = timed("fusion", E.ARIAInference._fusion_predictions)
    E.ARIAInference.process_directory = timed("alle_clips", E.ARIAInference.process_directory)
    from aria_inference.cli import main
    sys.argv = ["aria-inference", "detect", "--input", clips, "--output", csv, "--model-dir", str(C.BASE / "models"), "--min-confidence", "0.05"]
    try:
        main()
    except SystemExit:
        pass
    Path(csv + ".json").write_text(json.dumps({**spent, "perch_errors": errors[0]}))


def child_batch(clips: str, out: str) -> None:
    """Liefert Perch im Batch dieselben Logits wie ARIA, das jedes Segment einzeln schickt?"""
    import tensorflow as tf
    from aria_inference.audio import load_audio_for_perch, extract_perch_segment, PERCH_SR
    from aria_inference.perch_runtime import PERCHRuntime
    m = C.BASE / "models"
    species = [s.strip() for s in open(m / "ZooCustom_v1_Labels.txt", encoding="utf-8")]
    rt = PERCHRuntime(str(m / "perch_v2_zoo_species_mapping.json"), species)
    x = []
    for f in sorted(Path(clips).glob("*.wav")):
        y = load_audio_for_perch(str(f))
        y = np.pad(y, (0, max(0, 3 * PERCH_SR - len(y))))
        x.append(extract_perch_segment(y, 0.0, 3.0, sr=PERCH_SR, segment_length=3.0))
    x = np.stack(x)
    t = time.perf_counter()
    single = np.stack([rt.extract_embedding(s)[0] for s in x])
    rows = [dict(batch=1, clips_s=len(x) / (time.perf_counter() - t), logit_max_diff=0.0, vram_peak_mb=np.nan)]
    idx = rt.species_indices
    for b in (16, 64, 256):
        try:
            tf.config.experimental.reset_memory_stats("GPU:0")
            t = time.perf_counter()
            parts = []
            for i in range(0, len(x), b):
                v = rt.model.batch_embed(x[i:i + b]).logits["label"]
                parts.append(np.asarray(v).reshape(len(x[i:i + b]), -1))
            got = np.concatenate(parts)[:, idx]
            rows.append(dict(batch=b, clips_s=len(x) / (time.perf_counter() - t), logit_max_diff=float(np.abs(got - single).max()),
                             vram_peak_mb=tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2 ** 20))
        except Exception as e:
            rows.append(dict(batch=b, fehler=repr(e)[:200]))
    Path(out).write_text(json.dumps(rows))


def parallel(rows: list[dict], clips: Path, names: set, env: dict) -> None:
    """Das eigentliche Maß: Clips/s aller Prozesse zusammen. Eine Grenze zählt nur, wenn sie allein die Detektionen nicht geändert hat."""
    same = lambda r: r.get("rc") == 0 and r.get("nur_ref") == 0 and r.get("nur_neu") == 0 and r.get("perch_errors") == 0
    ok = [r for r in rows if r["lauf"].startswith("Grenze") and same(r)]
    plan = [(3, "")]
    if ok:      # Maßstab ist der gemessene Bedarf: Die Grenze gilt nur für Perch, BirdNET und der Rest kommen obendrauf
        best = min(ok, key=lambda r: int(r["lauf"].split()[1]))
        n = 28 * 1024 // best["vram_peak_mb"]
        if n > 3:
            plan.append((n, str(int(best["lauf"].split()[1]) * 1024)))
    out = []
    for n, c in plan:
        t, ps, csvs = time.time(), [], []
        for i in range(n):
            csv = WORK / f"par_{n}_{c or 'frei'}_{i}.csv"
            csvs.append(csv)
            ps.append(subprocess.Popen([sys.executable, __file__, "detect", c, str(csv), str(clips)], env=env))
        rcs = [wait(p) for p in ps]
        wall = time.time() - t
        cmp = [compare(f, names) if r == 0 and f.exists() else None for r, f in zip(rcs, csvs)]
        ok = all(x and x["nur_ref"] == 0 and x["nur_neu"] == 0 for x in cmp)
        errs = sum(json.loads(Path(f"{f}.json").read_text())["perch_errors"] for r, f in zip(rcs, csvs) if r == 0 and Path(f"{f}.json").exists())
        out.append(dict(prozesse=n, grenze_mb=c or "frei", gesamt_s=round(wall), clips_s_gesamt=round(n * len(names) / wall, 2), rc_fehler=sum(r != 0 for r in rcs),
                        identisch=ok, perch_errors=errs, conf_max_diff=max((x["conf_max_diff"] for x in cmp if x), default=np.nan)))
        pd.DataFrame(out).to_csv(OUT.with_name("aria_speed_parallel.csv"), index=False)
        print(out[-1], flush=True)


def fast(env: dict, whole: bool = False) -> None:
    """aria_fast.py gegen aria-inference im selben Moment, weil daneben Blöcke laufen. Wand-Zeit samt Laden der Modelle.
    300 Clips zeigen vor allem das Laden (rund 11 s von 22), darum zählt für die Entscheidung die ganze Voliere (`block`)."""
    clips = SET / "aviaries" / AV if whole else subset()
    names = {p.name for p in clips.rglob("*.wav")}
    rows = []
    tag = "block" if whole else "fast"
    for w in ((3, 2, 0) if whole else (0, 1, 2, 3, 0, 2)):
        csv = WORK / f"{tag}_{w}_{len(rows)}.csv"
        script = [str(C.VENV / "bin/aria-inference")] if not w else [sys.executable, str(HERE / "aria_fast.py")]
        cmd = [*script, "detect", "--input", str(clips), "--output", str(csv), "--model-dir", str(C.BASE / "models"), "--min-confidence", "0.05"]
        t = time.time()
        p = subprocess.Popen(cmd, env={**env, "ARIA_BIRDNET_WORKERS": str(w or 2)})
        rc = wait(p, 1500 if whole else CHILD_S)
        wall = time.time() - t
        rows.append(dict(birdnet_prozesse=w, rc=rc, gesamt_s=round(wall, 1), clips_s=round(len(names) / wall, 1), **(compare(csv, names) if rc == 0 and csv.exists() else {})))
        pd.DataFrame(rows).to_csv(OUT.with_name(f"aria_speed_{tag}.csv"), index=False)
        print(rows[-1], flush=True)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in ("fast", "block"):
        sys.path.insert(0, str(C.BASE))
        from run_baseline import gpu_env
        env = gpu_env()
        env.pop("CUDA_VISIBLE_DEVICES", None)
        return fast(env, sys.argv[1] == "block")
    if len(sys.argv) > 1 and sys.argv[1] == "detect":
        return child_detect(*sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "batch":
        return child_batch(*sys.argv[2:])
    sys.path.insert(0, str(C.BASE))
    from run_baseline import gpu_env
    env = gpu_env()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    clips = subset()
    names = {p.name for p in clips.glob("*.wav")}
    rows = []
    for name, cap in RUNS:
        csv = WORK / f"run_{name.replace(' ', '_')}.csv"
        e = {**env, "CUDA_VISIBLE_DEVICES": ""} if cap == "cpu" else env
        t, peak, stop = time.time(), [0], threading.Event()
        p = subprocess.Popen([sys.executable, __file__, "detect", cap, str(csv), str(clips)], env=e)
        threading.Thread(target=watch, args=(p.pid, stop, peak), daemon=True).start()
        rc = wait(p)
        stop.set()
        row = dict(lauf=name, rc=rc, gesamt_s=round(time.time() - t), vram_peak_mb=peak[0])
        if rc == 0 and csv.exists():
            row.update(compare(csv, names))
            row.update({k: round(v, 1) for k, v in json.loads(Path(f"{csv}.json").read_text()).items()})
        rows.append(row)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(row, flush=True)
    parallel(rows, clips, names, env)
    res = WORK / "batch.json"
    subprocess.run([sys.executable, __file__, "batch", str(clips), str(res)], env=env, check=False, timeout=2 * CHILD_S)
    if res.exists():
        d = pd.DataFrame(json.loads(res.read_text()))
        d.to_csv(OUT.with_name("aria_speed_batch.csv"), index=False)
        print(d.to_string(), flush=True)


if __name__ == "__main__":
    main()
