"""Sind Rufbänke von verschiedenen Rechnern gleich? WP-A-02 erzeugt sie auf 5090, 5060, A100 und einmal auf der CPU, mit Batch 32 bis 128.
Rechnet Rufe einer vorhandenen Bank auf dieser GPU neu und vergleicht sie mit den Dateien. Maßstab: dieselben Bedingungen mit anderem Rauschen.
-> data_gen/results/wp_f/WP-A-02/bank_devices.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import stft

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import callbank as B
import config as C

BANKS = {"Laptop": ["dev_hadada_N004_a025_r1", "eval_flamingo_N008_a025_r1", "dev_quelea_N030_a025_r1"],
         "Cluster": ["eval_quelea_N100_a025_r1", "dev_quelea_N100_a025_r1"],
         "PC": ["dev_flamingo_N052_a025_r1"], "CPU": ["dev_hadada_N002_a025_r1"]}
N = 64
OUT = C.ROOT / "data_gen/results/wp_f/WP-A-02/bank_devices.csv"


def log_spec(y: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.abs(stft(y, nperseg=512)[2]) + 1e-4)


def diff(a: np.ndarray, b: np.ndarray) -> dict:
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return dict(corr=float(np.corrcoef(a, b)[0, 1]), snr_db=float(10 * np.log10((a ** 2).sum() / max(((a - b) ** 2).sum(), 1e-20))),
                spec_db=float(np.abs(log_spec(a) - log_spec(b)).mean()), max_abs=float(np.abs(a - b).max()))


def main() -> None:
    rows = []
    for device, names in BANKS.items():
        for name in names:
            root = C.WORK / "scenes" / f"challenge_v5_{name}" / "callbank"
            c = pd.read_parquet(root / "callbank.parquet").head(N)
            version = c.generator.iloc[0]
            fresh = B.render_wpe(c, version, batch=32)
            for r, z in zip(c.itertuples(), fresh):
                rows.append(dict(bank=name, compare=f"{device} gegen PC", **diff(sf.read(root / r.path, dtype="float32")[0], z)))
            for a, b in zip(fresh, B.render_wpe(c, version, batch=64)):
                rows.append(dict(bank=name, compare="PC Batch 32 gegen 64", **diff(a, b)))
            for a, b in zip(fresh, B.render_wpe(c.assign(seed=c.seed.astype(np.int64) + 1), version, batch=32)):
                rows.append(dict(bank=name, compare="Maßstab: anderes Rauschen", **diff(a, b)))
            print(f"  {name} fertig", flush=True)
    d = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False)
    print(d.groupby(["compare"])[["corr", "snr_db", "spec_db", "max_abs"]].agg(["median", "min", "max"]).round(4).T.to_string())
    print(d.groupby(["compare", "bank"])[["corr", "snr_db", "spec_db"]].median().round(4).to_string())


if __name__ == "__main__":
    main()
