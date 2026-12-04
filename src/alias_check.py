"""
Test for a coherent (deterministic) component of the disk motion produced by the plate vibration.

A camera at frame rate fs sees an oscillation of frequency f at f_alias = |f - k*fs|, k = round(f/fs), in [0, fs/2].
If the disk oscillates (laterally) with the plate, the aliased line appears in the velocity spectrum, and the random-walk
(white-noise) hypothesis is contaminated. Frequencies near multiples of fs (30, 60 Hz) alias to ~0 Hz and cannot be tested.

Usage: python alias_check.py --csv "<folder with f_##Hz.csv>" [--tag set10s_] [--fps-true 29.97] [--tmax 10]
Output: alias_check.csv and alias_check.png. R = PSD(velocity) in f_alias +/- 0.4 Hz divided by the PSD in side bands
(1.5-3 Hz away). For white noise R ~ 1 (scatter ~ +/-0.5 for a 10 s video); R > 3 suggests a coherent line.
"""
import argparse, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import welch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def freq_of(p):
    m = re.search(r"f_(\d+(?:\.\d+)?)\s*hz", Path(p).name, re.I) or re.search(r"(\d+(?:\.\d+)?)", Path(p).name)
    return float(m.group(1)) if m else np.nan

def alias(f, fs): return abs(f - round(f/fs)*fs)

def analyse(d, f, fs_true, tmax, half=0.4):
    d = d.sort_values("frame")
    if tmax: d = d[d["time"] <= d["time"].iloc[0] + tmax]
    fr = d["frame"].values.astype(int); fr -= fr.min()
    fs_nom = 1/np.nanmedian(np.diff(d["time"].values)); fs = fs_true or fs_nom
    X = np.full((fr.max()+1, 2), np.nan); X[fr, 0], X[fr, 1] = d["x"].values, d["y"].values
    for j in (0, 1):
        s = pd.Series(X[:, j]).interpolate(limit_direction="both"); X[:, j] = s.values      # short gaps only
    V = np.diff(X, axis=0)*fs_nom                                                          # frame-to-frame velocity
    nper = min(len(V)//2, 256)
    fq, P = welch(V, fs=fs_nom, nperseg=nper, detrend="linear", axis=0); P = P.mean(axis=1)
    fa = alias(f, fs)                                    # alias frequency given the true camera rate
    band = (fq >= fa-half) & (fq <= fa+half)
    side = (((fq >= fa-3) & (fq <= fa-1.5)) | ((fq >= fa+1.5) & (fq <= fa+3))) & (fq > 0.3)
    informative = fa > 2*half + 0.2
    R = P[band].mean()/np.median(P[side]) if informative and band.any() and side.sum() > 2 else np.nan
    return fa, R, informative, fs_nom

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--tag", default="")
    ap.add_argument("--fps-true", type=float, default=None); ap.add_argument("--tmax", type=float, default=None)
    a = ap.parse_args(); cdir = Path(a.csv.strip().strip('"').strip("'")).expanduser()
    if not cdir.is_dir(): sys.exit(f"ERROR: '{cdir}' is not a folder.")
    rows = []
    for p in sorted(cdir.rglob("*.csv")):
        f = freq_of(p); fa, R, inf, fs = analyse(pd.read_csv(p), f, a.fps_true, a.tmax)
        rows.append(dict(freq=f, f_alias_Hz=fa, R=R, informative=inf, fs_nominal=fs, file=p.name))
    t = pd.DataFrame(rows).sort_values("freq"); t.to_csv(f"{a.tag}alias_check.csv", index=False); print(t.round(2).to_string(index=False))
    ok = t[t.informative]; print(f"\ninformative: {len(ok)}/{len(t)}; R>3 at: {ok.loc[ok.R > 3, 'freq'].tolist()}")
    fig, ax = plt.subplots(figsize=(5.5, 3.6)); ax.axhline(1, color="k", ls="--", lw=.8); ax.axhline(3, color="r", ls=":", lw=.8)
    ax.plot(ok.freq, ok.R, "o-", ms=4); ax.set_yscale("log"); ax.set_xlabel("f (Hz)"); ax.set_ylabel("R (alias-line power / background)")
    plt.tight_layout(); plt.savefig(f"{a.tag}alias_check.png", dpi=150)
if __name__ == "__main__": main()
