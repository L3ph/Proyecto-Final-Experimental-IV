"""
Analysis of disk trajectories (CSV columns: frame, time, x, y, radius; x,y,radius in px).
One video per frequency -> uncertainties from non-overlapping time windows (bootstrap).

Usage:  python brownian_analysis.py  DATA_FOLDER  [--disk-diam-mm 6] [--tmax 10]
Frequency is parsed from the filename (e.g. "f_46Hz.csv" -> 46). Edit parse_freq() if needed.
"""
import re, sys, os, argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- model ----------------
def msd_model(dt, D, tau, s2):
    """2D underdamped Brownian MSD (Faraday paper Eq. 9) + tracking-noise offset 4*s2."""
    return 4*D*tau*(dt/tau - 1 + np.exp(-dt/tau)) + 4*s2

# ---------------- io ----------------
def parse_freq(path):
    name = Path(path).name
    m = re.search(r'(\d+(?:\.\d+)?)\s*hz', name, re.I) or re.search(r'(\d+(?:\.\d+)?)', name)
    return float(m.group(1)) if m else np.nan

def load(path, disk_diam_mm, tmax=None, mm_per_px=None, tmin=0.0):
    df = pd.read_csv(path).sort_values("frame")
    t0 = df["time"].iloc[0]                      # analyse the time block [tmin, tmax] of the video
    df = df[df["time"] >= t0 + tmin]
    if tmax is not None:
        df = df[df["time"] <= t0 + tmax]
    if mm_per_px is None:   # scale from the disk size seen by the tracker
        mm_per_px = (disk_diam_mm/2) / np.nanmedian(df["radius"])
    f = df["frame"].values.astype(int); f -= f.min()
    dt = np.nanmedian(np.diff(df["time"].values))
    pos = np.full((f.max()+1, 2), np.nan)       # NaN where frames are missing
    pos[f, 0] = df["x"].values*mm_per_px
    pos[f, 1] = df["y"].values*mm_per_px
    return pos, dt, mm_per_px

# ---------------- statistics ----------------
def msd_nan(pos, max_lag):
    out = np.full(max_lag, np.nan)
    for k in range(1, max_lag+1):
        d = pos[k:] - pos[:-k]
        s = np.sum(d**2, axis=1)
        if np.isfinite(s).sum() > 5: out[k-1] = np.nanmean(s)
    return out

def detrend(w, dt):
    """Remove constant drift velocity (e.g. from a tilted bath) from one window."""
    v = np.nanmean(np.diff(w, axis=0), axis=0)/dt
    return w - np.outer(np.arange(len(w))*dt, np.nan_to_num(v))

def windows(pos, n, dt, remove_drift=False):
    # Per-window drift removal biases D, tau low (it forces zero net displacement).
    # Only enable if a tilt-induced drift is clearly visible in the raw trajectories.
    return [detrend(pos[i:i+n], dt) if remove_drift else pos[i:i+n] for i in range(0, len(pos)-n+1, n)]

def fit_msd(lags, msd):
    ok = np.isfinite(msd)
    if ok.sum() < 5: return np.full(3, np.nan)
    try:
        p, _ = curve_fit(msd_model,
                         lags[ok], msd[ok], p0=[2.0, 0.2, 0.01],
                         bounds=([0, 1e-3, 0], [1e3, 10, 5]), sigma=msd[ok])  # relative weights
        return p
    except Exception:
        return np.full(3, np.nan)

def fit_lin(lags, msd, lag_min=0.1):
    """Overdamped regime: MSD = 4 D t + b  (b = offset from tracking noise / unresolved ballistic part)."""
    ok = np.isfinite(msd) & (lags >= lag_min)
    if ok.sum() < 3: return np.nan, np.nan
    a, b = np.polyfit(lags[ok], msd[ok], 1, w=1/msd[ok])      # relative weights
    return a/4, b

def loglog_slope(lags, msd, lo, hi):
    """Local MSD exponent alpha from a log-log linear fit over lags in [lo, hi] seconds."""
    ok = np.isfinite(msd) & (msd > 0) & (lags >= lo) & (lags <= hi)
    if ok.sum() < 3: return np.nan
    return np.polyfit(np.log(lags[ok]), np.log(msd[ok]), 1)[0]

def analyse(pos, dt, win_s=5.0, max_lag_s=1.5, n_boot=300, seed=0, remove_drift=False):
    rng = np.random.default_rng(seed)
    n_w = int(round(win_s/dt)); max_lag = int(round(max_lag_s/dt))
    # use all frames: pick the number of windows closest to the requested length, then split evenly
    n_win = max(1, int(round(len(pos)/n_w))); n_w = len(pos)//n_win
    lags = np.arange(1, max_lag+1)*dt
    W = windows(pos, n_w, dt, remove_drift)
    msds = np.array([msd_nan(w, max_lag) for w in W])        # (n_windows, max_lag)
    mean_msd = np.nanmean(msds, axis=0)
    p = fit_msd(lags, mean_msd)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(W), len(W))
        boots.append(fit_msd(lags, np.nanmean(msds[idx], axis=0)))
    boots = np.array(boots)
    err = np.nanstd(boots, axis=0)
    D, tau, s2 = p
    v2_err = np.nanstd(2*boots[:,0]/boots[:,1])
    D_lin, b = fit_lin(lags, mean_msd)
    bl = np.array([fit_lin(lags, np.nanmean(msds[rng.integers(0, len(W), len(W))], axis=0)) for _ in range(n_boot)])
    lo_s, hi_s = 0.5*dt, 4.5*dt          # short lags: 1-4 frames;  mid lags: 0.2-1.0 s
    sb = []
    for _ in range(n_boot):
        m = np.nanmean(msds[rng.integers(0, len(W), len(W))], axis=0)
        sb.append([loglog_slope(lags, m, lo_s, hi_s), loglog_slope(lags, m, 0.2, 1.0)])
    sb = np.array(sb)
    a_short = loglog_slope(lags, mean_msd, lo_s, hi_s); a_mid = loglog_slope(lags, mean_msd, 0.2, 1.0)
    if len(W) < 4: print(f"  warning: only {len(W)} windows -> bootstrap errors unreliable")
    return dict(alpha_short=a_short, alpha_short_err=np.nanstd(sb[:,0]), alpha_mid=a_mid, alpha_mid_err=np.nanstd(sb[:,1]),
                D_lin=D_lin, D_lin_err=np.nanstd(bl[:,0]), intercept_mm2=b, intercept_err=np.nanstd(bl[:,1]),
                D=D, D_err=err[0], tau=tau, tau_err=err[1], sigma_mm=np.sqrt(s2), v2=2*D/tau, v2_err=v2_err,
                n_windows=len(W)), lags, mean_msd

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="+", help="folder with CSVs (spaces allowed, quotes optional)"); ap.add_argument("--disk-diam-mm", type=float, default=6.0)
    ap.add_argument("--tmax", type=float, default=10.0); ap.add_argument("--tmin", type=float, default=0.0); ap.add_argument("--win", type=float, default=2.5); ap.add_argument("--remove-drift", action="store_true"); ap.add_argument("--tag", default="", help="prefix for output files, e.g. set30s_")
    a = ap.parse_args()
    rows, curves = [], {}
    clean = lambda t: Path(t.strip().strip('"').strip("'")).expanduser()
    cands = [clean(" ".join(a.folder))] + [clean(t) for t in a.folder]   # joined path, then each argument
    folder = next((c for c in cands if c.is_dir()), cands[0]).resolve()
    print(f"Looking in: {folder}")
    if not folder.is_dir():
        sys.exit(f"ERROR: '{folder}' is not a folder. Check the path (quote it if it has spaces, "
                 f"and run the script from the right directory). Current dir: {Path.cwd()}")
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() == ".csv")   # includes subfolders
    if not files:
        sys.exit(f"ERROR: no .csv files found in '{folder}' or its subfolders. "
                 f"Contents: {[p.name for p in folder.iterdir()][:15]}")
    print(f"Found {len(files)} CSV files")
    for path in files:
        pos, dt, s = load(path, a.disk_diam_mm, a.tmax, tmin=a.tmin)
        res, lags, msd = analyse(pos, dt, a.win, remove_drift=a.remove_drift)
        res.update(freq=parse_freq(path), file=Path(path).name, mm_per_px=s)
        rows.append(res); curves[res["freq"]] = (lags, msd, res)
    tab = pd.DataFrame(rows).sort_values("freq")
    tab.to_csv(f"{a.tag}summary_by_frequency.csv", index=False); print(tab.round(4).to_string())

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].errorbar(tab["freq"], tab["D_lin"], yerr=tab["D_lin_err"], fmt="o-", ms=4, capsize=2)
    ax[0].set_xlabel("f (Hz)"); ax[0].set_ylabel(r"$D$ (mm$^2$/s)  [linear MSD fit]")
    ax[1].errorbar(tab["freq"], tab["intercept_mm2"], yerr=tab["intercept_err"], fmt="s-", ms=4, capsize=2, color="C1")
    ax[1].set_xlabel("f (Hz)"); ax[1].set_ylabel("MSD intercept (mm$^2$)")
    ax[2].errorbar(tab["freq"], tab["alpha_short"], yerr=tab["alpha_short_err"], fmt="o-", ms=4, capsize=2, label=r"$\alpha$, lags 1-4 frames")
    ax[2].errorbar(tab["freq"], tab["alpha_mid"], yerr=tab["alpha_mid_err"], fmt="s-", ms=4, capsize=2, label=r"$\alpha$, lags 0.2-1 s")
    ax[2].axhline(1, color="k", ls="--", lw=0.8); ax[2].set_xlabel("f (Hz)"); ax[2].set_ylabel(r"MSD exponent $\alpha$"); ax[2].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{a.tag}sweep.png", dpi=150)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    cmap = plt.get_cmap("viridis"); fs = sorted(curves)
    for f in fs:
        lags, msd, _ = curves[f]
        ax.loglog(lags, msd, color=cmap((f-fs[0])/max(fs[-1]-fs[0], 1)), lw=1)
    t = np.array([lags[0], lags[-1]]); ax.loglog(t, 2*t*np.nanmedian([c[1][0]/c[0][0] for c in curves.values()]), "k--", lw=0.8, label="slope 1")
    ax.set_xlabel(r"lag $\Delta t$ (s)"); ax.set_ylabel("MSD (mm$^2$)"); ax.legend()
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(fs[0], fs[-1])); plt.colorbar(sm, ax=ax, label="f (Hz)")
    plt.tight_layout(); plt.savefig(f"{a.tag}msd_all.png", dpi=150)
    print(f"Saved {a.tag}summary_by_frequency.csv, {a.tag}sweep.png, {a.tag}msd_all.png")

if __name__ == "__main__":
    main()
