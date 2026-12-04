"""
Bed-agitation proxies from the videos, one value per frequency (the disk is masked out).

Usage
  python bed_activity.py --videos "<folder with f_##Hz.mp4>" --csv "<folder with f_##Hz.csv>" --check-roi
  python bed_activity.py --videos "<...>" --csv "<...>" --roi CX CY R --tmax 10 --tag set10s_ [--summary set10s_summary_by_frequency.csv]

--roi is a circle in FULL-RESOLUTION pixels (centre x, centre y, radius) that must lie inside the bath floor.
Run --check-roi first: it saves roi_check.png (first frame with ROI and disk mask) and exits.

Proxies (frame t compared with frame t+k, only pixels outside the ROI-excluded disk neighbourhood):
  sigma_F : RMS of (frame - temporal-median background) / mean background intensity.
            Small for a static bed, larger when beads move.
  P1,P2,P4: correlation between frames separated by 1, 2, 4 frames. 1 = static image; lower = beads rearranged.
  mad1    : mean |frame(t+1) - frame(t)| / mean background intensity.
Errors: standard error over three consecutive time blocks.

LIMITATION: at 30 fps, beads that move by more than about one diameter per frame (1.5 mm, i.e. >45 mm/s)
decorrelate completely between frames, and all proxies saturate. They detect transitions between solid-like /
clustered / weakly agitated states and fully fluidised ones; they do NOT measure bead speed in the fluidised state.
"""
import argparse, re, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def freq_of(p):
    m = re.search(r"f_(\d+(?:\.\d+)?)\s*hz", Path(p).name, re.I) or re.search(r"(\d+(?:\.\d+)?)", Path(p).name)
    return float(m.group(1)) if m else np.nan

def read_gray(path, scale, tmax):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    nmax = int(round(tmax*fps)) if tmax else 10**9
    fr = []
    while len(fr) < nmax:
        ok, im = cap.read()
        if not ok: break
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if scale != 1: g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        fr.append(g)
    cap.release()
    return np.array(fr), fps

def disk_table(csv):
    d = pd.read_csv(csv).sort_values("frame")
    f = d["frame"].values.astype(int); f = f - f.min()          # frames assumed numbered consecutively from the first
    return f, d["x"].values, d["y"].values, d["radius"].values

def masks_for(T, shape, scale, roi, tab, margin):
    h, w = shape
    base = np.zeros((h, w), np.uint8); cx, cy, r = [v*scale for v in roi]
    cv2.circle(base, (int(round(cx)), int(round(cy))), int(round(r)), 1, -1)
    base = base.astype(bool)
    f, x, y, rad = tab; idx = {int(a): i for i, a in enumerate(f)}
    last = None; out = []
    for t in range(T):
        if t in idx: last = idx[t]
        m = base.copy()
        if last is not None:
            dm = np.zeros((h, w), np.uint8)
            cv2.circle(dm, (int(round(x[last]*scale)), int(round(y[last]*scale))), max(1, int(round(rad[last]*scale*margin))), 1, -1)
            m &= ~dm.astype(bool)
        out.append(m)
    return base, out

def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); den = np.sqrt((a*a).sum()*(b*b).sum())
    return (a*b).sum()/den if den > 0 else np.nan

def block_mean_err(x, nb=3):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; parts = np.array_split(x, nb)
    bm = np.array([p.mean() for p in parts if len(p)]); return x.mean(), bm.std(ddof=1)/np.sqrt(len(bm)) if len(bm) > 1 else np.nan

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True); ap.add_argument("--csv", required=True)
    ap.add_argument("--roi", type=float, nargs=3, metavar=("CX", "CY", "R")); ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--tmax", type=float, default=None); ap.add_argument("--tag", default="")
    ap.add_argument("--disk-margin", type=float, default=1.5); ap.add_argument("--check-roi", action="store_true")
    ap.add_argument("--summary", default=None, help="summary_by_frequency.csv of the same set, to plot D against the proxies")
    a = ap.parse_args()
    vdir, cdir = (Path(s.strip().strip('"').strip("'")).expanduser() for s in (a.videos, a.csv))
    for d in (vdir, cdir):
        if not d.is_dir(): sys.exit(f"ERROR: '{d}' is not a folder.")
    vids = sorted(p for p in vdir.rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".avi", ".m4v"))
    if not vids: sys.exit(f"ERROR: no videos found in {vdir}")
    csvs = {freq_of(p): p for p in cdir.rglob("*.csv")}
    rows = []
    for v in vids:
        fq = freq_of(v)
        if fq not in csvs: print(f"  skip {v.name}: no CSV for {fq} Hz in {cdir}"); continue
        st, fps = read_gray(v, a.scale, a.tmax)
        if len(st) < 10: print(f"  skip {v.name}: could not read frames"); continue
        T, h, w = st.shape; tab = disk_table(csvs[fq])
        roi = a.roi if a.roi else (w/2/a.scale, h/2/a.scale, 0.45*min(h, w)/a.scale)
        base, ms = masks_for(T, (h, w), a.scale, roi, tab, a.disk_margin)
        if a.check_roi:
            cap = cv2.VideoCapture(str(v)); ok, im = cap.read(); cap.release()
            cx, cy, r = roi; H0, W0 = im.shape[:2]
            cv2.circle(im, (int(cx), int(cy)), int(r), (0, 255, 0), max(2, W0//400))                         # ROI (green)
            cv2.circle(im, (int(tab[1][0]), int(tab[2][0])), int(tab[3][0]*a.disk_margin), (0, 0, 255), max(2, W0//400))  # masked disk (red)
            cv2.imwrite("roi_check.png", im)
            print(f"Saved roi_check.png from {v.name}: full-resolution frame {W0}x{H0}; ROI circle (green) = centre ({cx:.0f},{cy:.0f}), radius {r:.0f} px; masked disk (red).")
            print(f"CSV x range {np.nanmin(tab[1]):.0f}-{np.nanmax(tab[1]):.0f} px, y range {np.nanmin(tab[2]):.0f}-{np.nanmax(tab[2]):.0f} px (must lie inside the frame).")
            return
        B = np.median(st[::3], axis=0).astype(np.float32); bg = float(B[base].mean())
        sF, mad, P = [], [], {1: [], 2: [], 4: []}
        for t in range(T):
            Ft = st[t].astype(np.float32); m = ms[t]
            sF.append(np.sqrt(np.mean((Ft[m]-B[m])**2))/bg)
            if t+1 < T: mm = m & ms[t+1]; mad.append(np.mean(np.abs(st[t+1].astype(np.float32)[mm]-Ft[mm]))/bg)
            for k in P:
                if t+k < T: mm = m & ms[t+k]; P[k].append(corr(Ft[mm], st[t+k].astype(np.float32)[mm]))
        r = dict(freq=fq, file=v.name, fps=fps, n_frames=T)
        for name, arr in (("sigma_F", sF), ("mad1", mad), ("P1", P[1]), ("P2", P[2]), ("P4", P[4])):
            r[name], r[name+"_err"] = block_mean_err(arr)
        rows.append(r); print(f"  {v.name}: sigma_F={r['sigma_F']:.3f}  P1={r['P1']:.3f}  mad1={r['mad1']:.3f}")
    tab = pd.DataFrame(rows).sort_values("freq"); tab.to_csv(f"{a.tag}bed_activity.csv", index=False)
    S = pd.read_csv(a.summary).sort_values("freq") if a.summary else None
    n = 4 if S is not None else 3; fig, ax = plt.subplots(1, n, figsize=(4.2*n, 3.6))
    ax[0].errorbar(tab.freq, tab.sigma_F, yerr=tab.sigma_F_err, fmt="o-", ms=4, capsize=2); ax[0].set_ylabel(r"$\sigma_F$ (relative)")
    for k, c in ((1, "C0"), (2, "C1"), (4, "C2")): ax[1].errorbar(tab.freq, tab[f"P{k}"], yerr=tab[f"P{k}_err"], fmt="o-", ms=3, capsize=2, label=f"k={k} frames", color=c)
    ax[1].set_ylabel("frame correlation $P_k$"); ax[1].legend(fontsize=7)
    ax[2].errorbar(tab.freq, tab.mad1, yerr=tab.mad1_err, fmt="o-", ms=4, capsize=2); ax[2].set_ylabel("mean |frame difference| (relative)")
    for q in ax[:3]: q.set_xlabel("f (Hz)")
    if S is not None:
        m = tab.merge(S[["freq", "D_lin"]], on="freq"); sc = ax[3].scatter(m.sigma_F, m.D_lin, c=m.freq, cmap="viridis")
        ax[3].set_xlabel(r"$\sigma_F$"); ax[3].set_ylabel(r"$D$ (mm$^2$/s)"); plt.colorbar(sc, ax=ax[3], label="f (Hz)")
    plt.tight_layout(); plt.savefig(f"{a.tag}bed_activity.png", dpi=150); print(f"Saved {a.tag}bed_activity.csv, {a.tag}bed_activity.png")
if __name__ == "__main__": main()
