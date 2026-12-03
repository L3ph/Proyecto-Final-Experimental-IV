"""
Compare D(f) between two analysis runs (e.g. 10 s set and 30 s set).
Usage: python compare_sets.py set10s_summary_by_frequency.csv set30s_summary_by_frequency.csv [--labels 10s 30s] [--inflate 1.5]
Bootstrap errors are inflated (default 1.5) because they underestimate the true dispersion (see README, Sec. 5.1).
"""
import argparse, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--labels", nargs=2, default=["A", "B"])
ap.add_argument("--inflate", type=float, default=1.5)
o = ap.parse_args()
A = pd.read_csv(o.a)[["freq", "D_lin", "D_lin_err"]]; B = pd.read_csv(o.b)[["freq", "D_lin", "D_lin_err"]]
m = A.merge(B, on="freq", suffixes=("_a", "_b")).sort_values("freq")
ea, eb = o.inflate*m.D_lin_err_a, o.inflate*m.D_lin_err_b
m["z"] = (m.D_lin_a - m.D_lin_b)/np.sqrt(ea**2 + eb**2)
m["ratio_b_over_a"] = m.D_lin_b/m.D_lin_a
wa, wb = 1/ea**2, 1/eb**2
m["D_pooled"] = (m.D_lin_a*wa + m.D_lin_b*wb)/(wa + wb); m["D_pooled_err"] = 1/np.sqrt(wa + wb)
chi2 = float(np.nansum(m.z**2)); n = int(m.z.notna().sum())
print(m.round(3).to_string(index=False))
print(f"\nchi2/ndof = {chi2/n:.2f}  (ndof={n}); fraction with |z|<2: {np.mean(np.abs(m.z.dropna()) < 2):.2f}")
print("chi2/ndof ~ 1: the sets are statistically compatible; >> 1: different conditions or underestimated errors.")
m.to_csv("compare_D.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].errorbar(m.freq-0.3, m.D_lin_a, yerr=ea, fmt="o", ms=4, capsize=2, label=o.labels[0])
ax[0].errorbar(m.freq+0.3, m.D_lin_b, yerr=eb, fmt="s", ms=4, capsize=2, label=o.labels[1])
ax[0].set_xlabel("f (Hz)"); ax[0].set_ylabel(r"$D$ (mm$^2$/s)"); ax[0].legend()
ax[1].axhline(0, color="k", lw=0.8); ax[1].axhspan(-2, 2, color="0.9"); ax[1].plot(m.freq, m.z, "o-", ms=4)
ax[1].set_xlabel("f (Hz)"); ax[1].set_ylabel(f"z = (D_{o.labels[0]} - D_{o.labels[1]}) / combined error")
plt.tight_layout(); plt.savefig("compare_D.png", dpi=150); print("Saved compare_D.csv, compare_D.png")
