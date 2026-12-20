"""Power-law orders of the harmonic yields of Rasputnyi et al. (Nat. Phys. 20, 1960 (2024), Source Data of Figs. 3 and 4,
CC BY 4.0): coherent against BSV pump over the intensity range both cover.  For a single-shot response that is a power
law of the shot's intensity, the mean BSV yield against the mean intensity has the coherent order (<I^n> is
proportional to <I>^n for any intensity law); a difference measures a departure from that picture."""
import glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "rasputnyi2024")

def load(tag):
    d = np.loadtxt(glob.glob(os.path.join(D, tag + "*.csv"))[0], delimiter=",", skiprows=1)
    return d[:, 0], d[:, 1]

def order(x, y):
    X, Y = np.log(x), np.log(y); A = np.vstack([X, np.ones_like(X)]).T
    c, *_ = np.linalg.lstsq(A, Y, rcond=None); r = Y - A @ c
    cov = (r @ r / (len(x) - 2)) * np.linalg.inv(A.T @ A)
    return float(c[0]), float(np.sqrt(cov[0, 0]))

rows = []
for medium, q, fc, fb in (("LN", 4, "fig3a", "fig3e"), ("LN", 5, "fig3b", "fig3f"), ("LN", 6, "fig3c", "fig3g"), ("LN", 7, "fig3d", "fig3h"),
                          ("a-Si", 5, "fig4a", "fig4c"), ("a-Si", 7, "fig4b", "fig4d")):
    xc, yc = load(fc); xb, yb = load(fb)
    lo, hi = max(xc.min(), xb.min()), min(xc.max(), xb.max()); m = (xb >= lo) & (xb <= hi)
    nc, sc = order(xc, yc); nb, sb = order(xb[m], yb[m])
    rows.append({"medium": medium, "harmonic": q, "range_TWcm2": [float(lo), float(hi)], "points_bsv": int(m.sum()),
                 "order_coherent": nc, "order_coherent_se": sc, "order_bsv": nb, "order_bsv_se": sb,
                 "pull": (nb - nc) / float(np.hypot(sc, sb))})
json.dump({"rows": rows}, open(os.path.join(HERE, "rasputnyi2024_orders.json"), "w"), indent=1)
for r in rows:
    print(f"{r['medium']:4s} H{r['harmonic']}: coherent {r['order_coherent']:.2f}+-{r['order_coherent_se']:.2f}, BSV {r['order_bsv']:.2f}+-{r['order_bsv_se']:.2f} over {r['range_TWcm2'][0]:.2f}-{r['range_TWcm2'][1]:.2f} TW/cm2 ({r['points_bsv']} points)")
