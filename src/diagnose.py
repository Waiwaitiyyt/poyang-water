"""Where do radar and optical disagree? Out-of-fold predictions on training dates only."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
from train import *
SHOW = ("2022-10-13", "2020-12-22", "2022-02-05", "2025-01-20")
def full(a): f = np.full((NY, NX), np.nan, "f4"); f[LAKE] = a; return f
if __name__ == "__main__":
    T = SPLIT["train"]; q = quantiles()
    with ProcessPoolExecutor(6) as ex: D = {d: r[2:4] for d, r in zip(T, ex.map(load, T))}
    m = fit([v[0] for d, v in D.items() if d not in SHOW], [v[1] for d, v in D.items() if d not in SHOW])
    fig, ax = plt.subplots(4, 4, figsize=(26, 27)); V = slice(1250, 2950, 2), slice(250, 2500, 2)
    for i, d in enumerate(SHOW):
        X, use, w = matrix(INFO[d]["s1"], q); y, ok = optical(d); ok &= use; p = m.predict(X)
        z = {b: np.load(ROOT / f"data/s2/{d}.npz")[b].astype("f4")[LAKE] for b in ("B03", "B08", "B11")}; g, n, s = z.values()
        mn, nd_ = (g - s) / (g + s), (g - n) / (g + n); near = nd.uniform_filter(np.nan_to_num(full(y * 1.)), 5)[LAKE]; edge = (near > .02) & (near < .98)
        print(f"\n{d} area err {p[ok].sum()/y[ok].sum()-1:+.3f}  agree {(p==y)[ok].mean():.3f}; away from optical shoreline (>80 m): agree {(p==y)[ok&~edge].mean():.3f}, share of pixels {(~edge[ok]).mean():.2f}")
        for t, k in (("optical only", ok & y & ~p), ("radar only", ok & ~y & p), ("both water", ok & y & p), ("both dry", ok & ~y & ~p)):
            print(f"  {t:13s} km2 {k.sum()*RES**2/1e6:7.0f} edge {edge[k].mean():.2f} | MNDWI q25/50/75 {np.nanpercentile(mn[k],[25,50,75]).round(2)} NDWI {np.nanpercentile(nd_[k],[25,50,75]).round(2)} SWIR {np.nanmedian(s[k]):.3f} NIR {np.nanmedian(n[k]):.3f} VV {np.nanmedian(X[k,0]):.1f} VH {np.nanmedian(X[k,2]):.1f}")
        rgb = np.dstack([full(z[b]) for b in ("B11", "B08", "B03")]); ax[i, 0].imshow(np.clip(rgb[V] * 3.5, 0, 1)); ax[i, 0].set_title(f"{d} SWIR/NIR/G")
        ax[i, 1].imshow(full(nd_)[V], cmap="RdBu", vmin=-.5, vmax=.5); ax[i, 1].set_title("NDWI"); ax[i, 2].imshow(full(X[:, 0])[V], cmap="gray", vmin=-25, vmax=-6); ax[i, 2].set_title("VV")
        e = full(np.where(ok, p * 1 + y * 2, np.nan)); ax[i, 3].imshow(e[V], cmap=matplotlib.colors.ListedColormap(["tan", "red", "orange", "navy"]), vmin=0, vmax=3, interpolation="nearest"); ax[i, 3].set_title("red radar only / orange optical only")
    for a in ax.flat: a.axis("off")
    plt.tight_layout(); plt.savefig(ROOT / "data/diagnose.png", dpi=45)
