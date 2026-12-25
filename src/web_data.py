"""Pack what the web page needs: both area series, season table, one bitmap per usable pass, two maps."""
import csv, zlib
from datetime import date
import matplotlib; matplotlib.use("Agg")
from matplotlib import colors
import matplotlib.image as mi
from features import LAKE
from s1 import *
K, WEB = 6, ROOT / "web"                      # 240 m cells on the page

def coarse(v, how=np.nanmean):
    f = np.full((NY, NX), np.nan, "f4"); f[LAKE] = v; h, w = NY // K * K, NX // K * K
    return np.nanmean(f[:h, :w].reshape(h // K, K, w // K, K), axis=(1, 3))

if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore"); WEB.mkdir(exist_ok=True)
    rd = lambda t: {r["date"]: r for r in csv.DictReader(open(ROOT / f"results/area{t}.csv"))}
    A, C = rd("_a"), rd(""); keep = [d for d in A if float(A[d]["ref_vv"]) <= -17]
    cell = np.isfinite(coarse(np.ones(LAKE.sum(), "f4"))); rows, cols = np.nonzero(cell.any(1))[0], np.nonzero(cell.any(0))[0]
    box = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1); m = cell[box]; idx = np.flatnonzero(m); n = (len(idx) + 7) // 8; out = np.zeros((len(keep) + 1, n), "u1")
    big = np.packbits(m.ravel()); print("map", m.shape, "cells", len(idx), "bytes per date", n, "mask bytes", len(big))
    for i, d in enumerate(keep):
        w = np.unpackbits(np.load(ROOT / f"data/water_a/{d}.npz")["water"])[:LAKE.sum()].astype("f4"); out[i] = np.packbits(coarse(w)[box][m] >= .5)
    raw = np.concatenate([big, out[:-1].ravel()]); W = 2048; H = -(-len(raw) // W); img = np.zeros(W * H, "u1"); img[:len(raw)] = raw
    with rasterio.open(WEB / "maps.png", "w", driver="PNG", width=W, height=H, count=1, dtype="uint8", ZLEVEL=9) as f: f.write(img.reshape(H, W), 1)
    F = np.load(ROOT / "results/frequency_a.npz"); al, ch = coarse(F["all"].astype("f4")), coarse(F["late"].astype("f4") - F["early"].astype("f4"))
    seq = colors.LinearSegmentedColormap.from_list("s", ["#e8e6df", "#9ec5f0", "#2a78d6", "#0d366b"]); div = colors.LinearSegmentedColormap.from_list("d", ["#a8401c", "#eb8a62", "#dcdad3", "#7fb0ea", "#1c5cab"])
    for nm, v, cm, lo, hi in (("frequency", al, seq, 0, 100), ("change", ch, div, -40, 40)):
        rgba = cm(np.clip((np.nan_to_num(v[box]) - lo) / (hi - lo), 0, 1)); rgba[..., 3] = m; mi.imsave(WEB / f"{nm}.png", rgba)
    S = [json.loads((ROOT / f"results/seasons{t}.json").read_text())["years"] for t in ("_a", "")]
    ys = [dict(y=a["year"], ok=a["complete"] and c["complete"], a=a["days_1500"], ar=a["days_1500_range"], c=c["days_1500"], a10=a["days_1000"], c10=c["days_1000"], amin=a["min_km2"], cmin=c["min_km2"], amean=a["mean_km2"]) for a, c in zip(*S) if 2015 <= a["year"] <= 2025]
    js = dict(shape=m.shape, cells=int(len(idx)), mask=len(big), n=n, dates=keep, a=[round(float(A[d]["area_km2"])) for d in keep], c=[round(float(C[d]["area_km2"])) if float(C[d]["unsure_km2"]) <= 1000 else None for d in keep], years=ys)
    (WEB / "data.json").write_text(json.dumps(js, separators=(",", ":")))
    print({p.name: p.stat().st_size for p in WEB.iterdir()}); print(*ys, sep="\n")
