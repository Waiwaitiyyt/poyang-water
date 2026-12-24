"""Sentinel-2 green / NIR / SWIR reflectance and scene class on the study grid, for the clear dates."""
import sys
from concurrent.futures import ThreadPoolExecutor
from s1 import *
PILOT = ("2018-03-28", "2020-10-13", "2022-10-13", "2025-01-20")   # used to choose the method, never to validate it
SHAPE = dict(B03=2, B08=2, B11=1, SCL=1)                            # overview factor exponent -> about 40 m

def band(item, b):
    a = item["assets"][b]
    with rasterio.open(f"/vsicurl/{a['href']}?{token('sentinel-2-l2a')}") as f:
        k = 2 ** SHAPE[b]; n = b == "SCL"
        x = f.read(1, out_shape=(f.height // k, f.width // k), resampling=Resampling.nearest if n else Resampling.average).astype("f4")
        t = f.transform * f.transform.scale(f.width / x.shape[1], f.height / x.shape[0]); crs = f.crs
    if not n:
        off = 1000 if float(item["properties"].get("s2:processing_baseline", 0)) >= 4 else 0
        x = np.where(x == 0, np.nan, (x - off) / 1e4)
    else: x[x == 0] = np.nan
    d = np.full((NY, NX), np.nan, "f4")
    reproject(x, d, src_transform=t, src_crs=crs, src_nodata=np.nan, dst_transform=TRANSFORM, dst_crs=f"EPSG:{EPSG}", dst_nodata=np.nan,
              resampling=Resampling.nearest if n else Resampling.bilinear)
    return d

def main():
    sp = json.loads((ROOT / "data/split.json").read_text()) if (ROOT / "data/split.json").exists() else {}
    dates = {d: v for d, v in json.loads((ROOT / "data/s2_dates.json").read_text()).items() if v["clear"] >= .95 or d in sp.get("train", [])}
    (ROOT / "data/s2").mkdir(exist_ok=True); token("sentinel-2-l2a")
    def one(d):
        f = ROOT / f"data/s2/{d}.npz"
        if f.exists(): return
        out = {}
        for i in dates[d]["items"].values():
            it = json.load(u.urlopen(f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a/items/{i}", timeout=60))
            for b in SHAPE:
                x = band(it, b); out[b] = np.where(np.isnan(out[b]), x, out[b]) if b in out else x
        np.savez_compressed(f, **{b: a.astype("f2") for b, a in out.items()}); print(d, flush=True)
    order = [d for d in PILOT if d in dates] + [d for d in dates if d not in PILOT]
    with ThreadPoolExecutor(6) as ex: list(ex.map(one, order))
if __name__ == "__main__": main()
