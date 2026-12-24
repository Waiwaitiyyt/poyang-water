"""JRC Global Surface Water (1984-2020) on the study grid: maximum extent and occurrence."""
from s1 import *
def main():
    q = dict(collections=["jrc-gsw"], bbox=list(BBOX), limit=10)
    r = u.Request("https://planetarycomputer.microsoft.com/api/stac/v1/search", json.dumps(q).encode(), {"Content-Type": "application/json"})
    out = {}
    for f in json.load(u.urlopen(r, timeout=60))["features"]:
        for k, rs in (("extent", Resampling.mode), ("occurrence", Resampling.average), ("seasonality", Resampling.mode)):
            with rasterio.open(f"/vsicurl/{f['assets'][k]['href']}?{token('jrc-gsw')}") as src:
                w = src.window(*BBOX).round_offsets().round_lengths()
                a = src.read(1, window=w, boundless=True, fill_value=255); d = np.full((NY, NX), 255, "u1")
                reproject(a, d, src_transform=src.window_transform(w), src_crs=src.crs, src_nodata=255, dst_transform=TRANSFORM,
                          dst_crs=f"EPSG:{EPSG}", dst_nodata=255, resampling=rs)
            out[k] = np.where(out[k] == 255, d, out[k]) if k in out else d
        print(f["id"], flush=True)
    np.savez_compressed(ROOT / "data/jrc.npz", **out)
    print({k: np.unique(v)[[0, -2, -1]].tolist() for k, v in out.items()}, "max extent km2 in box", (out["extent"] == 1).sum() * RES**2 / 1e6)
if __name__ == "__main__": main()
