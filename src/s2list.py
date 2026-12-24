"""Sentinel-2 dates within one day of a radar pass, with the clear fraction over the lake (SCL, 160 m)."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from s1 import *
from inventory import post, API
BAD = (0, 1, 3, 8, 9, 10)   # nodata, saturated, cloud shadow, cloud medium/high, cirrus

def scl(item):
    with rasterio.open(f"/vsicurl/{item['assets']['SCL']['href']}?{token('sentinel-2-l2a')}") as f:
        k = 2; a = f.read(1, out_shape=(f.height // 8, f.width // 8), resampling=Resampling.nearest)
        t = f.transform * f.transform.scale(f.width / a.shape[1], f.height / a.shape[0])
        d = np.zeros((NY // 4, NX // 4), "u1")
        reproject(a, d, src_transform=t, src_crs=f.crs, src_nodata=0, dst_transform=from_origin(X0, Y1, RES * 4, RES * 4), dst_crs=f"EPSG:{EPSG}", dst_nodata=0, resampling=Resampling.nearest)
    return d

def main():
    days = [np.datetime64(d) for d in passes()]; items = []
    for y in range(2015, 2027):
        body = dict(collections=["sentinel-2-l2a"], bbox=list(BBOX), limit=250, datetime=f"{y}-01-01T00:00:00Z/{y}-12-31T23:59:59Z", query={"eo:cloud_cover": {"lt": 40}})
        while True:
            d = post(API, body); items += d["features"]; n = [l for l in d.get("links", []) if l["rel"] == "next"]
            if not n: break
            body = n[0].get("body") or body
    g = defaultdict(dict)
    for f in items:
        dt = f["properties"]["datetime"][:10]
        if min(abs((np.datetime64(dt) - k).astype(int)) for k in days) <= 1:
            key = f["properties"]["s2:mgrs_tile"]; old = g[dt].get(key)
            if old is None or f["properties"].get("s2:processing_baseline", "0") > old["properties"].get("s2:processing_baseline", "0"): g[dt][key] = f
    print(len(items), "items;", len(g), "dates near a pass", flush=True)
    lake = np.load(ROOT / "data/lake.npz")["lake"][::4, ::4][:NY // 4, :NX // 4]
    def one(kv):
        dt, fs = kv; m = np.zeros((NY // 4, NX // 4), "u1")
        try:
            for f in fs.values(): a = scl(f); m = np.where(m == 0, a, m)
        except Exception as e: return dt, None, repr(e)[:80]
        k = min(days, key=lambda q: abs((np.datetime64(dt) - q).astype(int)))
        return dt, dict(s1=str(k), clear=round(float(1 - np.isin(m, BAD)[lake].mean()), 4), wet=round(float((m == 6)[lake].mean()), 3), items={t: f["id"] for t, f in fs.items()}), None
    token("sentinel-2-l2a")
    with ThreadPoolExecutor(8) as ex: r = list(ex.map(one, sorted(g.items())))
    out = {d: v for d, v, e in r if v}; print("errors", [(d, e) for d, v, e in r if e][:5])
    (ROOT / "data/s2_dates.json").write_text(json.dumps(out, indent=0))
    for d, v in out.items():
        if v["clear"] >= .95: print(d, v["s1"], v["clear"], v["wet"], len(v["items"]))
if __name__ == "__main__": main()
