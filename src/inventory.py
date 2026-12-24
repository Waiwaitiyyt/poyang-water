"""List every Sentinel-1 RTC scene that touches the study box (Planetary Computer STAC)."""
import json, sys, time, urllib.request as u
from pathlib import Path
from shapely.geometry import shape, box

ROOT = Path(__file__).resolve().parents[1]
BBOX = [115.75, 28.35, 116.85, 29.80]
API = "https://planetarycomputer.microsoft.com/api/stac/v1/search"

def post(url, body, tries=5):
    for k in range(tries):
        try:
            r = u.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            return json.load(u.urlopen(r, timeout=90))
        except Exception:
            if k == tries - 1: raise
            time.sleep(5 * (k + 1))

def main():
    aoi, out = box(*BBOX), []
    for y in range(2014, 2027):
        body = dict(collections=["sentinel-1-rtc"], bbox=BBOX, limit=250, datetime=f"{y}-01-01T00:00:00Z/{y}-12-31T23:59:59Z")
        while True:
            d = post(API, body)
            for f in d["features"]:
                p = f["properties"]
                out.append(dict(id=f["id"], t=p["datetime"], sat=p["platform"], orbit=p["sat:relative_orbit"], dir=p["sat:orbit_state"],
                    epsg=p.get("proj:epsg") or p.get("proj:code"), cover=round(shape(f["geometry"]).intersection(aoi).area / aoi.area, 4),
                    vv=f["assets"].get("vv", {}).get("href"), vh=f["assets"].get("vh", {}).get("href")))
            nxt = [l for l in d.get("links", []) if l["rel"] == "next"]
            if not nxt: break
            body = nxt[0].get("body") or body
    out = sorted({o["id"]: o for o in out}.values(), key=lambda o: o["t"])
    (ROOT / "data/scenes.json").write_text(json.dumps(out, indent=0))
    print(len(out), "scenes")

if __name__ == "__main__":
    main()
