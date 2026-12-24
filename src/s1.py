"""Read Sentinel-1 RTC passes onto the fixed study grid."""
import json, os, time, urllib.request as u
from pathlib import Path
import numpy as np, rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds

ROOT = Path(__file__).resolve().parents[1]
BBOX, RES, EPSG, ORBIT = (115.75, 28.35, 116.85, 29.80), 40, 32650, 40
_b = transform_bounds("EPSG:4326", f"EPSG:{EPSG}", *BBOX)
X0, Y1 = np.floor(_b[0] / RES) * RES, np.ceil(_b[3] / RES) * RES
NX, NY = int(np.ceil((_b[2] - X0) / RES)), int(np.ceil((Y1 - _b[1]) / RES))
TRANSFORM = from_origin(X0, Y1, RES, RES)
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="6", GDAL_HTTP_RETRY_DELAY="4",
                  CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff", GDAL_HTTP_TIMEOUT="120")
_tok = {}

def token(coll):
    t, s = _tok.get(coll, (0, ""))
    if time.time() - t > 1200:
        s = json.load(u.urlopen(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{coll}", timeout=60))["token"]
        _tok[coll] = (time.time(), s)
    return s

def passes():
    """{date: [scene, ...]} for the study orbit, full coverage only."""
    d = {}
    for s in json.loads((ROOT / "data/scenes.json").read_text()):
        if s["orbit"] == ORBIT and s["dir"] == "ascending": d.setdefault(s["t"][:10], []).append(s)
    return {k: v for k, v in d.items() if sum(s["cover"] for s in v) > .98}

def read(scenes, pol):
    """Linear gamma0 on the grid, NaN where there is no data.

    Uses the 40 m overview stored in each file (checked: equals the 4x4 mean of the 10 m intensity,
    median ratio 1.0025), then shifts it onto the common grid with bilinear interpolation.
    """
    out = np.full((NY, NX), np.nan, "f4")
    for s in scenes:
        with rasterio.open(f"/vsicurl/{s[pol]}?{token('sentinel-1-rtc')}", overview_level=1) as src:
            src_a, tr, crs = src.read(1), src.transform, src.crs
        src_a[~(src_a > 0)] = np.nan
        a = np.full((NY, NX), np.nan, "f4")
        reproject(src_a, a, src_transform=tr, src_crs=crs, src_nodata=np.nan, dst_transform=TRANSFORM,
                  dst_crs=f"EPSG:{EPSG}", dst_nodata=np.nan, resampling=Resampling.bilinear)
        out = np.where(np.isnan(out), a, out)
    return out
