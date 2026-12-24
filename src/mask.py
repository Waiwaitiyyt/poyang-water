"""Lake mask: the JRC 1984-2020 maximum water extent, cut off from rivers and from the Yangtze."""
from scipy import ndimage as nd
from rasterio.warp import transform as tf
from s1 import *

HUKOU = ((152, 1000), (128, 1195))              # (row, col) of a line across the outlet; north of it is Yangtze
SOUTH = 28.63                                   # south of this latitude the bays (Junshan, Qinglan) sit behind dikes
SEED = (116.20, 29.10)                          # open water in the central lake
OPEN = 5                                        # opening radius in pixels (200 m): breaks river channels

def rc(lon, lat):
    x, y = tf("EPSG:4326", f"EPSG:{EPSG}", [lon], [lat]); return (Y1 - y[0]) / RES, (x[0] - X0) / RES

def disk(r): y, x = np.ogrid[-r:r + 1, -r:r + 1]; return x * x + y * y <= r * r

def build():
    j = np.load(ROOT / "data/jrc.npz"); w = (j["extent"] == 1) & (j["occurrence"] >= 5) & (j["occurrence"] <= 100)
    (r0, c0), (r1, c1) = HUKOU; R, C = np.mgrid[:NY, :NX]
    w &= R > r0 + (C - c0) * (r1 - r0) / (c1 - c0)
    w &= R < rc(116.3, SOUTH)[0]
    w = nd.binary_fill_holes(w) & nd.binary_closing(w, disk(3))
    core = nd.binary_opening(w, disk(OPEN)); lab, n = nd.label(core, np.ones((3, 3)))
    r, c = map(int, rc(*SEED)); keep = lab == lab[r, c]; assert lab[r, c] > 0
    keep = nd.binary_dilation(keep, disk(OPEN)) & w
    size = np.bincount(lab.ravel()) * RES**2 / 1e6
    print("lake mask km2", keep.sum() * RES**2 / 1e6, "| next pieces km2", np.sort(size[1:])[::-1][:8].round(0))
    return keep, lab

if __name__ == "__main__":
    keep, lab = build(); np.savez_compressed(ROOT / "data/lake.npz", lake=keep)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    j = np.load(ROOT / "data/jrc.npz")["extent"] == 1
    plt.figure(figsize=(8, 11.5)); plt.imshow((j.astype(int) + keep * 1)[::3, ::3], cmap="Blues", extent=(0, NX, NY, 0)); plt.plot([h[1] for h in HUKOU], [h[0] for h in HUKOU], "r")
    plt.tight_layout(); plt.savefig(ROOT / "data/mask.png", dpi=80)
