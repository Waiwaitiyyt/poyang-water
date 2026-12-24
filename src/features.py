"""Per-pixel inputs of the classifier. No date, season, position or historical water frequency goes in."""
from scipy import ndimage as nd
from s1 import *
from mask import rc, SOUTH

STACK = ROOT / "data/stack"
LAKE = np.load(ROOT / "data/lake.npz")["lake"]
Q = (2, 10, 25, 50, 75, 90, 98)
NAMES = [f"{p}{k}" for p in ("vv", "vh") for k in (3, 9)] + ["wat_vv", "wat_vh"] + [f"{p}_q{q}" for p in ("vv", "vh") for q in Q]

def reference_water():
    """Permanent water behind dikes, south of the study mask: tells how rough water looks on the day."""
    j = np.load(ROOT / "data/jrc.npz")["occurrence"]; w = (j >= 98) & (j <= 100)
    w[:int(rc(116.3, SOUTH)[0]) + 5] = False
    return nd.binary_erosion(w, iterations=3) & ~LAKE

def dates(): return sorted(f.stem for f in STACK.glob("20*.npz"))

def smooth(db, k):
    lin = np.where(db == -32768, np.nan, 10 ** (db / 1000.0)).astype("f4"); ok = np.isfinite(lin)
    s = nd.uniform_filter(np.where(ok, lin, 0), k) / np.maximum(nd.uniform_filter(ok.astype("f4"), k), 1e-6)
    s[~ok] = np.nan
    return (10 * np.log10(np.maximum(s, 1e-6))).astype("f4")

_ref = None
def daily(d):
    global _ref
    if _ref is None: _ref = reference_water()
    z = np.load(STACK / f"{d}.npz"); r = {p: z[p] for p in ("vv", "vh")}
    s = {(p, k): smooth(r[p], k) for p in r for k in (3, 9)}
    wat = [float(np.nanmedian(s[p, 3][_ref])) for p in ("vv", "vh")]
    return [s[p, k][LAKE] for p in ("vv", "vh") for k in (3, 9)], wat

def quantiles():
    f = ROOT / "data/quantiles.npy"
    if f.exists(): return np.load(f)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(8) as ex: r = list(ex.map(_two, dates()))
    out = [np.nanpercentile(np.stack([x[i] for x in r]).astype("f4"), Q, axis=0).astype("f4") for i in (0, 1)]
    out = np.concatenate(out); np.save(f, out); return out

def _two(d): a, _ = daily(d); return a[0].astype("f2"), a[2].astype("f2")

def matrix(d, q):
    a, w = daily(d); n = len(a[0])
    return np.column_stack(a + [np.full(n, v, "f4") for v in w] + list(q))
