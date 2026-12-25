"""Per-pixel inputs of the classifier. No date, season, position or historical water frequency goes in."""
from scipy import ndimage as nd
from s1 import *
from mask import rc, SOUTH

STACK = ROOT / "data/stack"
LAKE = np.load(ROOT / "data/lake.npz")["lake"]
Q = (2, 10, 25, 50, 75, 90, 98)
DAY = [f"{p}{k}" for p in ("vv", "vh") for k in (3, 9)]
QS = [f"{p}_q{q}" for p in ("vv", "vh") for q in Q]
REL = [f"{p}-q{q}" for p in ("vv", "vh") for q in (2, 50, 98)]
WAT = ["vv-wat", "vh-wat"]
NEAR = [f"{p}_{w}" for w in ("prev", "next") for p in ("vv", "vh")]
WIDE = ["vv21", "vh21"]
MED = ["vv_med5", "vh_med5", "vv-med5", "vh-med5"]
NAMES = DAY + QS + REL + WAT + NEAR + WIDE + MED
SETS = {"A day+pixel": DAY + QS + REL, "B +roughness": DAY + QS + REL + WAT, "C +neighbours": DAY + QS + REL + WAT + NEAR, "D +840 m": DAY + QS + REL + WAT + NEAR + WIDE, "E +5 passes": NAMES}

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
    """(X, usable rows, reference water dB). Neighbouring passes are NaN at the ends of the record."""
    a, w = daily(d); D = dates(); i = D.index(d); n = len(a[0]); none = [np.full(n, np.nan, "f4")] * 2
    z = np.load(STACK / f"{d}.npz"); wide = [smooth(z[p], 21)[LAKE] for p in ("vv", "vh")]
    by = {k: ([daily(D[i + k])[0][m] for m in (0, 2)] if 0 <= i + k < len(D) else none) for k in (-2, -1, 1, 2)}
    near = by[-1] + by[1]; by[0] = [a[0], a[2]]
    med = [np.nanmedian(np.stack([v[m] for v in by.values()]), axis=0).astype("f4") for m in (0, 1)]
    rel = [a[m] - q[o + Q.index(v)] for m, o in ((0, 0), (2, len(Q))) for v in (2, 50, 98)]
    X = np.column_stack(a + list(q) + rel + [a[0] - w[0], a[2] - w[1]] + near + wide + med + [a[0] - med[0], a[2] - med[1]])
    return X, np.isfinite(X[:, :len(DAY)]).all(1), w
