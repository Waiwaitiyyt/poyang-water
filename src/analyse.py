"""Low-water season metrics as defined in DESIGN.md, and inundation-frequency maps."""
import csv
from datetime import date, timedelta
from scipy.stats import kendalltau, theilslopes
from features import LAKE
from s1 import *
THR, GAP = (1000, 1500, 2000), 36

TAG = os.environ.get("MODEL", "")          # "" = classifier C, "_a" = classifier A (no neighbouring passes)
WIND, UNSURE = -17., 1000.                 # screening rules of DESIGN.md, set after the first area series

def table(screen=True):
    """[(date, km2)] after screening: windy passes out of both series, very unsure passes out of C."""
    r = list(csv.DictReader(open(ROOT / f"results/area{TAG}.csv")))
    ok = [not screen or (float(x["ref_vv"]) <= WIND and (TAG == "_a" or float(x["unsure_km2"]) <= UNSURE)) for x in r]
    print(f"classifier {TAG or 'C'}: {len(r)} passes, {ok.count(False)} screened out")
    return [(date.fromisoformat(x["date"]), float(x["area_km2"])) for x, k in zip(r, ok) if k]

def year(t, a, y):
    """Metrics of hydrological year y (1 Jul y to 30 Jun y+1); None where the record does not cover it."""
    d0, d1 = date(y, 7, 1).toordinal(), date(y + 1, 6, 30).toordinal(); x = np.array([k.toordinal() for k in t]); D = np.arange(d0, d1 + 1)
    inside = np.r_[d0, x[(x > d0) & (x < d1)], d1]; before, after = x[x <= d0], x[x >= d1]
    full = len(before) and len(after); edges = np.r_[before[-1:] , x[(x > d0) & (x < d1)], after[:1]]
    gap = int(np.diff(edges if full else inside).max()); s = np.interp(D, x, a, left=np.nan, right=np.nan); k = (x >= d0) & (x <= d1)
    r = dict(year=y, passes=int(k.sum()), max_gap=gap, complete=bool(full and gap <= GAP))
    if not k.any(): return r
    j = np.flatnonzero(k); i = j[np.argmin(a[j])]; h = j[np.argmax(a[j])]
    r |= dict(min_km2=float(a[i]), min_date=str(t[i]), max_km2=float(a[h]), max_date=str(t[h]), mean_km2=round(float(np.nanmean(s)), 1))
    for T in THR:
        b = s < T; run = next((m for m in range(len(D) - 29) if b[m:m + 30].all()), None)
        r[f"days_{T}"] = int(b.sum()); r[f"onset_{T}"] = None if run is None else str(date.fromordinal(int(D[run]))); r[f"onset_doy_{T}"] = None if run is None else int(run)
    return r

def trend(rows, key):
    v = [(r["year"], r[key]) for r in rows if r["complete"] and r.get(key) is not None]
    if len(v) < 5: return None
    y, z = map(np.array, zip(*v)); sl, _, lo, hi = theilslopes(z, y); return dict(n=len(v), slope_per_year=round(float(sl), 2), ci95=[round(float(lo), 2), round(float(hi), 2)], p=round(float(kendalltau(y, z).pvalue), 3))

def freq(ds):
    """Inundation frequency: mean within each calendar month first, so uneven sampling does not tilt it."""
    m = {}
    for d in ds: m.setdefault(d.month, []).append(d)
    out = np.zeros(LAKE.sum(), "f4")
    for v in m.values(): out += np.mean([np.unpackbits(np.load(ROOT / f"data/water{TAG}/{d}.npz")["water"])[:len(out)] for d in v], axis=0)
    return out / len(m), len(m)

def main():
    tb = table(); t = [r[0] for r in tb]; a = np.array([r[1] for r in tb])
    v = json.loads((ROOT / f"results/validation{TAG}.json").read_text()); e = np.array([r["area_err"] for r in (v if TAG else v["dates"])]); lo, hi = np.quantile(e, [.1, .9])
    out = dict(passes=len(t), first=str(t[0]), last=str(t[-1]), err_q10=round(float(lo), 4), err_q90=round(float(hi), 4), years=[], trends={})
    for y in range(2014, 2027):
        r = year(t, a, y)
        if r.get("days_1000") is not None:
            alt = [year(t, a / (1 + q), y) for q in (lo, hi)]
            for T in THR: r[f"days_{T}_range"] = sorted(q[f"days_{T}"] for q in alt); r[f"onset_{T}_range"] = sorted(str(q[f"onset_{T}"]) for q in alt)
        out["years"].append(r)
    for k in ["min_km2", "max_km2", "mean_km2"] + [f"{p}_{T}" for p in ("days", "onset_doy") for T in THR]: out["trends"][k] = trend(out["years"], k)
    (ROOT / f"results/seasons{TAG}.json").write_text(json.dumps(out, indent=1))
    for r in out["years"]:
        if "min_km2" in r: print(r["year"], "OK " if r["complete"] else "gap", r["max_gap"], "| min", r["min_km2"], r["min_date"], "max", r["max_km2"], "mean", r["mean_km2"], "|", *[f"<{T}: {r[f'days_{T}']}d {r[f'days_{T}_range']} from {r[f'onset_{T}']}" for T in THR])
    for k, v in out["trends"].items(): print(k, v)
    P = {"all": t, "early": [d for d in t if date(2015, 7, 1) <= d < date(2020, 7, 1)], "late": [d for d in t if date(2021, 7, 1) <= d < date(2026, 7, 1)], "y2022": [d for d in t if date(2022, 7, 1) <= d < date(2023, 7, 1)]}
    m = {}
    for k, v in P.items(): m[k], n = freq(v); print(k, len(v), "passes", n, "months")
    np.savez_compressed(ROOT / f"results/frequency{TAG}.npz", **{k: np.round(v * 100).astype("u1") for k, v in m.items()})
    d = m["late"] - m["early"]; px = RES**2 / 1e6
    print("late-early mean change", round(float(d.mean()), 4), "| km2 wetter by >20 pts", round((d > .2).sum() * px), "| drier by >20 pts", round((d < -.2).sum() * px))
if __name__ == "__main__": main()
