"""Compare the area series with published Xingzi stage dates and connected-water areas (sources in RESULTS.md)."""
import csv
from datetime import date
from s1 import *
STAGE12 = ["2016-09-19", "2022-08-06", "2023-07-20", "2024-09-10", "2025-08-08"]          # falling through 12 m
OFFICIAL = {"2016-11-03": (924, 10.6), "2023-08-15": (1510, 12.15), "2024-09-16": (683, 9.98), "2026-02-28": (329, 8.23)}  # km2, m

def series(tag):
    r = [x for x in csv.DictReader(open(ROOT / f"results/area{tag}.csv")) if float(x["ref_vv"]) <= -17 and (tag or float(x["unsure_km2"]) <= 1000)]
    return np.array([date.fromisoformat(x["date"]).toordinal() for x in r]), np.array([float(x["area_km2"]) for x in r])

def at(s, d):
    t, a = s; o = date.fromisoformat(d).toordinal(); i = np.searchsorted(t, o); i0 = i if t[i] == o else i - 1
    return dict(km2=round(float(np.interp(o, t, a))), before=int(o - t[i0]), after=int(t[i] - o))

if __name__ == "__main__":
    S = {k: series(t) for k, t in (("A", "_a"), ("C", ""))}
    out = dict(stage12={d: {k: at(s, d) for k, s in S.items()} for d in STAGE12}, official={d: dict(km2=v[0], stage_m=v[1], **{k: at(s, d) for k, s in S.items()}) for d, v in OFFICIAL.items()})
    (ROOT / "results/external.json").write_text(json.dumps(out, indent=1))
    for g, v in out.items():
        for d, x in v.items(): print(g, d, x)
