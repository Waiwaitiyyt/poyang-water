"""Acceptance checks V1-V3 of DESIGN.md on the 20 held-out dates."""
import pickle
from train import *

if __name__ == "__main__":
    q = quantiles(); m = pickle.load(open(ROOT / "data/model.pkl", "rb")); rows = []
    for d in SPLIT["validate"]:
        X = matrix(INFO[d]["s1"], q); y, ok = optical(d); ok &= np.isfinite(X).all(1); p = m.predict(X[ok]); a, e = score(p, y[ok])
        rows.append(dict(s2=d, s1=INFO[d]["s1"], agreement=a, area_err=e, optical_km2=round(float(y[ok].sum() * RES**2 / 1e6), 1), radar_km2=round(float(p.sum() * RES**2 / 1e6), 1), ref_vv=round(float(X[0, 4]), 2)))
        print(rows[-1], flush=True)
    A, E, O = (np.array([r[k] for r in rows]) for k in ("agreement", "area_err", "optical_km2")); wet = O > np.median(O)
    v = dict(V1=dict(median_agreement=round(float(np.median(A)), 4), passed=bool(np.median(A) >= .95)),
             V2=dict(median_abs=round(float(np.median(abs(E))), 4), max_abs=round(float(abs(E).max()), 4), passed=bool(np.median(abs(E)) <= .05 and abs(E).max() <= .15)),
             V3=dict(dry_mean=round(float(E[~wet].mean()), 4), wet_mean=round(float(E[wet].mean()), 4), passed=bool(abs(E[~wet].mean() - E[wet].mean()) <= .05)))
    print(json.dumps(v, indent=1)); (ROOT / "results/validation.json").write_text(json.dumps(dict(checks=v, dates=rows), indent=1))
