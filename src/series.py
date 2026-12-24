"""Water map and area for every pass. usage: series.py <worker> <n>  |  series.py merge"""
import csv, pickle, sys
from features import *
OUT = ROOT / "data/water"

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "merge":
        rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("*.json"))]
        with open(ROOT / "results/area.csv", "w", newline="") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
        print(len(rows), "dates"); sys.exit()
    i, n = map(int, sys.argv[1:]); q = quantiles(); m = pickle.load(open(ROOT / "data/model.pkl", "rb"))
    for d in dates()[i::n]:
        X = matrix(d, q); ok = np.isfinite(X).all(1); p = np.zeros(len(X), "f4"); p[ok] = m.predict_proba(X[ok])[:, 1]; w = p > .5
        np.savez_compressed(OUT / f"{d}.npz", water=np.packbits(w), valid=np.packbits(ok))
        (OUT / f"{d}.json").write_text(json.dumps(dict(date=d, area_km2=round(float(w.sum() * RES**2 / 1e6), 1), unsure_km2=round(float(((p > .2) & (p < .8)).sum() * RES**2 / 1e6), 1),
            missing=round(float(1 - ok.mean()), 5), ref_vv=round(float(X[0, 4]), 2), ref_vh=round(float(X[0, 5]), 2))))
        print(d, int(w.sum() * RES**2 / 1e6), flush=True)
