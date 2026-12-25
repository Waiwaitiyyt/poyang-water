"""Water map and area for every pass. usage: series.py <worker> <n>  |  series.py merge"""
import csv, pickle, sys
from features import *
TAG = os.environ.get("MODEL", "")   # "" = classifier C, "_a" = classifier A without neighbouring passes
OUT = ROOT / f"data/water{TAG}"

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "merge":
        rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("*.json"))]
        with open(ROOT / f"results/area{TAG}.csv", "w", newline="") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
        print(len(rows), "dates"); sys.exit()
    i, n = map(int, sys.argv[1:]); q = quantiles(); m, c = pickle.load(open(ROOT / f"data/model{TAG}.pkl", "rb"))
    for d in dates()[i::n]:
        X, ok, wat = matrix(d, q); p = np.zeros(len(X), "f4"); p[ok] = m.predict_proba(X[ok][:, c])[:, 1]; w = p > .5
        np.savez_compressed(OUT / f"{d}.npz", water=np.packbits(w), valid=np.packbits(ok))
        (OUT / f"{d}.json").write_text(json.dumps(dict(date=d, area_km2=round(float(w.sum() * RES**2 / 1e6), 1), unsure_km2=round(float(((p > .2) & (p < .8)).sum() * RES**2 / 1e6), 1),
            missing=round(float(1 - ok.mean()), 5), ref_vv=round(wat[0], 2), ref_vh=round(wat[1], 2))))
        print(d, int(w.sum() * RES**2 / 1e6), flush=True)
