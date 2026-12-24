"""Leave-one-date-out comparison on the training dates, then the final model. Validation dates are not read here."""
import pickle, sys
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from features import *
BAD = (0, 1, 3, 8, 9, 10)
SPLIT = json.loads((ROOT / "data/split.json").read_text()); INFO = json.loads((ROOT / "data/s2_dates.json").read_text())

def optical(d):
    z = np.load(ROOT / f"data/s2/{d}.npz"); g, s, c = (z[b].astype("f4")[LAKE] for b in ("B03", "B11", "SCL"))
    m = (g - s) / (g + s); return m > 0, np.isfinite(m) & np.isfinite(c) & ~np.isin(c, BAD)

def score(p, y): return round(float((p == y).mean()), 4), round(float(p.sum() / y.sum() - 1), 4)

def fit(X, Y): return HGB(max_iter=250, learning_rate=.08, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1., early_stopping=False, random_state=0).fit(np.concatenate(X), np.concatenate(Y))

if __name__ == "__main__":
    q = quantiles(); rng = np.random.default_rng(0); D = {}
    print("dates in stack", len(dates()), "| reference water km2", reference_water().sum() * RES**2 / 1e6, flush=True)
    for d in SPLIT["train"]:
        X = matrix(INFO[d]["s1"], q); y, ok = optical(d); ok &= np.isfinite(X).all(1); i = rng.permutation(np.flatnonzero(ok))[:150_000]
        D[d] = X[ok], y[ok], X[i], y[i]; print(d, INFO[d]["s1"], "water ref dB", X[0, 4:6].round(1), "clear km2", round(ok.sum() * RES**2 / 1e6), "optical km2", round(y[ok].sum() * RES**2 / 1e6), flush=True)
    sets = {"day only": [0, 1, 2, 3], "day+rough": [0, 1, 2, 3, 4, 5], "all": list(range(len(NAMES)))}; res = {k: [] for k in sets}; res["SUM<-19.5"] = []
    for d in D:
        X, y = D[d][:2]; row = [score((X[:, 0] + X[:, 2]) / 2 < -19.5, y)]; res["SUM<-19.5"].append(row[0])
        for k, c in sets.items():
            m = fit([D[e][2][:, c] for e in D if e != d], [D[e][3] for e in D if e != d]); row.append(score(m.predict(X[:, c]), y)); res[k].append(row[-1])
        print(d, row, flush=True)
    for k, v in res.items(): v = np.array(v); print(f"{k:10s} median agreement {np.median(v[:,0]):.4f}  median |area err| {np.median(abs(v[:,1])):.4f}  max {abs(v[:,1]).max():.4f}")
    (ROOT / "results/cv.json").write_text(json.dumps(res)); 
    m = fit([v[2] for v in D.values()], [v[3] for v in D.values()]); pickle.dump(m, open(ROOT / "data/model.pkl", "wb"))
