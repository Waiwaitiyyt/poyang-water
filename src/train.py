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

def load(d):
    q = quantiles(); X, use, w = matrix(INFO[d]["s1"], q); y, ok = optical(d); ok &= use
    i = np.random.default_rng(int(d.replace("-", ""))).permutation(np.flatnonzero(ok))
    return X[ok].astype("f4"), y[ok], X[i[:60_000]], y[i[:60_000]], w

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    T = SPLIT["train"]
    with ProcessPoolExecutor(6) as ex: D = dict(zip(T, ex.map(load, T)))
    fold = {d: i % 10 for i, d in enumerate(T)}; res = {}
    for k, names in list(SETS.items())[2:]:
        c = [NAMES.index(n) for n in names]; res[k] = {}
        for f in range(10):
            m = fit([D[e][2][:, c] for e in T if fold[e] != f], [D[e][3] for e in T if fold[e] != f])
            for d in T:
                if fold[d] == f: res[k][d] = score(m.predict(D[d][0][:, c]), D[d][1])
        v = np.array(list(res[k].values())); o = np.array([res[k][d] for d in SPLIT["train_v1"]])
        print(f"{k:14s} all: agreement {np.median(v[:,0]):.4f} |err| {np.median(abs(v[:,1])):.4f} max {abs(v[:,1]).max():.3f} | clear 14: {np.median(o[:,0]):.4f} {np.median(abs(o[:,1])):.4f} max {abs(o[:,1]).max():.3f}", flush=True)
    best = min(res, key=lambda k: np.median(np.abs(np.array(list(res[k].values()))[:, 1]))); print("best:", best)
    for d in T: print(d, INFO[d]["s1"], INFO[d]["clear"], np.round(D[d][4], 1), "optical share", round(float(D[d][1].mean()), 3), res[best][d])
    (ROOT / "results/cv.json").write_text(json.dumps(res, indent=0))
    c = [NAMES.index(n) for n in SETS[best]]
    pickle.dump((fit([D[d][2][:, c] for d in T], [D[d][3] for d in T]), c), open(ROOT / "data/model.pkl", "wb"))
