"""Second classifier without neighbouring passes (feature set A), trained on the same dates and samples."""
from concurrent.futures import ProcessPoolExecutor
from train import *
def small(d): r = load(d); return r[2], r[3]
if __name__ == "__main__":
    T = SPLIT["train"]; quantiles(); c = [NAMES.index(n) for n in SETS["A day+pixel"]]
    with ProcessPoolExecutor(6) as ex: D = list(ex.map(small, T))
    m = fit([x[:, c] for x, _ in D], [y for _, y in D]); pickle.dump((m, c), open(ROOT / "data/model_a.pkl", "wb"))
    e = []
    for d in SPLIT["validate"]:
        X, use, w = matrix(INFO[d]["s1"], quantiles()); y, ok = optical(d); ok &= use; e.append((d, *score(m.predict(X[ok][:, c]), y[ok]))); print(e[-1], flush=True)
    E = np.array([v[1:] for v in e]); print("median agreement", np.median(E[:, 0]), "median |err|", np.median(abs(E[:, 1])), "max", abs(E[:, 1]).max(), "q10/q90", np.quantile(E[:, 1], [.1, .9]).round(4))
    (ROOT / "results/validation_a.json").write_text(json.dumps([dict(s2=a, agreement=b, area_err=f) for a, b, f in e], indent=0))
