import sys, time, numpy as np
from s1 import *
P = passes(); D = sys.argv[1:]
print(NX, NY)
for d in D:
    k = min(P, key=lambda x: abs(np.datetime64(x) - np.datetime64(d))); t = time.time()
    r = {p: read(P[k], p) for p in ("vv", "vh")}
    (ROOT / "data/stack").mkdir(exist_ok=True); np.savez_compressed(ROOT / f"data/stack/pilot_{k}.npz", **r)
    print(k, len(P[k]), "scenes", f"{time.time()-t:.0f}s", {p: (round(float(np.isnan(a).mean()), 4), np.round(10*np.log10(np.nanpercentile(a, [2, 10, 25, 50, 75, 90])), 1).tolist()) for p, a in r.items()}, flush=True)
