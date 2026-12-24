"""Fetch every pass of the study orbit as int16 centi-dB. usage: fetch.py <worker> <n_workers>"""
import sys
from s1 import *
def main():
    i, n = map(int, sys.argv[1:]); P = passes(); out = ROOT / "data/stack"; out.mkdir(exist_ok=True)
    for d in sorted(P)[i::n]:
        f = out / f"{d}.npz"
        if f.exists(): continue
        for k in range(4):
            try: r = {p: read(P[d], p) for p in ("vv", "vh")}; break
            except Exception as e: print(d, "retry", repr(e)[:150], flush=True); time.sleep(30 * (k + 1))
        else: print(d, "FAILED", flush=True); continue
        q = {p: np.where(np.isnan(a), -32768, np.round(1000 * np.log10(np.where(a > 0, a, 1)))).astype("i2") for p, a in r.items()}
        tmp = out / f".{d}.tmp.npz"; np.savez_compressed(tmp, **q); tmp.rename(f)
        print(d, len(P[d]), {p: round(float((a == -32768).mean()), 4) for p, a in q.items()}, flush=True)
if __name__ == "__main__": main()
