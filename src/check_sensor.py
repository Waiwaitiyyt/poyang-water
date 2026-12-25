"""Is the late-minus-early change a satellite effect? Repeat it with Sentinel-1A passes only."""
from analyse import *
if __name__ == "__main__":
    sat = {}
    for s in json.loads((ROOT / "data/scenes.json").read_text()): sat.setdefault(s["t"][:10], set()).add(s["sat"].upper())
    t = [d for d, _ in table()]; one = [d for d in t if sat[str(d)] == {"SENTINEL-1A"}]; out = {}
    for name, ds in (("all satellites", t), ("Sentinel-1A only", one)):
        e = [d for d in ds if date(2015, 7, 1) <= d < date(2020, 7, 1)]; l = [d for d in ds if date(2021, 7, 1) <= d < date(2026, 7, 1)]
        (fe, me), (fl, ml) = freq(e), freq(l); c = fl - fe; px = RES**2 / 1e6; out[name] = dict(early=len(e), late=len(l), months=[me, ml], mean=round(float(c.mean()), 4), drier20=round(float((c < -.2).sum() * px)), wetter20=round(float((c > .2).sum() * px)))
        print(name, out[name]); m = c if name == "all satellites" else m; last = c
    print("pixel correlation of the two change maps", round(float(np.corrcoef(m, last)[0, 1]), 3))
    (ROOT / f"results/sensor_check{TAG}.json").write_text(json.dumps(out, indent=1))
