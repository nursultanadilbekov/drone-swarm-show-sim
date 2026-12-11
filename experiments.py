import numpy as np, json, time
from planner import Show, N
import simulator as S

S.PARAMS['oracle'] = False
OUT = {}
SEEDS = list(range(101, 121))     # 20 seeds, common random numbers across configs
ms = Show("minsnap"); lin = Show("linear")

def summ(r, keys=("rmse", "shape_rmse", "minsep", "peak_tilt", "sat", "jerk_rms", "est_rmse")):
    return {k: [float(np.mean(r[k])), float(np.std(r[k])), float(np.min(r[k])), float(np.max(r[k]))] for k in keys}

t0 = time.time()
# E1 / E3: nominal (L = 40 ms, sigma = 1 cm), min-snap vs linear, comp on/off
for name, show in [("minsnap", ms), ("linear", lin)]:
    for comp in [False, True]:
        r = S.simulate(show, [0.04] * 20, [0.01] * 20, SEEDS, comp=comp)
        OUT[f"nominal_{name}_comp{int(comp)}"] = summ(r)
        if name == "minsnap" and not comp:
            OUT["nominal_minsnap_per_drone_rmse"] = r["rmse_drone"].mean(0).tolist()
print("E1/E3 done %.0fs" % (time.time() - t0))

# record one nominal run for plotting
rr = S.simulate(ms, [0.04], [0.01], [101], comp=False, record=True)
np.savez("rec_nominal.npz", **rr["rec"])
rl = S.simulate(lin, [0.04], [0.01], [101], comp=False, record=True)
np.savez("rec_linear.npz", **rl["rec"])

# E2: latency x noise sweep, comp on/off, 8 seeds per cell
LAT = [0.02, 0.04, 0.08, 0.12, 0.16]; SIG = [0.0025, 0.005, 0.01, 0.02, 0.04]
sw_seeds = SEEDS[:8]
lat, sig, sd = [], [], []
for L in LAT:
    for s_ in SIG:
        for q in sw_seeds:
            lat.append(L); sig.append(s_); sd.append(q)
for comp in [False, True]:
    r = S.simulate(ms, lat, sig, sd, comp=comp)
    grid = np.array(r["rmse"]).reshape(len(LAT), len(SIG), len(sw_seeds)).mean(-1)
    gsep = np.array(r["minsep"]).reshape(len(LAT), len(SIG), len(sw_seeds)).min(-1)
    OUT[f"sweep_comp{int(comp)}"] = {"lat": LAT, "sig": SIG, "rmse": grid.tolist(), "minsep_min": gsep.tolist()}
    print("E2 comp", comp, "%.0fs" % (time.time() - t0))

# E5: show tempo (time scaling of all transitions)
tempo = {}
for sc in [0.6, 0.8, 1.0, 1.4]:
    sh = Show("minsnap", time_scale=sc)
    r = S.simulate(sh, [0.04] * 10, [0.01] * 10, SEEDS[:10], comp=False)
    tempo[str(sc)] = dict(T=sh.T, **summ(r))
OUT["tempo"] = tempo
print("E5 done %.0fs" % (time.time() - t0))

# E4: link-freeze fault near the closest approach, safety layer on/off
ts = np.arange(2, ms.T - 2, 0.01); P, _, _ = ms.sample(ts)
d = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1); d[:, range(N), range(N)] = 9
k = d.min((1, 2)).argmin(); i, j = np.unravel_index(d[k].argmin(), (N, N))
tstar = float(ts[k])
fault = dict(drone=int(i), t0=tstar - 0.6, t1=tstar + 0.2)
OUT["fault_def"] = dict(tstar=tstar, pair=[int(i), int(j)], ref_sep=float(d[k].min()), **fault)
for safety in [False, True]:
    for f in [None, fault]:
        r = S.simulate(ms, [0.04] * 20, [0.01] * 20, SEEDS, comp=False, safety=safety, fault=f)
        OUT[f"fault{int(f is not None)}_safety{int(safety)}"] = summ(r)
        OUT[f"fault{int(f is not None)}_safety{int(safety)}"]["minsep_all"] = r["minsep"].tolist()
print("E4 done %.0fs" % (time.time() - t0))
OUT["show_T"] = ms.T
OUT["labels"] = [(float(a), b) for a, b in ms.labels]
OUT["params"] = {k: (float(v) if not isinstance(v, bool) else v) for k, v in S.PARAMS.items()}
json.dump(OUT, open("results.json", "w"), indent=1)
print("all done %.0fs" % (time.time() - t0))
