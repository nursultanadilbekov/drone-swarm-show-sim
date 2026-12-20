"""Check and simulate a show from a keyframe CSV (e.g. exported from Blender).

    python run_show.py show.csv                       # plan check + 20 simulated runs
    python run_show.py show.csv --latency 0.08 --noise 0.02 --plot show.png

Prints the planned show's peak speed, tilt and closest pair, then the simulated
tracking error with the nominal assumptions of the paper (no latency compensation).
"""
import argparse

import numpy as np

import simulator as S
from planner import Show


def main():
    ap = argparse.ArgumentParser(description="Check and simulate a show from a keyframe CSV.")
    ap.add_argument("csv")
    ap.add_argument("--linear", action="store_true", help="linear keyframe interpolation instead of minimum snap")
    ap.add_argument("--no-reassign", action="store_true", help="keep the designer's drone identities (no Hungarian reassignment)")
    ap.add_argument("--time-scale", type=float, default=1.0, help="stretch (>1) or squeeze (<1) all transition times")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--latency", type=float, default=0.04, help="end-to-end latency [s]")
    ap.add_argument("--noise", type=float, default=0.01, help="camera noise per axis [m]")
    ap.add_argument("--safety", action="store_true", help="enable the reactive separation layer")
    ap.add_argument("--plot", default=None, help="save a 3D plot of the planned paths to this PNG")
    a = ap.parse_args()

    show = Show.from_csv(a.csv, mode="linear" if a.linear else "minsnap",
                         time_scale=a.time_scale, reassign=not a.no_reassign)
    chk = show.check(tilt_max_deg=np.degrees(S.PARAMS["tilt_max"]))
    print(f"{show.N} drones, {len(show.labels)} keyframes, {show.T:.1f} s")
    print(f"plan: peak speed {chk['peak_speed']:.2f} m/s, peak tilt {chk['peak_tilt_deg']:.1f} deg, "
          f"closest pair {chk['min_separation']:.2f} m")
    for w in chk["warnings"]:
        print("WARNING:", w)

    if a.runs > 0:
        seeds = list(range(101, 101 + a.runs))
        r = S.simulate(show, [a.latency] * a.runs, [a.noise] * a.runs, seeds, comp=False, safety=a.safety)
        print(f"simulated ({a.runs} runs, latency {a.latency * 1000:.0f} ms, noise {a.noise * 100:.1f} cm):")
        print(f"  3D RMSE {r['rmse'].mean() * 100:.2f} +/- {r['rmse'].std() * 100:.2f} cm, "
              f"shape RMSE {r['shape_rmse'].mean() * 100:.2f} cm, "
              f"closest pair {r['minsep'].min():.2f} m, max tilt {r['peak_tilt'].max():.1f} deg")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ts = np.linspace(0, show.T, 1500)
        P, _, _ = show.sample(ts)
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(projection="3d")
        for i in range(show.N):
            ax.plot(P[:, i, 0], P[:, i, 1], P[:, i, 2], lw=0.8, label=show.names[i])
        for _, F in show.formations:
            ax.scatter(F[:, 0], F[:, 1], F[:, 2], s=8, color="k")
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
        ax.legend(fontsize=7, loc="upper left")
        fig.tight_layout(); fig.savefig(a.plot, dpi=150)
        print("plot ->", a.plot)


if __name__ == "__main__":
    main()
