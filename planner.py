"""Show planner: keyframe formations -> assignment -> minimum-snap trajectories.

Each transition is rest-to-rest (zero velocity, acceleration and jerk at both ends)
and may pass through via-points (e.g. points on an arc for a rotating formation).
Inside a transition, a piecewise 7th-order polynomial minimises the integral of
squared snap subject to waypoint and C4-continuity constraints (Mellinger & Kumar 2011).
"""
import numpy as np
from math import factorial
from scipy.optimize import linear_sum_assignment

ORDER = 7          # polynomial order -> 8 coefficients per segment
NC = ORDER + 1


def _deriv_row(t, k):
    """Row vector r so that r @ coeffs = k-th derivative of sum c_i t^i at t."""
    r = np.zeros(NC)
    for i in range(k, NC):
        r[i] = factorial(i) / factorial(i - k) * t ** (i - k)
    return r


def _snap_cost(T):
    """Hessian of int_0^T (d^4 p/dt^4)^2 dt for one segment."""
    Q = np.zeros((NC, NC))
    for i in range(4, NC):
        for j in range(4, NC):
            ci = factorial(i) / factorial(i - 4)
            cj = factorial(j) / factorial(j - 4)
            Q[i, j] = ci * cj * T ** (i + j - 7) / (i + j - 7)
    return Q


def min_snap_1d(points, durations):
    """Rest-to-rest minimum-snap piecewise polynomial through `points` (1D).

    Returns a list of coefficient vectors, one per segment (local time from 0)."""
    M = len(durations)
    n = NC * M
    H = np.zeros((n, n))
    for s, T in enumerate(durations):
        H[s * NC:(s + 1) * NC, s * NC:(s + 1) * NC] = _snap_cost(T)
    A, b = [], []

    def add(row_blocks, val):
        row = np.zeros(n)
        for s, r in row_blocks:
            row[s * NC:(s + 1) * NC] += r
        A.append(row)
        b.append(val)

    # start: position + zero vel/acc/jerk
    add([(0, _deriv_row(0, 0))], points[0])
    for k in (1, 2, 3):
        add([(0, _deriv_row(0, k))], 0.0)
    # end
    T = durations[-1]
    add([(M - 1, _deriv_row(T, 0))], points[-1])
    for k in (1, 2, 3):
        add([(M - 1, _deriv_row(T, k))], 0.0)
    # interior waypoints: position on both sides + continuity of derivatives 1..4
    for s in range(M - 1):
        T = durations[s]
        add([(s, _deriv_row(T, 0))], points[s + 1])
        add([(s + 1, _deriv_row(0, 0))], points[s + 1])
        for k in (1, 2, 3, 4):
            add([(s, _deriv_row(T, k)), (s + 1, -_deriv_row(0, k))], 0.0)
    A = np.array(A)
    b = np.array(b)
    # KKT system with a tiny regulariser for numerical conditioning
    K = np.block([[H + 1e-9 * np.eye(n), A.T], [A, np.zeros((len(b), len(b)))]])
    rhs = np.concatenate([np.zeros(n), b])
    sol = np.linalg.solve(K, rhs)
    c = sol[:n]
    return [c[s * NC:(s + 1) * NC] for s in range(M)]


def eval_poly(c, t, k):
    return float(_deriv_row(t, k) @ c)


# ----------------------------------------------------------------------------
# Show design (stands in for keyframes exported from the 3D design tool)
# ----------------------------------------------------------------------------
D = 0.6            # nominal inter-drone spacing d [m]
N = 5


def regular_polygon(n, radius, center, plane="xy", phase=0.0):
    pts = []
    for i in range(n):
        a = phase + 2 * np.pi * i / n
        u, v = radius * np.cos(a), radius * np.sin(a)
        if plane == "xy":
            pts.append([center[0] + u, center[1] + v, center[2]])
        else:  # vertical plane x-z
            pts.append([center[0] + u, center[1], center[2] + v])
    return np.array(pts)


def show_keyframes():
    """Ordered list of (name, formation[N,3], hold_seconds, kind).

    kind = 'move' (straight rest-to-rest) or ('rotate', angle, plane, center, radius)."""
    r_pent = D / (2 * np.sin(np.pi / N))          # side length = D
    c = np.array([0.0, 0.0, 1.3])
    ground = np.array([[x, -1.0, 0.0] for x in np.linspace(-2 * D, 2 * D, N)])
    hover = ground + np.array([0, 0, 1.0])
    pent_h = regular_polygon(N, r_pent, c, "xy", phase=np.pi / 2)
    v_shape = np.array([[-2 * D, 0, 1.9], [-D, 0, 1.5], [0, 0, 1.1], [D, 0, 1.5], [2 * D, 0, 1.9]])
    pent_v = regular_polygon(N, r_pent, c, "xz", phase=np.pi / 2)
    cross = np.array([[0, 0, 1.3], [0.75, 0, 1.3], [-0.75, 0, 1.3], [0, 0.75, 1.3], [0, -0.75, 1.3]])
    line_up = np.array([[x, 0.0, 1.0] for x in np.linspace(-2 * D, 2 * D, N)])
    return [
        ("ground pads", ground, 0.0, None),
        ("take-off line", hover, 1.5, "move"),
        ("horizontal pentagon", pent_h, 1.0, "move"),
        ("rotating pentagon", None, 1.0, ("rotate", 2 * np.pi / N * 2, "xy", c, r_pent)),
        ("V shape", v_shape, 1.5, "move"),
        ("vertical pentagon", pent_v, 1.5, "move"),
        ("cross", cross, 1.5, "move"),
        ("landing line", line_up, 1.0, "move"),
        ("landing", line_up - np.array([0, 0, 1.0]), 0.0, "move"),
    ]


def assign(cur, nxt):
    """Goal assignment minimising the sum of squared distances (Kuhn-Munkres)."""
    cost = ((cur[:, None, :] - nxt[None, :, :]) ** 2).sum(-1)
    _, col = linear_sum_assignment(cost)
    return nxt[col]


def transition_duration(dist, vmax=0.8, tmin=2.5):
    # a rest-to-rest 7th-order profile peaks at ~2.19x the mean speed
    return max(tmin, 2.19 * dist / vmax)


class Show:
    """Piecewise reference for all drones; supports min-snap or linear interpolation.

    Without `keyframes` the built-in demo show (`show_keyframes`) is used, with
    transition times from `transition_duration`. With `keyframes` (a timeline from
    `load_keyframes_csv`, e.g. exported from Blender by `blender_export.py`) the
    designer's own times are kept: each pair of consecutive 'key' rows becomes one
    rest-to-rest transition (or a hold if nothing moves), and 'via' rows between them
    become pass-through waypoints of that transition.
    """

    def __init__(self, mode="minsnap", time_scale=1.0, keyframes=None, reassign=True, names=None):
        self.mode = mode
        self.segments = []   # list of (t0, t1, per-drone list of (via points, durations, coeffs))
        if keyframes is not None:
            self._build_from_timeline(keyframes, time_scale, reassign)
            self.names = list(names) if names is not None else [f"drone{i + 1}" for i in range(self.N)]
            return
        self.N = N
        self.names = [f"drone{i + 1}" for i in range(N)]
        kfs = show_keyframes()
        cur = kfs[0][1].copy()
        self.start = cur.copy()
        t = 0.0
        self.labels = [(0.0, kfs[0][0])]
        self.formations = [(kfs[0][0], cur.copy())]
        for name, form, hold, kind in kfs[1:]:
            if isinstance(kind, tuple) and kind[0] == "rotate":
                _, ang, plane, ctr, rad = kind
                nvia = 6
                # each drone moves along the circle by `ang`
                rel = cur - ctr
                phase0 = np.arctan2(rel[:, 1], rel[:, 0])
                vias = []
                for i in range(N):
                    a = phase0[i] + np.linspace(0, ang, nvia + 1)
                    vias.append(np.stack([ctr[0] + rad * np.cos(a), ctr[1] + rad * np.sin(a),
                                          np.full_like(a, ctr[2])], 1))
                arc_len = rad * ang
                Ttot = time_scale * max(4.0, 2.0 * arc_len / 0.8)
                nxt = np.array([v[-1] for v in vias])
            else:
                nxt = assign(cur, form)
                vias = [np.stack([cur[i], nxt[i]]) for i in range(N)]
                dist = np.linalg.norm(nxt - cur, axis=1).max()
                Ttot = time_scale * transition_duration(dist)
            per = []
            for i in range(N):
                P = vias[i]
                nseg = len(P) - 1
                durs = np.full(nseg, Ttot / nseg)
                per.append(self._segment(P, durs))
            self.segments.append((t, t + Ttot, per, "move"))
            t += Ttot
            self.labels.append((t, name))
            self.formations.append((name, nxt.copy()))
            if hold > 0:
                self.segments.append((t, t + hold, nxt.copy(), "hold"))
                t += hold
            cur = nxt
        self.T = t

    def _segment(self, P, durs):
        coeffs = [min_snap_1d(P[:, ax], durs) for ax in range(3)] if self.mode == "minsnap" else None
        return (P, durs, coeffs)

    def _build_from_timeline(self, timeline, time_scale, reassign):
        if len(timeline) < 2:
            raise ValueError("need at least two keyframes")
        if timeline[0]["kind"] != "key" or timeline[-1]["kind"] != "key":
            raise ValueError("the first and last keyframes must be 'key', not 'via'")
        t_first = timeline[0]["t"]
        cur = np.asarray(timeline[0]["P"], float).copy()
        self.N = n = len(cur)
        perm = np.arange(n)          # physical drone i flies the designer's drone perm[i]
        self.start = cur.copy()
        self.labels = [(0.0, timeline[0].get("label") or "start")]
        self.formations = [(self.labels[0][1], cur.copy())]
        self.assignment = [perm.copy()]
        t = 0.0
        i = 0
        while i < len(timeline) - 1:
            j = i + 1
            while timeline[j]["kind"] == "via":
                j += 1
            vias, K1 = timeline[i + 1:j], timeline[j]
            times = np.array([timeline[i]["t"]] + [v["t"] for v in vias] + [K1["t"]]) - t_first
            durs = np.diff(times) * time_scale
            if np.any(durs <= 0):
                raise ValueError(f"keyframe times must increase (around t = {timeline[j]['t']:.3f} s)")
            P1 = np.asarray(K1["P"], float)
            Ttot = float(durs.sum())
            if not vias and np.allclose(P1[perm], cur, atol=1e-6):
                self.segments.append((t, t + Ttot, cur.copy(), "hold"))
            else:
                if not vias and reassign:
                    cost = ((cur[:, None, :] - P1[None, :, :]) ** 2).sum(-1)
                    _, best = linear_sum_assignment(cost)
                    # swap drones only if it really shortens the paths (ties keep identities)
                    rows = np.arange(n)
                    if cost[rows, best].sum() < cost[rows, perm].sum() - 1e-9:
                        perm = best
                per = []
                for d in range(n):
                    P = np.stack([cur[d]] + [np.asarray(v["P"], float)[perm[d]] for v in vias] + [P1[perm[d]]])
                    per.append(self._segment(P, durs))
                self.segments.append((t, t + Ttot, per, "move"))
            t += Ttot
            cur = P1[perm].copy()
            name = K1.get("label") or f"key {j}"
            self.labels.append((t, name))
            self.formations.append((name, cur.copy()))
            self.assignment.append(np.array(perm).copy())
            i = j
        self.T = t

    @classmethod
    def from_csv(cls, path, mode="minsnap", time_scale=1.0, reassign=True):
        """Build a show from a keyframe CSV (see `load_keyframes_csv`)."""
        names, timeline = load_keyframes_csv(path)
        return cls(mode, time_scale, keyframes=timeline, reassign=reassign, names=names)

    def ref(self, t):
        """Reference position, velocity, acceleration for all drones at time t -> 3 x [N,3]."""
        n = self.N
        p = np.zeros((n, 3)); v = np.zeros((n, 3)); a = np.zeros((n, 3))
        if t <= 0:
            return self.start.copy(), v, a
        for (t0, t1, data, kind) in self.segments:
            if t0 <= t <= t1 + 1e-12:
                if kind == "hold":
                    return data.copy(), v, a
                tau = t - t0
                for i, (P, durs, coeffs) in enumerate(data):
                    edges = np.concatenate([[0], np.cumsum(durs)])
                    s = min(np.searchsorted(edges, tau, side="right") - 1, len(durs) - 1)
                    tl = tau - edges[s]
                    if self.mode == "minsnap":
                        for ax in range(3):
                            c = coeffs[ax][s]
                            p[i, ax] = eval_poly(c, tl, 0)
                            v[i, ax] = eval_poly(c, tl, 1)
                            a[i, ax] = eval_poly(c, tl, 2)
                    else:  # linear keyframe interpolation (C0), constant speed per segment
                        frac = tl / durs[s]
                        p[i] = P[s] + frac * (P[s + 1] - P[s])
                        v[i] = (P[s + 1] - P[s]) / durs[s]
                return p, v, a
        last = self.segments[-1]
        if last[3] == "hold":
            return last[2].copy(), v, a
        return np.array([x[0][-1] for x in last[2]]), v, a

    def sample(self, times):
        P = np.zeros((len(times), self.N, 3)); V = np.zeros_like(P); A = np.zeros_like(P)
        for k, t in enumerate(times):
            P[k], V[k], A[k] = self.ref(t)
        return P, V, A

    def timeline(self):
        """The show as a keyframe timeline (one key per formation, via points of arcs)."""
        tl = [dict(t=0.0, P=self.start.copy(), kind="key", label=self.labels[0][1])]
        label_at = {round(t, 9): name for t, name in self.labels[1:]}
        for (t0, t1, data, kind) in self.segments:
            if kind == "hold":
                P1 = data.copy()
                label_at.setdefault(round(t1, 9), label_at.get(round(t0, 9), ""))
            else:
                edges = t0 + np.concatenate([[0], np.cumsum(data[0][1])])
                for k in range(1, len(edges) - 1):
                    tl.append(dict(t=float(edges[k]), P=np.array([d[0][k] for d in data]), kind="via", label=""))
                P1 = np.array([d[0][-1] for d in data])
            tl.append(dict(t=float(t1), P=P1, kind="key", label=label_at.get(round(t1, 9), "")))
        return tl

    def check(self, vmax=0.8, tilt_max_deg=35.0, min_sep=0.30, dt=0.01, airborne_z=0.05):
        """Feasibility of the planned reference: peak speed, peak tilt, closest pair.

        Returns a dict with the numbers and a list of human-readable warnings."""
        ts = np.arange(0.0, self.T + dt / 2, dt)
        P, V, A = self.sample(ts)
        speed = np.linalg.norm(V, axis=-1)
        tilt = np.degrees(np.arctan2(np.linalg.norm(A[..., :2], axis=-1), 9.81 + A[..., 2]))
        sep = np.inf
        if self.N > 1:
            iu = np.triu_indices(self.N, 1)
            d = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1)[:, iu[0], iu[1]]
            up = (P[:, iu[0], 2] > airborne_z) | (P[:, iu[1], 2] > airborne_z)
            if up.any():
                sep = float(d[up].min())
        out = dict(duration=float(self.T), peak_speed=float(speed.max()), peak_tilt_deg=float(tilt.max()),
                   min_separation=sep, warnings=[])
        if out["peak_speed"] > vmax * 1.01:   # 1 % slack for keyframe times rounded to frames
            k = np.unravel_index(speed.argmax(), speed.shape)
            out["warnings"].append(f"speed {speed.max():.2f} m/s > {vmax} m/s ({self.names[k[1]]}, t = {ts[k[0]]:.1f} s): give this transition more time")
        if out["peak_tilt_deg"] > tilt_max_deg:
            k = np.unravel_index(tilt.argmax(), tilt.shape)
            out["warnings"].append(f"tilt {tilt.max():.0f} deg > {tilt_max_deg:.0f} deg ({self.names[k[1]]}, t = {ts[k[0]]:.1f} s): give this transition more time")
        if sep < min_sep:
            out["warnings"].append(f"two drones come {sep:.2f} m apart (< {min_sep} m): move formations apart or change timing")
        return out


# ----------------------------------------------------------------------------
# Keyframe CSV (e.g. exported from Blender with blender_export.py)
# ----------------------------------------------------------------------------
# One row per drone per keyframe:   t,drone,x,y,z[,type][,label]
#   t      time in seconds (all drones of one keyframe share the same t)
#   drone  object name, e.g. Drone.001
#   x,y,z  metres, z up (Blender's world frame)
#   type   'key' (default): the formation is reached and the drones stop there
#          'via' (Blender 'Breakdown' keyframe): a point the drones pass through
#                without stopping, e.g. points on an arc
#   label  optional formation name (e.g. a Blender timeline marker)

def load_keyframes_csv(path):
    """Read a keyframe CSV -> (drone names, timeline list of dict(t, P[N,3], kind, label))."""
    import csv
    groups = {}
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(row for row in f if row.strip() and not row.lstrip().startswith("#"))
        need = {"t", "drone", "x", "y", "z"}
        if rd.fieldnames is None or not need <= {c.strip() for c in rd.fieldnames}:
            raise ValueError(f"{path}: header must contain t,drone,x,y,z (got {rd.fieldnames})")
        for ln, row in enumerate(rd, start=2):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            try:
                t = round(float(row["t"]), 9)
                xyz = [float(row["x"]), float(row["y"]), float(row["z"])]
            except ValueError:
                raise ValueError(f"{path}, line {ln}: t, x, y, z must be numbers")
            kind = (row.get("type") or "key").lower()
            kind = {"breakdown": "via", "keyframe": "key"}.get(kind, kind)
            if kind not in ("key", "via"):
                raise ValueError(f"{path}, line {ln}: type must be 'key' or 'via', got {row.get('type')!r}")
            g = groups.setdefault(t, {"pos": {}, "kind": set(), "label": set()})
            if row["drone"] in g["pos"]:
                raise ValueError(f"{path}, line {ln}: drone {row['drone']} appears twice at t = {t}")
            g["pos"][row["drone"]] = xyz
            g["kind"].add(kind)
            if row.get("label"):
                g["label"].add(row["label"])
    if not groups:
        raise ValueError(f"{path}: no keyframes")
    times = sorted(groups)
    names = sorted(groups[times[0]]["pos"])
    timeline = []
    for t in times:
        g = groups[t]
        if set(g["pos"]) != set(names):
            missing = set(names) ^ set(g["pos"])
            raise ValueError(f"{path}: at t = {t} the drone set differs from the first keyframe ({', '.join(sorted(missing))})")
        kind = "key" if "key" in g["kind"] else "via"
        timeline.append(dict(t=t, P=np.array([g["pos"][n] for n in names]), kind=kind,
                             label=" / ".join(sorted(g["label"]))))
    return names, timeline


def save_keyframes_csv(path, names, timeline):
    """Write a timeline in the keyframe CSV format (inverse of `load_keyframes_csv`)."""
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t", "drone", "x", "y", "z", "type", "label"])
        for kf in timeline:
            for name, (x, y, z) in zip(names, kf["P"]):
                w.writerow([f"{kf['t']:.9f}", name, f"{x:.9f}", f"{y:.9f}", f"{z:.9f}", kf["kind"], kf.get("label", "")])
