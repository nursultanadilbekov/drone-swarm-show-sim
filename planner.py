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
    """Piecewise reference for all drones; supports min-snap or linear interpolation."""

    def __init__(self, mode="minsnap", time_scale=1.0):
        self.mode = mode
        self.segments = []   # list of (t0, t1, per-drone list of (via points, durations, coeffs))
        kfs = show_keyframes()
        cur = kfs[0][1].copy()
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
                coeffs = [min_snap_1d(P[:, ax], durs) for ax in range(3)] if mode == "minsnap" else None
                per.append((P, durs, coeffs))
            self.segments.append((t, t + Ttot, per, "move"))
            t += Ttot
            self.labels.append((t, name))
            self.formations.append((name, nxt.copy()))
            if hold > 0:
                self.segments.append((t, t + hold, nxt.copy(), "hold"))
                t += hold
            cur = nxt
        self.T = t

    def ref(self, t):
        """Reference position, velocity, acceleration for all drones at time t -> 3 x [N,3]."""
        p = np.zeros((N, 3)); v = np.zeros((N, 3)); a = np.zeros((N, 3))
        if t <= 0:
            seg = self.segments[0]
            return np.array([x[0][0] for x in seg[2]]), v, a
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
        P = np.zeros((len(times), N, 3)); V = np.zeros_like(P); A = np.zeros_like(P)
        for k, t in enumerate(times):
            P[k], V[k], A[k] = self.ref(t)
        return P, V, A
