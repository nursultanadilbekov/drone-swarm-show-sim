"""Closed-loop simulation of the proposed pipeline, vectorised over B independent runs.

Plant (per drone): point mass with tilt and thrust lags standing in for a Betaflight
angle-mode inner loop. Ground station: external camera (noise, dropouts, latency),
constant-velocity Kalman filter, latency compensation, PID + feed-forward position
controller, CRSF 11-bit command quantisation, optional reactive separation layer.
All plant and sensor parameters are ASSUMED (no hardware yet); see PARAMS.
"""
import numpy as np
from planner import N

G = 9.81
PARAMS = dict(
    dt=0.002,            # physics step [s]
    ctrl_every=8,        # control/camera period = 16 ms (62.5 Hz)
    tau_att=0.06,        # angle-mode attitude response time constant [s]
    tau_thr=0.04,        # thrust (motor) time constant [s]
    tilt_max=np.radians(35),
    hover_frac=0.35,     # hover throttle fraction -> thrust-to-weight ~2.9
    drag=0.35,           # linear drag [1/s]
    dist_sigma=0.10,     # OU disturbance acceleration std [m/s^2]
    dist_tau=1.0,        # OU correlation time [s]
    thr_gain_sd=0.03,    # per-drone thrust-gain spread (1 sd)
    batt_sag=0.06,       # linear thrust loss over the show (battery sag)
    downwash=2.0,        # peak downward accel under another drone [m/s^2]
    dw_radius=0.20,      # horizontal radius of the wake [m]
    dw_depth=0.8,        # vertical extent below the upper drone [m]
    dropout=0.02,        # camera frame dropout probability per drone
    kp=6.25, kd=4.0, ki=1.5,   # outer loop (omega=2.5 rad/s, zeta=0.8)
    i_lim=1.5,
    tau_model=0.07,      # predictor's model of the inner-loop response [s]
    rep_radius=0.45, rep_gain=6.0,  # reactive separation layer
)


def crsf_quant(x, lo, hi):
    """Quantise to the 11-bit CRSF channel range 172..1811 (1639 steps)."""
    u = np.clip((x - lo) / (hi - lo), 0, 1)
    return lo + np.round(u * 1639) / 1639 * (hi - lo)


def simulate(show, latency, noise, seeds, comp=True, safety=False, fault=None,
             duration=None, record=False):
    """Run B = len(latency) runs in parallel.

    latency, noise: arrays [B] (s, m). seeds: list of ints [B].
    fault: None or dict(drone=i, t0=..., t1=...) -> link freeze (last command held).
    Returns dict of per-run metrics (+ trajectories if record)."""
    P_ = PARAMS
    B = len(latency)
    dt = P_["dt"]; ce = P_["ctrl_every"]; dtc = dt * ce
    T = show.T if duration is None else duration
    nsteps = int(round(T / dt))
    rng = np.random.default_rng(seeds[0] * 7919 + B)
    rngs = [np.random.default_rng(s) for s in seeds]

    # reference at control ticks
    tc = np.arange(0, nsteps + 1, ce) * dt
    Pr, Vr, Ar = show.sample(tc)

    lat_steps = np.round(np.asarray(latency) / dt).astype(int)
    noise = np.asarray(noise)[:, None, None]
    hist_len = lat_steps.max() + 2

    # state
    p = np.repeat(Pr[0][None], B, 0).copy()
    v = np.zeros((B, N, 3))
    att = np.zeros((B, N, 2))            # roll, pitch (applied)
    thr = np.full((B, N), G)             # specific thrust [m/s^2]
    cmd_att = np.zeros((B, N, 2)); cmd_thr = np.full((B, N), G)
    dist = np.zeros((B, N, 3))
    gain = np.stack([1 + P_["thr_gain_sd"] * r.standard_normal(N) for r in rngs])
    thr_max = G / P_["hover_frac"]
    hist = np.repeat(p[None], hist_len, 0)  # ring buffer of true positions
    hptr = 0
    # Kalman filter (per axis, constant velocity), estimating the DELAYED state
    xh = p.copy(); vh = np.zeros_like(p)
    Pp = np.full((B, N, 3), 1e-2); Pv = np.full((B, N, 3), 1e-2); Ppv = np.zeros((B, N, 3))
    q_acc = 3.0
    integ = np.zeros((B, N, 3))
    acc_hist = np.zeros((int(np.ceil(hist_len / ce)) + 2, B, N, 3))  # commanded accel per tick
    ah_ptr = 0
    last_acc = np.zeros((B, N, 3))
    a_model = np.zeros((B, N, 3))

    err_sq = np.zeros((B, N)); err_n = 0
    vel_sq = np.zeros(B); est_sq = np.zeros(B); dly_sq = np.zeros(B); est_n = 0
    pair_err_sq = np.zeros(B)
    minsep = np.full(B, np.inf)
    sat_tilt = np.zeros(B); sat_n = 0
    peak_tilt = np.zeros(B)
    jerk_sq = np.zeros(B)
    iu = np.triu_indices(N, 1)
    rec = {"t": [], "p": [], "pref": []} if record else None
    batt = 1.0

    for k in range(nsteps):
        t = k * dt
        if k % ce == 0:
            kc = k // ce
            # --- camera measurement (delayed true position + noise, with dropouts)
            idx = (hptr - lat_steps) % hist_len
            meas = hist[idx, np.arange(B)] + noise * np.stack([r.standard_normal((N, 3)) for r in rngs])
            seen = np.stack([r.random(N) > P_["dropout"] for r in rngs])[:, :, None]
            # KF predict (delayed timeline) using commanded acceleration L seconds ago
            a_old = acc_hist[(ah_ptr - np.ceil(lat_steps / ce).astype(int)) % acc_hist.shape[0], np.arange(B)]
            xh = xh + vh * dtc + 0.5 * a_old * dtc ** 2
            vh = vh + a_old * dtc
            q = q_acc * np.array([dtc ** 4 / 4, dtc ** 3 / 2, dtc ** 2])
            Pp, Ppv, Pv = Pp + 2 * dtc * Ppv + dtc ** 2 * Pv + q[0], Ppv + dtc * Pv + q[1], Pv + q[2]
            Rm = np.maximum(noise ** 2, 1e-6)
            S = Pp + Rm
            Kp_, Kv_ = Pp / S, Ppv / S
            innov = meas - xh
            xh = np.where(seen, xh + Kp_ * innov, xh)
            vh = np.where(seen, vh + Kv_ * innov, vh)
            Pp, Ppv, Pv = (np.where(seen, (1 - Kp_) * Pp, Pp), np.where(seen, (1 - Kp_) * Ppv, Ppv),
                           np.where(seen, Pv - Kv_ * Ppv, Pv))
            # --- latency compensation: roll the estimate forward through stored commands
            if comp:
                L = (lat_steps * dt)[:, None, None]
                nback = np.ceil(lat_steps / ce).astype(int)
                abar = np.zeros_like(xh)
                for j in range(1, nback.max() + 1):
                    m = (nback >= j)[:, None, None]
                    abar += np.where(m, acc_hist[(ah_ptr - j) % acc_hist.shape[0]], 0)
                abar /= np.maximum(nback, 1)[:, None, None]
                pe = xh + vh * L + 0.5 * abar * L ** 2
                ve = vh + abar * L
            else:
                pe, ve = xh, vh
            if P_.get("oracle"):
                pe, ve = p.copy(), v.copy()
            if 2.0 <= t <= T - 2.0:
                est_sq += ((pe - p) ** 2).sum(-1).mean(-1)
                vel_sq += ((ve - v) ** 2).sum(-1).mean(-1)
                dly_sq += ((xh - hist[idx, np.arange(B)]) ** 2).sum(-1).mean(-1); est_n += 1
            # --- outer loop: feed-forward + PID
            Pk, Vk, Ak = Pr[kc][None].repeat(B, 0), Vr[kc][None].repeat(B, 0), Ar[kc][None].repeat(B, 0)
            if fault is not None and fault.get("kind") == "desync":
                kd_ = max(kc - int(round(fault["delay"] / dtc)), 0); i = fault["drone"]
                Pk[:, i], Vk[:, i], Ak[:, i] = Pr[kd_][i], Vr[kd_][i], Ar[kd_][i]
            ep = Pk - pe
            ev = Vk - ve
            integ = np.clip(integ + ep * dtc, -P_["i_lim"], P_["i_lim"])
            a_cmd = Ak + P_["kp"] * ep + P_["kd"] * ev + P_["ki"] * integ
            if safety:
                diff = pe[:, :, None, :] - pe[:, None, :, :]
                dd = np.linalg.norm(diff, axis=-1) + np.eye(N)[None] * 9
                w = np.clip((P_["rep_radius"] - dd) / P_["rep_radius"], 0, 1)
                a_cmd = a_cmd + P_["rep_gain"] * (w[..., None] * diff / dd[..., None]).sum(2)
            # --- convert to angle-mode commands (yaw fixed at 0)
            f = a_cmd + np.array([0, 0, G])
            f[..., 2] = np.maximum(f[..., 2], 0.2 * G)
            tmag = np.linalg.norm(f, axis=-1)
            pitch = np.arctan2(f[..., 0], f[..., 2])
            roll = np.arctan2(-f[..., 1], np.sqrt(f[..., 0] ** 2 + f[..., 2] ** 2))
            tl = P_["tilt_max"]
            sat_tilt += ((np.abs(pitch) > tl) | (np.abs(roll) > tl)).mean(1); sat_n += 1
            new_att = np.stack([crsf_quant(roll, -tl, tl), crsf_quant(pitch, -tl, tl)], -1)
            new_thr = crsf_quant(tmag, 0, thr_max)
            if fault is not None and fault.get("kind", "freeze") == "freeze" and fault["t0"] <= t < fault["t1"]:
                i = fault["drone"]
                new_att[:, i] = cmd_att[:, i]; new_thr[:, i] = cmd_thr[:, i]
            cmd_att, cmd_thr = new_att, new_thr
            a_applied = np.clip(a_cmd, -15, 15)
            jerk_sq += ((a_applied - last_acc) / dtc).__pow__(2).sum(-1).mean(-1)
            last_acc = a_applied
            # first-order model of the inner loop, used by the predictor (Smith-predictor style)
            a_model = a_model + (a_applied - a_model) * (1 - np.exp(-dtc / P_["tau_model"]))
            acc_hist[ah_ptr] = a_model
            ah_ptr = (ah_ptr + 1) % acc_hist.shape[0]
            peak_tilt = np.maximum(peak_tilt, np.abs(cmd_att).max((1, 2)))
            # --- metrics against the reference (true state, airborne part of the show)
            if 2.0 <= t <= T - 2.0:
                e = p - Pr[kc][None]
                err_sq += (e ** 2).sum(-1); err_n += 1
                dtrue = np.linalg.norm(p[:, :, None] - p[:, None, :], axis=-1)[:, iu[0], iu[1]]
                dref = np.linalg.norm(Pr[kc][:, None] - Pr[kc][None, :], axis=-1)[iu]
                pair_err_sq += ((dtrue - dref[None]) ** 2).mean(1)
                minsep = np.minimum(minsep, dtrue.min(1))
            if record and kc % 3 == 0:
                rec["t"].append(t); rec["p"].append(p.copy()); rec["pref"].append(Pr[kc].copy())

        # ---------------- plant ----------------
        att += (cmd_att - att) * (dt / P_["tau_att"])
        thr += (cmd_thr - thr) * (dt / P_["tau_thr"])
        batt = 1.0 - P_["batt_sag"] * t / T
        roll, pitch = att[..., 0], att[..., 1]
        fz = thr * gain * batt
        acc = np.stack([fz * np.cos(roll) * np.sin(pitch), -fz * np.sin(roll),
                        fz * np.cos(roll) * np.cos(pitch) - G], -1)
        # downwash: drone i below drone j inside the wake cylinder
        dxy = np.linalg.norm(p[:, :, None, :2] - p[:, None, :, :2], axis=-1)
        dz = p[:, None, :, 2] - p[:, :, None, 2]          # j above i -> positive
        wake = (dxy < P_["dw_radius"]) & (dz > 0.05) & (dz < P_["dw_depth"])
        acc[..., 2] -= P_["downwash"] * (wake * (1 - dz / P_["dw_depth"])).sum(-1)
        dist += -dist * dt / P_["dist_tau"] + P_["dist_sigma"] * np.sqrt(2 * dt / P_["dist_tau"]) * rng.standard_normal(dist.shape)
        acc += dist - P_["drag"] * v
        v += acc * dt
        p += v * dt
        ground = p[..., 2] < 0
        p[..., 2] = np.where(ground, 0, p[..., 2]); v[..., 2] = np.where(ground, np.maximum(v[..., 2], 0), v[..., 2])
        hptr = (hptr + 1) % hist_len
        hist[hptr] = p

    out = dict(rmse=np.sqrt(err_sq.mean(1) / err_n), rmse_drone=np.sqrt(err_sq / err_n),
               shape_rmse=np.sqrt(pair_err_sq / err_n), minsep=minsep,
               sat=sat_tilt / sat_n, peak_tilt=np.degrees(peak_tilt), jerk_rms=np.sqrt(jerk_sq / sat_n),
               est_rmse=np.sqrt(est_sq / max(est_n, 1)), vel_est_rmse=np.sqrt(vel_sq / max(est_n, 1)), delayed_est_rmse=np.sqrt(dly_sq / max(est_n, 1)))
    if record:
        out["rec"] = {k: np.array(v) for k, v in rec.items()}
    return out
