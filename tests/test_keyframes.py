"""Tests for the keyframe CSV / Blender import.   Run:  python -m pytest tests"""
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from planner import Show, load_keyframes_csv, save_keyframes_csv  # noqa: E402
import simulator as S  # noqa: E402


def _same_reference(a, b, tol=1e-6):
    assert a.N == b.N and abs(a.T - b.T) < tol
    ts = np.linspace(-0.5, a.T + 0.5, 2001)
    for x, y in zip(a.sample(ts), b.sample(ts)):
        assert np.abs(x - y).max() < 1e-5


@pytest.mark.parametrize("mode", ["minsnap", "linear"])
def test_builtin_show_round_trips_through_csv(tmp_path, mode):
    ref = Show(mode)
    path = tmp_path / "show.csv"
    save_keyframes_csv(path, ref.names, ref.timeline())
    _same_reference(ref, Show.from_csv(path, mode=mode))


def test_demo_csv_matches_builtin_show():
    _same_reference(Show(), Show.from_csv(os.path.join(ROOT, "examples", "demo_show.csv")))


def _write(path, text):
    path.write_text(text.strip() + "\n")
    return path


def test_hold_via_and_three_drones(tmp_path):
    p = _write(tmp_path / "s.csv", """
t,drone,x,y,z,type,label
0,A,0,0,0,key,ground
0,B,1,0,0,key,ground
0,C,2,0,0,key,ground
3,A,0,0,1,key,up
3,B,1,0,1,key,up
3,C,2,0,1,key,up
5,A,0,0,1,key,
5,B,1,0,1,key,
5,C,2,0,1,key,
7,A,0,1,1.5,via,
7,B,1,1,1.5,via,
7,C,2,1,1.5,via,
9,A,0,0,0,key,down
9,B,1,0,0,key,down
9,C,2,0,0,key,down
""")
    sh = Show.from_csv(p)
    assert sh.N == 3 and sh.T == pytest.approx(9.0)
    assert [s[3] for s in sh.segments] == ["move", "hold", "move"]
    P, V, _ = sh.ref(7.0)
    assert P[:, 1] == pytest.approx([1, 1, 1], abs=1e-9) and np.abs(V[:, 1]).max() > 0   # passes through, no stop
    P, V, _ = sh.ref(4.0)
    assert P[:, 2] == pytest.approx([1, 1, 1]) and not V.any()                            # hold
    r = S.simulate(sh, [0.04] * 2, [0.01] * 2, [1, 2], comp=False)
    assert r["rmse"].shape == (2,) and r["rmse"].max() < 0.1


def test_reassignment_swaps_crossing_drones(tmp_path):
    p = _write(tmp_path / "s.csv", """
t,drone,x,y,z
0,A,0,0,1
0,B,1,0,1
4,A,1,0,1
4,B,0,0,1
""")
    assert np.allclose(Show.from_csv(p).ref(4.0)[0], [[0, 0, 1], [1, 0, 1]])            # nobody moves
    assert np.allclose(Show.from_csv(p, reassign=False).ref(4.0)[0], [[1, 0, 1], [0, 0, 1]])


@pytest.mark.parametrize("body, msg", [
    ("t,drone,x,y\n0,A,0,0", "header"),
    ("t,drone,x,y,z\n0,A,0,0,0\n0,B,1,0,0\n2,A,0,0,1", "drone set"),
    ("t,drone,x,y,z\n0,A,0,0,0\n0,A,1,0,0", "twice"),
    ("t,drone,x,y,z,type\n0,A,0,0,0,key\n1,A,0,0,1,jump", "type"),
])
def test_bad_csv_is_explained(tmp_path, body, msg):
    with pytest.raises(ValueError, match=msg):
        load_keyframes_csv(_write(tmp_path / "bad.csv", body))


def test_check_flags_too_fast_transition(tmp_path):
    p = _write(tmp_path / "s.csv", "t,drone,x,y,z\n0,A,0,0,1\n1,A,3,0,1")
    w = " ".join(Show.from_csv(p).check()["warnings"])
    assert "speed" in w and "tilt" in w


def test_blender_export(tmp_path):
    """Builds a .blend from the demo CSV, exports it again with blender_export.py."""
    pytest.importorskip("bpy")
    blend, out = tmp_path / "demo.blend", tmp_path / "out.csv"
    run = lambda *a: subprocess.run([sys.executable, *a], check=True, capture_output=True, cwd=tmp_path)
    run(os.path.join(ROOT, "examples", "make_demo_blend.py"), "--",
        os.path.join(ROOT, "examples", "demo_show.csv"), str(blend), "50")
    run(os.path.join(ROOT, "blender_export.py"), "--", "--blend", str(blend), "--out", str(out))
    names, tl = load_keyframes_csv(out)
    _, ref = load_keyframes_csv(os.path.join(ROOT, "examples", "demo_show.csv"))
    assert len(tl) == len(ref) and [k["kind"] for k in tl] == [k["kind"] for k in ref]
    for a, b in zip(tl, ref):
        assert abs(a["t"] - b["t"]) <= 0.5 / 50 + 1e-9          # times rounded to frames
        assert np.abs(a["P"] - b["P"]).max() < 1e-5
    assert tl[1]["label"] == "take-off line"
