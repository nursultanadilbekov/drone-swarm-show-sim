"""Export a drone show animated in Blender to the keyframe CSV read by planner.py.

Each drone is one object (an Empty or a small mesh) in a collection named "Drones"
(change with --collection). Animate the objects' locations as usual:

  * a normal keyframe ('Keyframe' type)  -> a formation the drones reach and stop at
  * a 'Breakdown' keyframe (R key in the Dope Sheet -> Keyframe Type -> Breakdown)
                                         -> a point the drones pass through without stopping
  * a timeline marker at a keyframe      -> name of that formation (shown in plots)

Positions are read in world coordinates (metres, Z up) after Blender evaluates the
scene, so parents, constraints and Follow Path also work. For motion that has no
keyframes of its own (e.g. along a curve) add --sample-step N: every N frames between
keyframes is exported as a pass-through ('via') point.

Run from a terminal:
    blender show.blend --background --python blender_export.py -- --out show.csv
or paste into Blender's Text Editor and press Run Script (writes show.csv next to the .blend).

Then:  python run_show.py show.csv
"""
import argparse
import csv
import os
import sys

import bpy


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blend", default=None,
                    help="open this .blend first (only needed when run with the `bpy` Python package)")
    ap.add_argument("--out", default=None, help="output CSV (default: <blend name>.csv)")
    ap.add_argument("--collection", default="Drones", help="collection that holds the drones")
    ap.add_argument("--sample-step", type=int, default=0,
                    help="also export every N-th frame between keyframes as a 'via' point (0 = off)")
    return ap.parse_args(argv)


def drone_objects(collection_name):
    coll = bpy.data.collections.get(collection_name)
    if coll is not None:
        objs = list(coll.all_objects)
    else:  # fall back to objects named Drone...
        objs = [o for o in bpy.context.scene.objects if o.name.lower().startswith("drone")]
    if not objs:
        raise SystemExit(f"No drones found: make a collection '{collection_name}' "
                         "or name the objects Drone.001, Drone.002, ...")
    return sorted(objs, key=lambda o: o.name)


def location_fcurves(obj):
    """F-curves that animate the object's location (Blender 4.4+ slotted actions and older)."""
    ad = obj.animation_data
    if ad is None or ad.action is None:
        return []
    action = ad.action
    curves = None
    slot = getattr(ad, "action_slot", None)
    if slot is not None:
        try:
            from bpy_extras import anim_utils
            bag = anim_utils.action_get_channelbag_for_slot(action, slot)
            curves = list(bag.fcurves) if bag is not None else []
        except (ImportError, AttributeError):
            curves = None
    if curves is None:
        curves = list(getattr(action, "fcurves", []))
    return [fc for fc in curves if fc.data_path in ("location", "delta_location")]


def collect_frames(objs):
    """{frame: 'key' | 'via'} from the drones' location keyframes."""
    frames = {}
    for obj in objs:
        for fc in location_fcurves(obj):
            for kp in fc.keyframe_points:
                f = int(round(kp.co[0]))
                kind = "via" if kp.type == "BREAKDOWN" else "key"
                if frames.get(f) != "key":
                    frames[f] = kind
    return frames


def main():
    args = parse_args()
    if args.blend:
        bpy.ops.wm.open_mainfile(filepath=args.blend)
    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    objs = drone_objects(args.collection)
    frames = collect_frames(objs)
    if not frames:  # nothing keyframed (e.g. constraints only): use the scene range
        frames = {scene.frame_start: "key", scene.frame_end: "key"}
    first, last = min(frames), max(frames)
    frames[first] = frames[last] = "key"
    if args.sample_step > 0:
        for f in range(first, last, args.sample_step):
            frames.setdefault(f, "via")
    markers = {m.frame: m.name for m in scene.timeline_markers}

    out = args.out
    if out is None:
        base = bpy.path.basename(bpy.data.filepath) or "show.blend"
        folder = os.path.dirname(bpy.data.filepath) or os.getcwd()
        out = os.path.join(folder, os.path.splitext(base)[0] + ".csv")

    frame_before = scene.frame_current
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["t", "drone", "x", "y", "z", "type", "label"])
        for f in sorted(frames):
            scene.frame_set(f)
            t = (f - first) / fps
            for obj in objs:
                x, y, z = obj.matrix_world.translation
                w.writerow([f"{t:.6f}", obj.name, f"{x:.6f}", f"{y:.6f}", f"{z:.6f}",
                            frames[f], markers.get(f, "")])
    scene.frame_set(frame_before)
    nkey = sum(v == "key" for v in frames.values())
    print(f"Exported {len(objs)} drones, {nkey} keyframes + {len(frames) - nkey} via points "
          f"({(last - first) / fps:.1f} s at {fps:g} fps) -> {out}")


if __name__ == "__main__":
    main()
