"""Build a Blender scene (examples/demo_show.blend) from a keyframe CSV.

Shows how a show should be laid out in Blender for blender_export.py: one Empty per
drone in a "Drones" collection, 'key' rows as normal keyframes, 'via' rows as
Breakdown keyframes, formation names as timeline markers. Times are rounded to frames.

    blender --background --python examples/make_demo_blend.py -- [in.csv] [out.blend] [fps]
(or run with Python where the `bpy` package is installed: pip install bpy)
"""
import csv
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
src = argv[0] if len(argv) > 0 else os.path.join(HERE, "demo_show.csv")
dst = argv[1] if len(argv) > 1 else os.path.join(HERE, "demo_show.blend")
fps = int(argv[2]) if len(argv) > 2 else 50

rows = list(csv.DictReader(open(src, newline="", encoding="utf-8")))
names = sorted({r["drone"] for r in rows})

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps, scene.render.fps_base = fps, 1.0
scene.unit_settings.system = "METRIC"
coll = bpy.data.collections.new("Drones")
scene.collection.children.link(coll)

objs = {}
for n in names:
    ob = bpy.data.objects.new(n, None)
    ob.empty_display_type = "SPHERE"
    ob.empty_display_size = 0.04          # ~ a 75 mm whoop
    coll.objects.link(ob)
    objs[n] = ob

last = 0
for r in rows:
    f = 1 + round(float(r["t"]) * fps)
    ob = objs[r["drone"]]
    ob.location = (float(r["x"]), float(r["y"]), float(r["z"]))
    ob.keyframe_insert("location", frame=f)
    last = max(last, f)

for ob in objs.values():
    fcs = []
    ad = ob.animation_data
    try:
        from bpy_extras import anim_utils
        fcs = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot).fcurves
    except (ImportError, AttributeError):
        fcs = ad.action.fcurves
    vias = {1 + round(float(r["t"]) * fps) for r in rows if r.get("type") == "via"}
    for fc in fcs:
        for kp in fc.keyframe_points:
            if int(round(kp.co[0])) in vias:
                kp.type = "BREAKDOWN"

seen = set()
for r in rows:
    f = 1 + round(float(r["t"]) * fps)
    if r.get("label") and f not in seen and r.get("type", "key") == "key":
        scene.timeline_markers.new(r["label"], frame=f)
        seen.add(f)

scene.frame_start, scene.frame_end = 1, last
bpy.ops.wm.save_as_mainfile(filepath=dst)
print(f"{len(names)} drones, frames 1-{last} at {fps} fps -> {dst}")
