[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25116217.svg)](https://doi.org/10.5281/zenodo.25116217)

# Swarm-of-drones motion performance from 3D design simulation

Code and data for the preprint **"Developing Swarm-of-Drones Motion Performance Based on 3D Design Simulation: A Low-Cost Pipeline for Off-the-Shelf FPV Quadrotors"** (Adilbekov Nursultan, Ala-Too International University, 2026).

The simulator evaluates a pipeline in which unmodified Betaflight/ExpressLRS FPV "whoop" drones perform a show designed as 3D keyframes. A ground computer closes the position loop from external cameras and sends angle-mode commands over one ELRS link per drone.

## Files

| File | Purpose |
| --- | --- |
| `planner.py` | Keyframe formations, Hungarian assignment, rest-to-rest minimum-snap transitions |
| `simulator.py` | Closed-loop model: angle-mode lag, CRSF quantisation, camera noise/latency/dropouts, battery sag, downwash, separation layer |
| `experiments.py` | Experiments 1-3 and 5 (nominal show, latency x noise sweep, trajectory type, tempo) -> `results.json` |
| `e4.py` | Experiment 4 (one drone desynchronised, separation layer on/off) -> adds to `results.json` |
| `figs.py` | Figures 2-5 in `fig/` |
| `blender_export.py` | Run inside Blender: exports the animated drones to a keyframe CSV |
| `run_show.py` | Checks and simulates a show from a keyframe CSV |
| `examples/demo_show.csv` | The paper's show as a keyframe CSV (gives exactly the same trajectories) |
| `examples/make_demo_blend.py` | Builds a `.blend` from a keyframe CSV (example of the expected Blender layout) |
| `tests/` | Tests (`python -m pytest tests`) |
| `results.json` | All numbers reported in the paper |
| `rec_nominal.npz`, `rec_linear.npz` | Recorded trajectories used for Figure 3 |

## Reproduce

```bash
pip install -r requirements.txt
python experiments.py   # about 40 s on two CPU cores
python e4.py            # about 1 min
python figs.py
```

All vehicle, camera and radio parameters are **assumptions** (see `PARAMS` in `simulator.py`); no hardware results are included.

## Designing a show in Blender

1. Put one object per drone (an Empty or a small sphere) in a collection named **Drones**. Blender units are metres, Z is up.
2. Keyframe their locations. A normal keyframe is a formation the drones reach and stop at. A **Breakdown** keyframe (Dope Sheet → `R` → Breakdown) is a point they pass through without stopping, e.g. points on an arc. Two keyframes with the same positions make a hold. A timeline marker on a keyframe names the formation.
3. Export:

   ```bash
   blender show.blend --background --python blender_export.py -- --out show.csv
   ```

   (or open `blender_export.py` in Blender's Text Editor and press *Run Script*; it writes `show.csv` next to the `.blend`). Positions are taken in world coordinates, so parents and constraints work too; add `--sample-step N` to also export every N-th frame between keyframes (for motion along a curve without keyframes).
4. Check and simulate:

   ```bash
   python run_show.py show.csv --plot show.png
   ```

   It prints the planned peak speed, tilt and closest pair with warnings (too fast, too close), then the simulated tracking error. Only the keyframe positions and times come from Blender: the paths between them are re-planned as minimum-snap curves, and drones may be reassigned between formations (Hungarian, ties keep the designer's identities; `--no-reassign` turns it off).

CSV format (one row per drone per keyframe): `t,drone,x,y,z[,type][,label]`, with `type` = `key` (default) or `via`. In Python: `Show.from_csv("show.csv")`.

To try it without drawing anything: `blender --background --python examples/make_demo_blend.py` builds `examples/demo_show.blend` from the paper's show.

## Licence

MIT (see `LICENSE`).
