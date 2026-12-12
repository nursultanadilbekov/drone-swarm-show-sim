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

## Licence

MIT (see `LICENSE`).
