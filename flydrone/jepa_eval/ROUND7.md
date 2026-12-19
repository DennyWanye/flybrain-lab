# Round 7: Bio-Inspired Wide-Angle Compound Eye & Monocular Look-Where-You-Go Active Perception

Branch: `exp/fly-jepa-round7` (branched cleanly from frozen Round 6 commit `015533f`; `main` and Rounds 1–6 core files are 100% untouched).

## Research Questions (Addressing Round 6 Primary Contradiction #1: Perception Aperture Decoupled from Motion)

1. **Direction A (R7-1 · Bio-Inspired Wide-Angle Compound Eye)**:
   - Under identical zero-prior `GWMNavR7` (mean-filtered sub-cell occupancy, online causal AR(2) harmonic system identification, velocity-frame anisotropic contingency-aware MPC) and identical sensor range (`1.55m`), depth noise (`sigma=0.018m`), and drop rate (`8%`), compare `100°` (`±50°`, 81 rays) vs `180°` (`±90°`, 145 rays) vs `270°` (`±135°`, 217 rays, exact `1.25°/ray` ommatidial density) on:
     - **E1**: Dynamic crossing (`randphase` 90 rooms + `shifted` out-of-prior 60 rooms = 150 rooms)
     - **E2**: Unknown static occluded room search (`unseen kind=4`, 120 rooms, balanced L0/L1/L2)
     - **E3**: Unknown dynamic mixed room (`dynamic kind=5`, 90 rooms, balanced L0/L1/L2)
   - Quantify blind-spot rear-end collision elimination and the shift in Fly action prior (`B - G`) net synergy as FOV widens.

2. **Direction B (R7-2 · Monocular `±50°` Look-Where-You-Go Active Perception + Occlusion-Aware Dynamic Risk Field)**:
   - Keeping monocular `±50°` hardware unchanged, jointly optimize discrete body yaw (`cmd=7/8`, `±30°`, `0.7s`) with travel direction, unobserved frontier info gain, clearance-gated tight-passage unwinding, and a causal time-decaying occlusion uncertainty risk field (`last_seen_k`) inside multi-step MPC (`LWYG_NoRisk` vs `LWYG_Risk`).
   - Strictly paired on the exact same 120 E2 rooms and 90 E3 rooms against BOTH exact Round 6 `GWMNav` (`R6_100`) and Round 7 yaw-locked `100°` (`R7_100`).

## Anti-Leakage & Verification Guarantees
- Zero runtime ground-truth room coordinates, obstacle schedules, wall bounds, or future peeking in `r7_nav.py`.
- All 520 Round 7 room keys (`dev` 120 / `smoke` 40 / `full` 360) are strictly mutually exclusive and strictly `> 20,000,000 > R6_MAX_KEY (17,972,299)`, enforced by `r7_scenes.verify_disjoint()`.
- Every single episode is independently verified at 120 Hz (`< 1e-7`) by `r7_audit.audit_r7` from discrete decisions alone.
- All main metrics and contrasts use 10,000-resample paired Bootstrap 95% CIs strictly by independent room (`r7_report.py`).

## Reproduction Commands
```bash
export R="/Users/taiwan/PROJECTS/证据/T099-果蝇大脑/plans/果蝇-JEPA-低速模拟/run"
export PYTHONPATH="$R/deps:/Users/taiwan/PROJECTS/flyjepa-sim-round7"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# 10-room pilot (smoke: 40 rooms, 1,100 episodes)
python -m flydrone.jepa_eval.r7_run_e1 smoke
python -m flydrone.jepa_eval.r7_run_e2 smoke
python -m flydrone.jepa_eval.r7_run_e3 smoke
python -m flydrone.jepa_eval.r7_report smoke

# Full formal run (360 rooms, 10,050 episodes: E1 150x25 + E2 120x30 + E3 90x30; supports offset/stride sharding)
python -m flydrone.jepa_eval.r7_run_e1 full <offset> <stride>
python -m flydrone.jepa_eval.r7_run_e2 full <offset> <stride>
python -m flydrone.jepa_eval.r7_run_e3 full <offset> <stride>
python -m flydrone.jepa_eval.r7_report full
```
