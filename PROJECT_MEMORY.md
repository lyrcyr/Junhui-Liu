# UR7e Project Memory

This document records the current working assumptions and implementation state before the conversation is archived.

## Repository Layout

- `admittance_data_collection/`: original admittance-control data collection scripts.
- `policy_following_scripts/`: online policy-following scripts for UR7e.
- `intent_diffusion_xPrediction/`: intent diffusion model code, configs, checkpoints, and evaluation utilities.
- `logs/admittance_collection/`: admittance data collection logs.
- `logs/policy_following/`: policy-following logs, predictions, rejected policy outputs, and plots.

## Main Runtime Commands

Admittance data collection:

```bash
python admittance_data_collection/run_ur7e_joint_angle_stream.py
```

Policy following:

```bash
/home/rcir/miniconda3/envs/initentDiffusion/bin/python policy_following_scripts/run_ur7e_policy_following.py
```

`--overlap-ms 50.0` does not need to be passed explicitly because the default is already 50 ms.

## Current Policy-Following Timing

- URScript / servo layer: 2 ms command period, 500 Hz.
- Policy sampling: every 5 servo samples, so 10 ms per policy point.
- Model input history: 10 policy points, 100 ms.
- Model output: 20 policy points, 200 ms.
- Policy block length: 20 points, 200 ms.
- Overlap stitching: default `--overlap-ms 50.0`, which is 5 policy points.
- Next inference launch interval: `track_points - overlap_points = 15` policy points, so 150 ms.

The runtime printout includes the policy block length, overlap duration, launch interval, and servo command frequency.

## Current Online Policy Semantics

- Force input to the policy is `control_fx/control_fy/control_fz`, after deadband and compliance smoothing.
- Current condition input to the diffusion policy is force `F` plus force delta `delta F` only. Historical trajectory delta `delta x` has been removed from the condition input.
- The model action/output remains future trajectory delta `delta x`.
- If the force is in the deadband and all control force values are zero, the model is not called. The robot holds the current actual TCP position.
- Policy position input history is the actual TCP feedback position sampled at 10 ms.
- New policy output is anchored on the expected sent-command position at the policy boundary, not on actual TCP feedback. This keeps the expected target stream continuous and avoids injecting tracking error/noise into the stitched target.
- New inference results are not loaded immediately when they return. They are held as `pending_prediction` and loaded only at the next 10 ms policy boundary.

## 50 ms Overlap Stitching

The policy follower now performs a 50 ms overlap blend at plan switches:

- The next inference is launched when the current plan has sent 15 of 20 policy points.
- When the new plan is loaded, the first 5 policy targets are blended against the old plan's remaining targets.
- Blend weights are linear:
  - 20% new + 80% old
  - 40% new + 60% old
  - 60% new + 40% old
  - 80% new + 20% old
  - 100% new
- The safety check still runs on the blended command delta, so policy command speed and displacement limits still apply.

Relevant implementation: `RollingTracker` in `policy_following_scripts/run_ur7e_policy_following.py`.

## Current Control Structure

The design is strictly layered:

```text
Policy layer
  10 ms policy points, rolling inference, overlap stitching
      ↓
Trajectory cache and interpolation
  10 ms policy target split into five 2 ms waypoints
      ↓
URScript execution layer
  500 Hz position + inverse kinematics + joint servoj
```

The URScript communication loop does not block forever on `socket_read_ascii_float`; it uses a short timeout and a separate high-frequency servo thread keeps tracking the latest target.

## Safety / Return Behavior

- TCP speed limit protection remains in URScript.
- Python-side policy command displacement and policy command speed checks remain active.
- Rejected policy predictions are logged in `rejected_policy_predictions.txt`.
- On Python Ctrl+C, Python safety exception, or URScript safety error, the system waits for URScript to stop tracking, waits 2 s, and returns to the program-start initial joint position.

## Plotting Rules

All plots containing a 3D TCP trajectory should also include an XY plane projection.

Already updated:

- `logs/admittance_collection/.../ur7e_joint_force_trajectory.png`
- `admittance_data_collection/plot_random_trajectory_windows.py`
- `logs/policy_following/.../interaction_trajectory.png`
- `inference_200ms_tracking_comparison.png`
- `force_active_1s_delta_x_windows.png`

Strategy-following plots mark policy switches with vertical dotted lines on time plots and colored switch markers on 3D/XY plots.

Recent comparison image:

```text
logs/xy_projection_policy_vs_admittance_20260721_152724_153053.png
```

It overlays the XY projection of:

- `logs/policy_following/ur7e_policy_session_20260721_152724/interaction_trajectory.png`
- `logs/admittance_collection/ur7e_session_20260721_153053/ur7e_joint_force_trajectory.png`

## Important Files

- `policy_following_scripts/run_ur7e_policy_following.py`
- `policy_following_scripts/ur7e_policy_following.script`
- `admittance_data_collection/run_ur7e_joint_angle_stream.py`
- `admittance_data_collection/plot_random_trajectory_windows.py`
- `README.md`

## Notes For Future Continuation

- Do not change the policy/inference mechanism without asking first.
- If optimizing inference, ask before adding new mechanisms.
- Preserve the deadbanded-force mechanism and safety framework.
- Preserve expected-position continuity when stitching policy targets.
- If changing policy timing, keep track of the relationship among:
  - model output length,
  - `--track-points`,
  - `--overlap-ms`,
  - policy sample stride,
  - launch interval.
