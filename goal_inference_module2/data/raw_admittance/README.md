# Raw Admittance Data

This directory is the default output root for admittance demonstrations used by
Module 2.

Each program run creates one target-point folder:

```text
target_YYYYMMDD_HHMMSS/
  ur7e_initial_state.json
  ur7e_initial_state.txt
  segment_000.txt
  segment_000.png
  segment_000_trajectory.png
  segment_001.txt
  segment_001.png
  segment_001_trajectory.png
  ...
```

Each segment starts at the first sample where the admittance control force is
nonzero and stops when the operator presses Space. Different demonstrations for
the same target point are stored as different `segment_*.txt` files; they are
not appended into one long trajectory.

For Goal Inference, use these columns from each `segment_*.txt`:

```text
force = [control_fx_N, control_fy_N, control_fz_N]
tcp   = [tcp_x_m, tcp_y_m, tcp_z_m]
```

The raw calibrated wrench columns `[fx_N, fy_N, fz_N, tx_Nm, ty_Nm, tz_Nm]`
are useful diagnostics, but they are not the default Module 2 force input.
