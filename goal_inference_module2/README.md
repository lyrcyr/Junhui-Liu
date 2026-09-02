# Goal Inference Module 2

This directory is intentionally separated from `../intent_diffusion_xPrediction`,
which remains the Module 1 diffusion project.

Shared cross-module helpers live in `../intent_shared`. Module 2 scripts use that
bridge to load frozen Module 1 checkpoints, run DDIM, and reuse the existing
action denormalizer. Module 1 is responsible for converting the 500 ms force
history into denormalized future Cartesian increments:

```text
pred_delta_m [B, T_pred, 3]
```

Module 2 simple V1 only learns:

```text
Module 1 predicted trajectory + candidate goal unit direction -> instant goal probability
```

It does not receive Module 1 `[B,50,128]` force features, absolute TCP position,
goal distance, or hand-crafted distance geometry. `pred_delta_m` is converted to
relative future positions with `torch.cumsum(pred_delta_m, dim=1)`, uniformly
downsampled to 10 trajectory points, divided by the configured trajectory
position scale, flattened, and scored against each candidate goal direction by a
shared tiny MLP.

`GoalBeliefTracker` is deliberately separate from training. It is not learned by
Module 2. GoalNet outputs the current-frame probability `p_t`; the online belief
tracker initializes uniformly over valid goals and then applies probability EMA:

```text
b_t = (1 - alpha) b_{t-1} + alpha p_t
```

Typical flow after real goal data is collected:

Raw admittance collection defaults to `data/raw_admittance`. One program run
creates one target folder; every force-active demonstration segment is saved as
a separate `segment_*.txt` file. The Module 2 force input is the force actually
used by admittance control:
`control_fx_N`, `control_fy_N`, `control_fz_N`.

`fx_N`, `fy_N`, `fz_N` are kept as calibrated wrench diagnostics, but they are
not the default model input.

1. Implement the final raw data schema in `src/datasets/goal_dataset.py`.
2. Fill `configs/goal_inference.yaml`:
   - `goal_data.raw_root` or manifests
   - `goal_definition.fixed_goals` or `goal_definition.goal_file`
   - optionally `module1.checkpoint_path`; if null, the latest compatible
     Module 1 checkpoint is resolved automatically
3. Train Module 2 with one command:

```bash
python goal_inference_module2/scripts/train_goal_inference.py
```

If the cache is missing, the training script builds it first. To force rebuilding:

```bash
python goal_inference_module2/scripts/train_goal_inference.py --rebuild-cache
```
