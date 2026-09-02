# Robot Goal Diffusion Module 3

Independent Module 3 for training a goal-conditioned robot trajectory diffusion policy:

```text
[Delta X_history, G - X_history] -> SimpleTCN -> Conditional 1D U-Net -> Delta X_future
```

This module does not call Module 1 or Module 2 during training. It reads Module 2's complete raw admittance demonstrations from `../goal_inference_module2/data/raw_admittance` and uses the ground-truth goal from `goal_coordinates.json`.

## Data Contract

Each training sample is cut from one complete raw demonstration. Splits are made at demonstration/segment level before sliding windows are generated, so neighboring windows from the same demonstration cannot leak across train/val/test.

For a current index `t`, Module 3 reads `hist_len + 1` TCP positions:

```text
X[t-hist_len], ..., X[t]
```

and constructs true history displacement:

```text
Delta X_history[k] = X[k] - X[k-1]
```

No artificial zero delta is inserted. Goal conditioning is per timestep:

```text
condition_input = cat([Delta X_history, G_GT - X_history], dim=-1)
```

The network never receives absolute TCP position, absolute goal position, goal ID embeddings, workspace ID, force, or Module 2 belief. `goal_position` and `goal_id` are saved only as metadata.

Near-goal samples are retained. If the remaining demonstration has fewer than `pred_len` future positions, the absolute TCP future is padded with the terminal pose first, then future deltas are computed. This naturally yields zero deltas after the terminal pose.

## Normalization

Module 3 computes its own train-only std-only normalization:

```text
x_norm = x / (std + eps)
```

It saves separate `robot_delta_std`, `goal_relative_std`, and `action_std`. Validation and test reuse train stats. Std-only scaling preserves physical zero, so a zero delta remains zero after normalization.

## Diffusion Objective

The denoiser predicts the clean future trajectory delta `x0`, not epsilon or velocity. In config, `prediction_type: x0` is used. If a future diffusers-style config says `sample`, that means x0/clean-sample prediction in this project.

The only training loss is:

```python
loss = F.mse_loss(pred_x0, target_x0)
```

No smoothness, endpoint, goal-distance, acceleration, jerk, KL, contrastive, or auxiliary loss is used.

## Commands

From the Module 3 directory:

```bash
cd /home/rcir/Data_Disk/ljh/Ur7e/robot_goal_diffusion_module3
python scripts/build_dataset.py --config configs/default.yaml
python scripts/train.py --config configs/default.yaml
python scripts/eval.py --config configs/default.yaml --checkpoint outputs/checkpoints/best.pt --split test
```

Quick smoke run:

```bash
cd /home/rcir/Data_Disk/ljh/Ur7e/robot_goal_diffusion_module3
python scripts/train.py --config configs/smoke.yaml --build-cache
python scripts/eval.py --config configs/smoke.yaml --checkpoint outputs/checkpoints_smoke/best.pt --split test
```

Unit tests:

```bash
cd /home/rcir/Data_Disk/ljh/Ur7e
pytest robot_goal_diffusion_module3/tests
```

