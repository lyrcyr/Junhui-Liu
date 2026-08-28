# Diffusion Network Structure

Last checked: 2026-08-28

This document summarizes the current diffusion policy network used by
`intent_diffusion_xPrediction`, aligned with:

- Config: `intent_diffusion_xPrediction/configs/default.yaml`
- Latest checkpoint checked: `intent_diffusion_xPrediction/outputs/checkpoints/epoch_200.pt`
- Runtime builder: `intent_diffusion_xPrediction/scripts/infer_ddim.py`

## 1. High-Level Summary

The current policy is an x0-prediction 1D conditional diffusion model.

It uses:

1. A force-history condition encoder based on a two-layer TCN.
2. A 1D Conditional U-Net denoiser for future Cartesian delta trajectory actions.
3. A Gaussian diffusion wrapper with a squared-cosine beta schedule.
4. DDIM inference with 1 step by default.

The online policy input is a 500 ms force window, and the model predicts a
1 second future delta-trajectory sequence.

## 2. Current Core Parameters

From `configs/default.yaml` and checkpoint metadata:

| Item | Value |
|---|---:|
| Source data rate | 100 Hz |
| Sample interval | 10 ms |
| History length | 50 steps |
| History duration | 500 ms |
| Prediction length | 100 steps |
| Prediction horizon | 1000 ms |
| Force dimension | 3 |
| Trajectory/action dimension | 3 |
| Axis mode | `joint_xyz` |
| Input mode | `force_delta_force_simple_tcn` |
| TCN feature dimension | 128 |
| Flattened condition dimension | 6400 |
| U-Net down dimensions | `[128, 256, 512]` |
| U-Net kernel size | 3 |
| U-Net GroupNorm groups | 8 |
| Diffusion timestep embedding | 128 |
| Conditioning style | FiLM scale + bias |
| Diffusion training steps | 100 |
| Beta schedule | `squared_cosine` |
| Prediction target | `x0` |
| Loss | `x0_mse` |
| Default DDIM steps | 1 |
| Default DDIM eta | 0.0 |

Checkpoint `epoch_200.pt` stores:

```text
condition_encoder_mode = joint_xyz_force_delta_force6_simple_tcn128_flatten6400_global6400
condition_step_dim = 6400
scheduler.prediction_type = x0
scheduler.loss_type = x0_mse
scheduler.diffusion_steps = 100
scheduler.beta_schedule = squared_cosine
scheduler.ddim_steps = 1
scheduler.ddim_eta = 0.0
```

## 3. Tensor Interface

### Condition Encoder Input

The condition encoder receives:

```text
F  : [B, 50, 3]  normalized force history
dF : [B, 50, 3]  normalized force delta history
```

`F` and `dF` are concatenated along the feature dimension:

```text
sequence : [B, 50, 6]
```

Then the sequence is transposed for Conv1d:

```text
[B, 50, 6] -> [B, 6, 50]
```

### Condition Encoder Output

The TCN returns 128 channels over 50 history steps:

```text
tcn_features : [B, 128, 50]
```

The result is transposed, LayerNorm-normalized per time step, and flattened:

```text
[B, 128, 50] -> [B, 50, 128] -> [B, 6400]
```

This `[B, 6400]` vector is the global condition used by the diffusion U-Net.

### Diffusion Denoiser Input

The U-Net denoiser receives:

```text
sample      : [B, 100, 3]     noisy future action sequence x_t
timestep    : [B]             diffusion timestep
global_cond : [B, 6400]       force-history condition vector
```

Internally, `sample` is rearranged for Conv1d:

```text
[B, 100, 3] -> [B, 3, 100]
```

### Diffusion Denoiser Output

The U-Net returns:

```text
pred_x0 : [B, 100, 3]
```

This is the predicted clean future delta trajectory/action sequence, not
epsilon/noise.

## 4. Condition Encoder Details

Implementation:

- `src/models/condition_encoder.py`
- `src/models/tcn.py`

Current encoder:

```text
Input [B, 6, 50]
  -> TemporalBlock(6 -> 128, kernel=3, dilation=1)
  -> TemporalBlock(128 -> 128, kernel=3, dilation=2)
  -> transpose to [B, 50, 128]
  -> LayerNorm(128)
  -> flatten to [B, 6400]
```

Each `TemporalBlock` contains:

```text
Conv1d(in_ch -> out_ch, kernel=3, dilation=d, padding=(k-1)*d)
ReLU
crop back to original sequence length
Conv1d(out_ch -> out_ch, kernel=3, dilation=d, padding=(k-1)*d)
ReLU
crop back to original sequence length
residual add
```

If input and output channels differ, the residual branch uses a `1x1` Conv1d.
Otherwise it uses identity.

Important note: this current encoder uses `SimpleTCN`, not the older
weight-normalized/dropout `TCN` class also present in `tcn.py`.

## 5. Conditional U-Net Details

Implementation:

- `src/models/conditional_unet1d.py`
- `src/models/conv1d_components.py`
- `src/models/positional_embedding.py`

### Global Conditioning Vector

The timestep embedding is:

```text
SinusoidalPosEmb(128)
Linear(128 -> 512)
Mish
Linear(512 -> 128)
```

It is concatenated with the condition encoder output:

```text
timestep_feature : [B, 128]
condition        : [B, 6400]
global_feature   : [B, 6528]
```

Every conditional residual block receives this `[B, 6528]` vector.

### Conv Block

The basic Conv1d block is:

```text
Conv1d(kernel=3, padding=1)
GroupNorm(num_groups=8)
Mish
```

### Conditional Residual Block

Each conditional residual block has:

```text
Conv1dBlock(in_channels -> out_channels)
FiLM conditioning from global_feature
Conv1dBlock(out_channels -> out_channels)
Residual add
```

Because `cond_predict_scale=true`, the condition projection predicts both
scale and bias:

```text
Mish
Linear(6528 -> 2 * out_channels)
```

The modulation is:

```text
out = scale * out + bias
```

If channel dimensions differ, the residual path uses a `1x1` Conv1d.

### U-Net Channel Layout

Configured channel widths:

```text
all_dims = [3, 128, 256, 512]
```

Down path:

```text
Level 0:
  ResBlock(3 -> 128)
  ResBlock(128 -> 128)
  Downsample1d(128), stride=2

Level 1:
  ResBlock(128 -> 256)
  ResBlock(256 -> 256)
  Downsample1d(256), stride=2

Level 2:
  ResBlock(256 -> 512)
  ResBlock(512 -> 512)
  Identity
```

Middle:

```text
ResBlock(512 -> 512)
ResBlock(512 -> 512)
```

Up path:

```text
Level 0:
  concat skip, channels 512 + 512 = 1024
  ResBlock(1024 -> 256)
  ResBlock(256 -> 256)
  Upsample1d(256), stride=2

Level 1:
  concat skip, channels 256 + 256 = 512
  ResBlock(512 -> 128)
  ResBlock(128 -> 128)
  Upsample1d(128), stride=2

Level 2:
  concat skip, channels 128 + 128 = 256
  ResBlock(256 -> 128)
  ResBlock(128 -> 128)
  Identity
```

Final projection:

```text
Conv1dBlock(128 -> 128)
Conv1d(128 -> 3, kernel=1)
```

The output is rearranged back:

```text
[B, 3, H] -> [B, H, 3]
```

For the current `pred_len=100`, the temporal sizes are approximately:

```text
100 -> 50 -> 25 -> 25 -> 50 -> 100 -> 100
```

The implementation crops skip tensors to the minimum temporal length when an
upsampled tensor and its skip connection differ by one or more samples.

## 6. Diffusion Wrapper

Implementation:

- `src/models/diffusion.py`
- `src/trainers/scheduler.py`
- `src/trainers/evaluation.py`

The forward noising process is:

```text
x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise
```

The denoiser directly predicts clean `x0`:

```text
pred_x0 = denoiser(x_t, t, global_cond)
loss = mean((x0 - pred_x0) ** 2)
```

This project explicitly rejects non-`x0` checkpoint objectives at load time.
Older epsilon-prediction checkpoints are incompatible with the current code.

The default beta schedule is squared cosine:

```text
diffusion_steps = 100
cosine_s = 0.008
max_beta = 0.999
```

For the checked config/checkpoint, the first and last beta values are roughly:

```text
beta[0]  = 0.0006312728
beta[-1] = 0.9990000129
```

## 7. DDIM Inference Path

Default inference uses:

```text
ddim_steps = 1
eta = 0.0
```

The DDIM sampler:

1. Starts from Gaussian noise `x`.
2. Builds timesteps with `linspace(total_timesteps - 1, 0, ddim_steps)`.
3. Calls the U-Net to predict `x0`.
4. Converts `x0` to epsilon only for the DDIM update equation.
5. With `ddim_steps=1`, returns essentially one learned denoising jump from the
   noisiest endpoint to the predicted clean action sequence.

## 8. Parameter Counts

Measured by instantiating the current config on CPU and loading `epoch_200.pt`:

| Module | Parameters |
|---|---:|
| Condition encoder | 151,424 |
| Diffusion wrapper total | 60,148,739 |
| U-Net denoiser | 60,148,739 |
| Total policy network | 60,300,163 |

The diffusion wrapper itself mainly stores buffers for the schedule; trainable
parameters are in the U-Net denoiser.

## 9. Current Checkpoint Compatibility

The checked latest strategy checkpoint is structurally compatible with the
current config:

```text
checkpoint: intent_diffusion_xPrediction/outputs/checkpoints/epoch_200.pt
epoch: 200
condition_dim: 6400
global_cond_dim: 6400
prediction_type: x0
loss_type: x0_mse
```

The runtime builder in `scripts/infer_ddim.py` constructs:

```text
ConditionEncoder(...)
ConditionalUnet1D(...)
GaussianDiffusion1D(...)
```

with the same dimensions and objective stored in the checkpoint.

## 10. Practical Interpretation

This model is not predicting absolute TCP positions directly. It predicts a
future sequence of normalized/denormalized 3D delta actions. The online policy
then integrates these deltas relative to its current command anchor before
sending trajectory commands.

The condition vector keeps the full 50-step temporal force history by flattening
all TCN features. It does not mean-pool over time. That makes the U-Net receive
a large global context vector (`6400`) that preserves coarse temporal order from
the force and force-delta history.

The current strategy is therefore best described as:

```text
force history + force-delta history
  -> SimpleTCN temporal feature extractor
  -> flattened global condition
  -> FiLM-conditioned 1D U-Net
  -> x0 diffusion prediction of future 3D delta actions
  -> DDIM-1 online inference
```

