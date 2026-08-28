import numpy as np
import torch
from torch.utils.data import Dataset


def normalize_array(array, mean, std):
    # Scale-only normalization preserves the physical zero point.
    # ``mean`` remains an argument for checkpoint/API compatibility.
    return array / std


def denormalize_array(array, mean, std):
    return array * std


def normalize_linear(array, data_min, data_max, eps=1e-6):
    scale = np.maximum(data_max - data_min, eps)
    return 2.0 * (array - data_min) / scale - 1.0


def denormalize_linear(array, data_min, data_max):
    return (array + 1.0) * 0.5 * (data_max - data_min) + data_min


def to_previous_delta(array):
    delta = np.zeros_like(array, dtype=np.float32)
    if len(array) > 1:
        delta[1:] = array[1:] - array[:-1]
    return delta


def resolve_sample_stride(sample_interval_ms=10, source_interval_ms=10):
    sample_interval_ms = float(sample_interval_ms)
    source_interval_ms = float(source_interval_ms)
    if source_interval_ms <= 0.0:
        raise ValueError(f"source_interval_ms must be positive, got {source_interval_ms}")
    if sample_interval_ms <= 0.0:
        raise ValueError(f"sample_interval_ms must be positive, got {sample_interval_ms}")

    stride_float = sample_interval_ms / source_interval_ms
    stride = int(round(stride_float))
    if stride < 1 or not np.isclose(stride_float, stride):
        raise ValueError(
            "sample_interval_ms must be an integer multiple of source_interval_ms, "
            f"got sample_interval_ms={sample_interval_ms}, "
            f"source_interval_ms={source_interval_ms}."
        )
    return stride


def downsample_transition_action(action, sample_stride):
    if action is None:
        return None

    action = action.astype(np.float32)
    sample_stride = int(sample_stride)
    if sample_stride == 1:
        return action

    downsampled_len = (len(action) + 1 + sample_stride - 1) // sample_stride
    transitions = []
    for start in range(0, (downsampled_len - 1) * sample_stride, sample_stride):
        transitions.append(action[start:start + sample_stride].sum(axis=0))
    if not transitions:
        return np.zeros((0, action.shape[1]), dtype=np.float32)
    return np.stack(transitions, axis=0).astype(np.float32)


def downsample_trajectory_item(item, sample_stride):
    sample_stride = int(sample_stride)
    if sample_stride < 1:
        raise ValueError(f"sample_stride must be >= 1, got {sample_stride}")
    if sample_stride == 1:
        return item

    return {
        **item,
        "force": item["force"][::sample_stride].astype(np.float32),
        "traj": item["traj"][::sample_stride].astype(np.float32),
        "action": downsample_transition_action(item.get("action"), sample_stride),
    }


def normalize_force(array, normalization):
    if normalization.get("force_mode") == "linear":
        return normalize_linear(
            array,
            normalization["force_min"],
            normalization["force_max"]
        )
    return normalize_array(
        array,
        normalization["force_mean"],
        normalization["force_std"]
    )


def normalize_traj(array, normalization):
    if normalization.get("traj_mode") == "linear":
        return normalize_linear(
            array,
            normalization["traj_min"],
            normalization["traj_max"]
        )
    return normalize_array(
        array,
        normalization["traj_mean"],
        normalization["traj_std"]
    )


def denormalize_traj(array, normalization):
    if normalization.get("traj_mode") == "linear":
        return denormalize_linear(
            array,
            normalization["traj_min"],
            normalization["traj_max"]
        )
    return denormalize_array(
        array,
        normalization["traj_mean"],
        normalization["traj_std"]
    )


def normalize_action(array, normalization):
    if normalization.get("action_mode") == "linear":
        return normalize_linear(
            array,
            normalization["action_min"],
            normalization["action_max"]
        )
    return normalize_array(
        array,
        normalization["action_mean"],
        normalization["action_std"]
    )


def denormalize_action(array, normalization):
    if normalization.get("action_mode") == "linear":
        return denormalize_linear(
            array,
            normalization["action_min"],
            normalization["action_max"]
        )
    return denormalize_array(
        array,
        normalization["action_mean"],
        normalization["action_std"]
    )


def normalize_delta_force(array, normalization):
    if normalization.get("delta_force_mode") == "linear":
        return normalize_linear(
            array,
            normalization["delta_force_min"],
            normalization["delta_force_max"]
        )
    return normalize_array(
        array,
        normalization["delta_force_mean"],
        normalization["delta_force_std"]
    )


def denormalize_delta_force(array, normalization):
    if normalization.get("delta_force_mode") == "linear":
        return denormalize_linear(
            array,
            normalization["delta_force_min"],
            normalization["delta_force_max"]
        )
    return denormalize_array(
        array,
        normalization["delta_force_mean"],
        normalization["delta_force_std"]
    )


def normalize_delta_delta_traj(array, normalization):
    if normalization.get("delta_delta_traj_mode") == "linear":
        return normalize_linear(
            array,
            normalization["delta_delta_traj_min"],
            normalization["delta_delta_traj_max"]
        )
    return normalize_array(
        array,
        normalization["delta_delta_traj_mean"],
        normalization["delta_delta_traj_std"]
    )


def denormalize_delta_delta_traj(array, normalization):
    if normalization.get("delta_delta_traj_mode") == "linear":
        return denormalize_linear(
            array,
            normalization["delta_delta_traj_min"],
            normalization["delta_delta_traj_max"]
        )
    return denormalize_array(
        array,
        normalization["delta_delta_traj_mean"],
        normalization["delta_delta_traj_std"]
    )


def compute_normalization_stats(
    trajectories,
    hist_len=None,
    pred_len=None,
    sample_stride=1,
    eps=1e-6,
):
    trajectories = [
        downsample_trajectory_item(item, sample_stride)
        for item in trajectories
    ]
    force = np.concatenate(
        [item["force"].astype(np.float32) for item in trajectories],
        axis=0
    ).astype(np.float32)
    delta_force = np.concatenate(
        [to_previous_delta(item["force"].astype(np.float32)) for item in trajectories],
        axis=0
    ).astype(np.float32)
    traj = np.concatenate([item["traj"] for item in trajectories], axis=0).astype(np.float32)
    traj_deltas = []
    traj_delta_deltas = []
    for item in trajectories:
        traj_item = item["traj"].astype(np.float32)
        traj_delta_item = to_previous_delta(traj_item)
        traj_delta_deltas.append(to_previous_delta(traj_delta_item))
        if len(traj_item) > 1:
            traj_deltas.append(traj_item[1:] - traj_item[:-1])

    force_mean = force.mean(axis=0).astype(np.float32)
    force_std = np.maximum(force.std(axis=0), eps).astype(np.float32)
    delta_force_mean = delta_force.mean(axis=0).astype(np.float32)
    delta_force_std = np.maximum(delta_force.std(axis=0), eps).astype(np.float32)
    if traj_deltas:
        traj_input = np.concatenate(traj_deltas, axis=0).astype(np.float32)
    else:
        traj_input = np.zeros_like(traj, dtype=np.float32)
    traj_mean = traj_input.mean(axis=0).astype(np.float32)
    traj_std = np.maximum(traj_input.std(axis=0), eps).astype(np.float32)
    delta_delta_traj = np.concatenate(traj_delta_deltas, axis=0).astype(np.float32)
    delta_delta_traj_mean = delta_delta_traj.mean(axis=0).astype(np.float32)
    delta_delta_traj_std = np.maximum(
        delta_delta_traj.std(axis=0), eps
    ).astype(np.float32)
    actions = []

    if hist_len is not None and pred_len is not None:
        for item in trajectories:
            traj_item = item["traj"].astype(np.float32)
            action_item = item.get("action")
            if action_item is not None:
                action_item = action_item.astype(np.float32)
            for t in range(hist_len - 1, len(traj_item) - pred_len):
                if action_item is None:
                    current_and_future = traj_item[t:t + 1 + pred_len]
                    actions.append(np.diff(current_and_future, axis=0))
                else:
                    actions.append(action_item[t:t + pred_len])

    if actions:
        action = np.concatenate(actions, axis=0).astype(np.float32)
    else:
        action = traj[1:] - traj[:-1]

    action_mean = action.mean(axis=0).astype(np.float32)
    action_std = np.maximum(action.std(axis=0), eps).astype(np.float32)

    return {
        "force_mode": "gaussian",
        "force_mean": force_mean,
        "force_std": force_std,
        "delta_force_mode": "gaussian",
        "delta_force_mean": delta_force_mean,
        "delta_force_std": delta_force_std,
        "traj_mode": "gaussian",
        "traj_mean": traj_mean,
        "traj_std": traj_std,
        "delta_delta_traj_mode": "gaussian",
        "delta_delta_traj_mean": delta_delta_traj_mean,
        "delta_delta_traj_std": delta_delta_traj_std,
        "action_mode": "gaussian",
        "action_mean": action_mean,
        "action_std": action_std,
    }


class MultiTrajectoryDataset(Dataset):
    """
    Build samples from multiple independent trajectories.

    Each original trajectory is sliced independently.
    No sample crosses file boundaries.
    """

    def __init__(
        self,
        trajectories,
        hist_len=50,
        pred_len=32,
        normalization=None,
        axis_mode="joint_xy",
        axis_dim=None,
        optimized_actions=None,
        sample_stride=1,
    ):
        """
        trajectories:
            list of dicts:
            [
                {"force": force_array_1, "traj": traj_array_1},
                {"force": force_array_2, "traj": traj_array_2},
                ...
            ]

        force_array_i:
            [T_i, force_dim]

        traj_array_i:
            [T_i, traj_dim]
        """

        self.trajectories = []
        self.samples = []

        self.hist_len = hist_len
        self.pred_len = pred_len
        self.normalization = normalization
        self.axis_mode = axis_mode
        self.axis_dim = axis_dim
        self.optimized_actions = optimized_actions
        self.sample_stride = int(sample_stride)
        self.action_trajectories = []

        for traj_id, item in enumerate(trajectories):
            item = downsample_trajectory_item(item, self.sample_stride)
            force_raw_array = item["force"].astype(np.float32)
            force_array = force_raw_array.copy()
            delta_force_array = to_previous_delta(force_raw_array)
            traj_raw_array = item["traj"].astype(np.float32)
            action_raw_array = item.get("action")
            if action_raw_array is not None:
                action_raw_array = action_raw_array.astype(np.float32)
            traj_array = to_previous_delta(traj_raw_array)
            delta_delta_traj_array = to_previous_delta(traj_array)

            if force_array.ndim != 2 or traj_array.ndim != 2:
                raise ValueError(
                    f"Trajectory {traj_id} must have 2D force/traj arrays, got "
                    f"force {force_array.shape}, traj {traj_array.shape}."
                )

            supported_axis_modes = {"joint_xy", "joint_xyz"}
            if axis_mode not in supported_axis_modes:
                raise ValueError(f"Unsupported axis_mode: {axis_mode}")

            current_axis_dim = traj_array.shape[-1] if axis_dim is None else int(axis_dim)
            if force_array.shape[-1] < current_axis_dim or traj_array.shape[-1] < current_axis_dim:
                raise ValueError(
                    f"Trajectory {traj_id} cannot provide {current_axis_dim} axes: "
                    f"force {force_array.shape}, traj {traj_array.shape}."
                )
            if self.axis_dim is None:
                self.axis_dim = current_axis_dim
            elif self.axis_dim != current_axis_dim:
                raise ValueError(
                    f"Inconsistent axis_dim: expected {self.axis_dim}, got {current_axis_dim}."
                )

            if normalization is not None:
                force_array = normalize_force(force_array, normalization).astype(np.float32)
                delta_force_array = normalize_delta_force(
                    delta_force_array,
                    normalization
                ).astype(np.float32)
                traj_array = normalize_traj(traj_array, normalization).astype(np.float32)
                delta_delta_traj_array = normalize_delta_delta_traj(
                    delta_delta_traj_array,
                    normalization
                ).astype(np.float32)

            assert len(force_array) == len(traj_array), \
                f"force and trajectory length mismatch in trajectory {traj_id}"

            total_len = len(force_array)
            if action_raw_array is not None and (
                action_raw_array.ndim != 2
                or action_raw_array.shape != (total_len - 1, traj_raw_array.shape[1])
            ):
                raise ValueError(
                    f"Trajectory {traj_id} action must have shape "
                    f"{(total_len - 1, traj_raw_array.shape[1])}, "
                    f"got {action_raw_array.shape}."
                )

            if total_len < hist_len + pred_len:
                print(
                    f"Skip trajectory {traj_id}: length {total_len} "
                    f"< hist_len + pred_len = {hist_len + pred_len}"
                )
                continue

            self.trajectories.append(
                {
                    "force": force_array,
                    "delta_force": delta_force_array,
                    "force_raw": force_raw_array,
                    "traj": traj_array,
                    "delta_delta_traj": delta_delta_traj_array,
                    "traj_raw": traj_raw_array,
                    "action_raw": action_raw_array,
                }
            )
            self.action_trajectories.append(action_raw_array)

            valid_traj_id = len(self.trajectories) - 1

            for t in range(hist_len - 1, total_len - pred_len):
                self.samples.append((valid_traj_id, t))

        if len(self.samples) == 0:
            raise RuntimeError(
                "No valid training samples. Check data length, hist_len, and pred_len."
            )
        if optimized_actions is not None and len(optimized_actions) != len(self.samples):
            raise ValueError(
                f"optimized_actions has {len(optimized_actions)} samples, "
                f"but dataset has {len(self.samples)}."
            )

    def __len__(self):
        return len(self.samples)

    def get_current_traj(self, traj_ids, ts, axes=None):
        current = []
        if axes is None:
            axes_iter = [None] * len(traj_ids)
        else:
            axes_iter = axes

        for traj_id, t, axis in zip(traj_ids, ts, axes_iter):
            traj_raw_array = self.trajectories[int(traj_id)]["traj_raw"]
            value = traj_raw_array[int(t):int(t) + 1]
            if axis is not None:
                value = value[:, int(axis):int(axis) + 1]
            current.append(value)
        return np.stack(current, axis=0).astype(np.float32)

    def __getitem__(self, idx):
        traj_id, t = self.samples[idx]

        force_array = self.trajectories[traj_id]["force"]
        delta_force_array = self.trajectories[traj_id]["delta_force"]
        traj_array = self.trajectories[traj_id]["traj"]
        delta_delta_traj_array = self.trajectories[traj_id]["delta_delta_traj"]
        traj_raw_array = self.trajectories[traj_id]["traj_raw"]

        force_hist = force_array[t - self.hist_len + 1:t + 1]
        delta_force_hist = delta_force_array[t - self.hist_len + 1:t + 1]
        traj_hist = traj_array[t - self.hist_len + 1:t + 1]
        delta_delta_traj_hist = delta_delta_traj_array[
            t - self.hist_len + 1:t + 1
        ]
        current_and_future = traj_raw_array[t:t + 1 + self.pred_len]
        action_raw_array = self.trajectories[traj_id]["action_raw"]
        if action_raw_array is not None:
            # action[k] is the optimized transition from state k to state k+1.
            traj_future_raw = action_raw_array[t:t + self.pred_len]
        elif self.optimized_actions is None:
            traj_future_raw = np.diff(current_and_future, axis=0)
        else:
            traj_future_raw = self.optimized_actions[idx]
        previous_delta_raw = (
            traj_raw_array[t] - traj_raw_array[t - 1]
        )[None]
        future_delta_delta_raw = np.diff(
            np.concatenate([previous_delta_raw, traj_future_raw], axis=0),
            axis=0,
        )
        traj_future = traj_future_raw
        future_delta_delta = future_delta_delta_raw
        optimized_future_raw = (
            current_and_future[:1] + np.cumsum(traj_future_raw, axis=0)
        )

        if self.normalization is not None:
            traj_future = normalize_action(traj_future, self.normalization).astype(np.float32)
            future_delta_delta = normalize_delta_delta_traj(
                future_delta_delta, self.normalization
            ).astype(np.float32)

        return {
            "force_hist": torch.tensor(force_hist, dtype=torch.float32),
            "delta_force_hist": torch.tensor(delta_force_hist, dtype=torch.float32),
            "traj_hist": torch.tensor(traj_hist, dtype=torch.float32),
            "delta_delta_traj_hist": torch.tensor(delta_delta_traj_hist, dtype=torch.float32),
            "traj_future": torch.tensor(traj_future, dtype=torch.float32),
            "future_delta_delta_traj": torch.tensor(
                future_delta_delta, dtype=torch.float32
            ),
            "traj_current_raw": torch.tensor(
                current_and_future[:1], dtype=torch.float32
            ),
            "traj_future_raw": torch.tensor(
                current_and_future[1:], dtype=torch.float32
            ),
            "traj_future_optimized_raw": torch.tensor(
                optimized_future_raw, dtype=torch.float32
            ),
            "traj_id": torch.tensor(traj_id, dtype=torch.long),
            "t": torch.tensor(t, dtype=torch.long),
        }
