import numpy as np
import torch

from robot_goal_diffusion_module3.src.datasets.robot_goal_dataset import (
    build_condition_input,
    build_robot_goal_sample,
)


def test_condition_shape():
    robot_delta_history = torch.zeros(2, 50, 3)
    goal_relative_history = torch.ones(2, 50, 3)
    condition = build_condition_input(robot_delta_history, goal_relative_history)
    assert condition.shape == (2, 50, 6)


def test_true_per_timestep_goal_relative():
    tcp = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    goal = np.asarray([4.0, 1.0, 0.0], dtype=np.float32)
    _delta, goal_relative, _future = build_robot_goal_sample(tcp, goal, current_index=3, hist_len=3, pred_len=2)
    expected = np.asarray([[3.0, 1.0, 0.0], [2.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(goal_relative, expected)


def test_translation_invariance():
    tcp = np.asarray(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.1, 0.0], [0.3, 0.1, 0.0]],
        dtype=np.float32,
    )
    goal = np.asarray([1.0, 1.0, 0.5], dtype=np.float32)
    shift = np.asarray([3.0, -2.0, 0.7], dtype=np.float32)
    d1, g1, _ = build_robot_goal_sample(tcp, goal, 3, 3, 2)
    d2, g2, _ = build_robot_goal_sample(tcp + shift, goal + shift, 3, 3, 2)
    np.testing.assert_allclose(d1, d2, atol=1e-6)
    np.testing.assert_allclose(g1, g2, atol=1e-6)
