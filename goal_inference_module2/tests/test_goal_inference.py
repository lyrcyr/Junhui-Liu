import os
import sys
import unittest

import torch

MODULE2_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(MODULE2_ROOT, ".."))
sys.path.insert(0, WORKSPACE_ROOT)

from goal_inference_module2.src.datasets.goal_dataset import goal_padding_collate
from goal_inference_module2.src.models.goal_belief import GoalBeliefTracker
from goal_inference_module2.src.models.goal_inference import GoalInferenceNet
from intent_shared.module1_bridge import ConditionEncoder, encode_condition_with_sequence


class GoalInferenceTests(unittest.TestCase):
    def test_condition_encoder_default_and_sequence_shapes(self):
        encoder = ConditionEncoder(
            force_dim=3,
            traj_dim=3,
            tcn_feature_dim=128,
            reduced_feature_dim=6400,
            condition_dim=6400,
            hist_len=50,
            pred_len=100,
        )
        force = torch.randn(2, 50, 3)
        dforce = torch.randn(2, 50, 3)
        global_cond = encoder(force, dforce)
        self.assertEqual(tuple(global_cond.shape), (2, 6400))
        global_cond_2, seq = encode_condition_with_sequence(encoder, force, dforce)
        self.assertEqual(tuple(global_cond_2.shape), (2, 6400))
        self.assertEqual(tuple(seq.shape), (2, 50, 128))
        old_style, diagnostics = encoder(force, dforce, True)
        self.assertEqual(tuple(old_style.shape), (2, 6400))
        self.assertIn("features", diagnostics)
        self.assertEqual(set(encoder.state_dict()), set(encoder.state_dict()))

    def test_goal_net_shapes_mask_and_variable_m(self):
        model = GoalInferenceNet(num_sample_points=10, trajectory_position_scale=0.8)
        model.eval()
        pred_delta = torch.randn(2, 100, 3) * 0.001
        goals = torch.randn(2, 5, 3)
        mask = torch.tensor(
            [[True, True, True, False, False], [True, True, True, True, True]]
        )
        output = model(pred_delta, goals, mask)
        self.assertEqual(tuple(output["logits"].shape), (2, 5))
        self.assertEqual(tuple(output["probs"].shape), (2, 5))
        self.assertEqual(tuple(output["goal_rel_future"].shape), (2, 5, 10, 3))
        self.assertEqual(tuple(output["candidate_input"].shape), (2, 5, 10, 6))
        self.assertEqual(tuple(output["flat_candidate_input"].shape), (10, 10, 6))
        self.assertTrue(torch.all(output["probs"][0, 3:] == 0))
        self.assertTrue(torch.allclose(output["probs"].sum(dim=-1), torch.ones(2), atol=1e-6))

        with self.assertRaises(ValueError):
            model(pred_delta[:1], goals[:1], torch.zeros(1, 5, dtype=torch.bool))

        for goal_count in [2, 3, 5, 8]:
            output_m = model(
                torch.randn(1, 60, 3) * 0.001,
                torch.randn(1, goal_count, 3),
            )
            self.assertEqual(tuple(output_m["logits"].shape), (1, goal_count))
            self.assertEqual(tuple(output_m["probs"].shape), (1, goal_count))

    def test_candidate_input_shapes(self):
        model = GoalInferenceNet(num_sample_points=4)
        pred_delta = torch.randn(2, 8, 3)
        goals = torch.randn(2, 3, 3)
        features = model.build_candidate_input(pred_delta, goals)
        self.assertEqual(tuple(features["goal_rel_future"].shape), (2, 3, 4, 3))
        self.assertEqual(tuple(features["candidate_input"].shape), (2, 3, 4, 6))

    def test_dynamic_t_pred_uniform_sampling(self):
        model = GoalInferenceNet(num_sample_points=10, trajectory_position_scale=1.0)
        for t_pred in [12, 60, 100]:
            delta = torch.ones(1, t_pred, 3) * 0.01
            output = model(delta, torch.ones(1, 2, 3))
            expected = torch.linspace(0, t_pred - 1, steps=10).round().long()
            self.assertTrue(torch.equal(output["sample_indices"].cpu(), expected))
            self.assertTrue(torch.allclose(output["pred_rel_pos_m"][0, -1], torch.ones(3) * (0.01 * t_pred)))

    def test_goal_permutation_equivariance(self):
        torch.manual_seed(1)
        model = GoalInferenceNet()
        model.eval()
        pred_delta = torch.randn(1, 100, 3) * 0.001
        goals = torch.randn(1, 4, 3)
        mask = torch.ones(1, 4, dtype=torch.bool)
        perm = torch.tensor([2, 0, 3, 1])
        output = model(pred_delta, goals, mask)
        output_perm = model(pred_delta, goals[:, perm], mask[:, perm])
        self.assertTrue(torch.allclose(output_perm["logits"], output["logits"][:, perm], atol=1e-6))

    def test_goal_distance_is_preserved_in_candidate_input(self):
        model = GoalInferenceNet(num_sample_points=3)
        model.eval()
        pred_delta = torch.zeros(1, 5, 3)
        goals = torch.tensor([[[0.1, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        output = model(pred_delta, goals)
        goal_features = output["candidate_input"][0, :, :, 3:]
        self.assertTrue(torch.allclose(goal_features[0], torch.full((3, 3), 0.0).index_fill(1, torch.tensor([0]), 0.1)))
        self.assertTrue(torch.allclose(goal_features[1], torch.full((3, 3), 0.0).index_fill(1, torch.tensor([0]), 1.0)))
        self.assertFalse(torch.allclose(goal_features[0], goal_features[1], atol=1e-6))

    def test_future_relative_goal_feature_matches_cumsum_delta(self):
        model = GoalInferenceNet(num_sample_points=4)
        pred_delta = torch.tensor(
            [[[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3], [0.1, 0.1, 0.1]]]
        )
        goals = torch.tensor([[[1.0, 1.0, 1.0], [2.0, 0.0, 0.0]]])
        output = model(pred_delta, goals)
        expected = goals[:, :, None, :] - torch.cumsum(pred_delta, dim=1)[:, None, :, :]
        self.assertTrue(torch.allclose(output["goal_rel_future"], expected, atol=1e-6))
        self.assertTrue(torch.allclose(output["candidate_input"][:, :, :, :3], pred_delta[:, None, :, :].expand(-1, 2, -1, -1)))

    def test_translation_invariance_of_module2_input(self):
        model = GoalInferenceNet(num_sample_points=5)
        pred_delta = torch.randn(1, 5, 3) * 0.01
        current_tcp = torch.tensor([[0.4, -0.2, 0.1]])
        goals_abs = torch.tensor([[[0.5, 0.0, 0.1], [1.0, -0.2, 0.3]]])
        shift = torch.tensor([[[-3.0, 2.0, 0.5]]])
        relative_goals = goals_abs - current_tcp[:, None, :]
        shifted_relative_goals = (goals_abs + shift) - (current_tcp + shift.squeeze(1))[:, None, :]
        original = model.build_candidate_input(pred_delta, relative_goals)["candidate_input"]
        shifted = model.build_candidate_input(pred_delta, shifted_relative_goals)["candidate_input"]
        self.assertTrue(torch.allclose(original, shifted, atol=1e-6))

    def test_zero_distance_goal_is_stable(self):
        model = GoalInferenceNet()
        output = model(torch.zeros(1, 60, 3), torch.zeros(1, 2, 3))
        self.assertFalse(torch.isnan(output["candidate_input"]).any())
        self.assertTrue(torch.all(output["goal_rel_future"] == 0))

    def test_padding_collate(self):
        batch = [
            {
                "force_history": torch.zeros(50, 3),
                "dforce_history": torch.zeros(50, 3),
                "current_tcp": torch.zeros(3),
                "candidate_goals": torch.zeros(3, 3),
                "relative_goals": torch.zeros(3, 3),
                "goal_mask": torch.ones(3, dtype=torch.bool),
                "target_goal_index": torch.tensor(1),
                "goal_ids": ["a", "b", "c"],
                "demo_id": "demo_a",
                "timestamp": torch.tensor(0.0),
                "progress": None,
            },
            {
                "force_history": torch.zeros(50, 3),
                "dforce_history": torch.zeros(50, 3),
                "current_tcp": torch.zeros(3),
                "candidate_goals": torch.zeros(5, 3),
                "relative_goals": torch.zeros(5, 3),
                "goal_mask": torch.ones(5, dtype=torch.bool),
                "target_goal_index": torch.tensor(4),
                "goal_ids": [0, 1, 2, 3, 4],
                "demo_id": "demo_b",
                "timestamp": torch.tensor(1.0),
                "progress": None,
            },
        ]
        collated = goal_padding_collate(batch)
        self.assertEqual(tuple(collated["relative_goals"].shape), (2, 5, 3))
        self.assertTrue(torch.equal(collated["goal_mask"][0], torch.tensor([1, 1, 1, 0, 0], dtype=torch.bool)))

    def test_belief_tracker_uniform_reset_and_probability_ema(self):
        tracker = GoalBeliefTracker(ema_alpha=0.2, lock_enabled=False)
        state0 = tracker.reset(["g1", "g2", "g3"])
        self.assertTrue(torch.allclose(state0["belief"], torch.tensor([1 / 3, 1 / 3, 1 / 3]), atol=1e-6))
        state1 = tracker.update(torch.tensor([0.0, 1.0, 0.0]), ["g1", "g2", "g3"])
        expected = torch.tensor([1 / 3, 1 / 3, 1 / 3]) * 0.8 + torch.tensor([0.0, 1.0, 0.0]) * 0.2
        self.assertTrue(torch.allclose(state1["belief"], expected, atol=1e-6))
        self.assertEqual(state1["winner"], "g2")

    def test_belief_tracker_mask_and_stable_time_lock(self):
        tracker = GoalBeliefTracker(
            ema_alpha=1.0,
            confidence_threshold=0.7,
            margin_threshold=0.2,
            stable_steps=99,
            stable_time=0.30,
        )
        tracker.reset(["g1", "g2", "g3"], [True, True, False])
        tracker.update(torch.tensor([0.0, 1.0, 0.0]), ["g1", "g2", "g3"], timestamp=1.0, goal_mask=[True, True, False])
        state = tracker.update(torch.tensor([0.0, 1.0, 0.0]), ["g1", "g2", "g3"], timestamp=1.31, goal_mask=[True, True, False])
        self.assertEqual(state["locked_goal_id"], "g2")
        self.assertEqual(float(state["belief"][2]), 0.0)

    def test_module1_frozen_during_goal_step(self):
        module1 = ConditionEncoder(
            force_dim=3,
            traj_dim=3,
            tcn_feature_dim=128,
            reduced_feature_dim=6400,
            condition_dim=6400,
            hist_len=50,
            pred_len=100,
        )
        for param in module1.parameters():
            param.requires_grad = False
        before = {
            name: value.detach().clone()
            for name, value in module1.state_dict().items()
        }
        goal_net = GoalInferenceNet()
        optimizer = torch.optim.AdamW(goal_net.parameters(), lr=1e-4)
        output = goal_net(
            torch.randn(2, 100, 3) * 0.001,
            torch.randn(2, 3, 3),
        )
        loss = torch.nn.functional.cross_entropy(
            output["masked_logits"],
            torch.tensor([0, 1], dtype=torch.long),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        for name, value in module1.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))


if __name__ == "__main__":
    unittest.main()
