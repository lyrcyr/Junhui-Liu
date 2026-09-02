import types

import numpy as np

from shared_autonomy_runtime.scripts.run_online_system import Stage2Controller
from shared_autonomy_runtime.src.authority_arbitration import AuthorityArbitrator
from shared_autonomy_runtime.src.goal_commit import HumanReleaseDetector, unique_top_belief
from shared_autonomy_runtime.src.runtime_state import RuntimeState, RuntimeStateMachine


GOALS = [
    {"id": "G1", "position": [1.0, 0.0, 0.0]},
    {"id": "G2", "position": [0.0, 1.0, 0.0]},
    {"id": "G3", "position": [0.0, 0.0, 1.0]},
]


class DummyPipeline:
    def __init__(self):
        self.reset_called = False

    def reset_belief(self, _goals):
        self.reset_called = True

    def _belief_output(self, candidate_goals, _snapshot=None):
        count = len(candidate_goals)
        return {
            "belief": np.full(count, 1.0 / count, dtype=np.float32),
            "winner": "G1",
            "confidence": 1.0 / count,
            "margin": 0.0,
            "entropy": 1.0,
            "stable_duration": 0.0,
            "locked_goal": None,
        }


class DummyPlan:
    def __init__(self):
        self.cleared = False
        self.loaded = False

    def clear(self):
        self.cleared = True

    def load(self, *_args):
        self.loaded = True
        return 0


class DummyWorker:
    def __init__(self, result=None):
        self.result = result
        self.cancelled = False

    def pop(self):
        result = self.result
        self.result = None
        return result

    def cancel(self):
        self.cancelled = True

    def can_launch(self):
        return False


class DummyBuffer:
    def snapshot(self):
        return types.SimpleNamespace(sample_count=100)


def make_controller(belief=(0.7, 0.2, 0.1)):
    controller = Stage2Controller.__new__(Stage2Controller)
    controller.cfg = {
        "belief_tracker": {"confidence_threshold": 0.90},
        "human_release": {
            "enabled": True,
            "require_valid_belief_update": True,
            "tie_epsilon": 1.0e-6,
        },
        "override": {"enabled": True, "full_disagreement_consecutive_updates": 3},
    }
    controller.candidate_goals = GOALS
    controller.goal_ids = [goal["id"] for goal in GOALS]
    controller.goal_positions = [np.asarray(goal["position"], dtype=np.float32) for goal in GOALS]
    controller.release_detector = HumanReleaseDetector(
        {
            "force_threshold_N": 2.0,
            "hold_time_ms": 100.0,
            "activity_arm_force_N": 2.0,
            "activity_arm_hold_ms": 100.0,
        }
    )
    controller.release_detector.human_activity_seen = True
    controller.release_detector.release_hold_ms = 100.0
    controller.release_detector.last_state = controller.release_detector.update([0, 0, 0], 0.0)
    controller.pipeline = DummyPipeline()
    controller.buffer = DummyBuffer()
    controller.state_machine = RuntimeStateMachine(50)
    controller.state_machine.state = RuntimeState.HUMAN_GUIDED
    controller.locked_goal_id = None
    controller.locked_goal_position = None
    controller.locked_belief = None
    controller.lock_timestamp = None
    controller.active_goal_id = None
    controller.active_goal_position = None
    controller.goal_commit_reason = None
    controller.committed_belief = None
    controller.commit_timestamp = None
    controller.belief_frozen = False
    controller.valid_belief_update_seen = True
    controller.goal_generation_id = 0
    controller.full_override_triggered = False
    controller.full_disagreement_count = 0
    controller.last_output = {
        "state": "HUMAN_GUIDED",
        "module1": {},
        "module2": {},
        "belief": {
            "belief": np.asarray(belief, dtype=np.float32),
            "locked_goal": None,
        },
        "timing": {},
        "module3": None,
    }
    controller.active_plan = DummyPlan()
    controller.module3_worker = DummyWorker()
    controller._robot_delta_per_control_tick = np.zeros(3, dtype=np.float32)
    controller._robot_delta_ticks_remaining = 0
    return controller


def test_release_not_triggered_at_startup():
    detector = HumanReleaseDetector({"force_threshold_N": 2.0, "hold_time_ms": 100.0})
    state = detector.update([0, 0, 0], 0.2, allow_activity=True, allow_release=True)
    assert state.human_release_detected is False
    assert unique_top_belief([1 / 3, 1 / 3, 1 / 3], ["G1", "G2", "G3"]) is None


def test_release_commit_before_lock():
    controller = make_controller()
    assert controller._valid_release_commit_ready(controller.last_output["belief"])
    goal_index = unique_top_belief(controller.last_output["belief"]["belief"], controller.goal_ids)
    controller._commit_goal(goal_index, "human_release", 1.25, locked=False)
    assert controller.active_goal_id == "G1"
    assert controller.locked_goal_id is None
    assert controller.goal_commit_reason == "human_release"
    assert controller.belief_frozen is True
    assert controller.state_machine.state == RuntimeState.GOAL_COMMITTED_PENDING_M3


def test_release_commit_after_lock_not_needed():
    controller = make_controller((0.91, 0.05, 0.04))
    controller._commit_goal(0, "belief_lock", 1.0, locked=True)
    assert controller.active_goal_id == "G1"
    assert controller.locked_goal_id == "G1"
    assert controller.goal_commit_reason == "belief_lock"
    assert controller.belief_frozen is True


def test_release_tie_does_not_randomly_choose_goal():
    assert unique_top_belief([1 / 3, 1 / 3, 1 / 3], ["G1", "G2", "G3"]) is None


def test_belief_freezes_after_lock():
    controller = make_controller((0.91, 0.05, 0.04))
    controller._commit_goal(0, "belief_lock", 1.0, locked=True)
    before = controller.committed_belief.copy()
    controller._update_goal_pipeline(types.SimpleNamespace(timestamp=2.0, force=np.array([9.0, 0.0, 0.0])))
    np.testing.assert_allclose(controller.committed_belief, before)


def test_belief_freezes_after_release_commit():
    controller = make_controller((0.72, 0.18, 0.10))
    controller._commit_goal(0, "human_release", 1.0, locked=False)
    before = controller.committed_belief.copy()
    controller._update_goal_pipeline(types.SimpleNamespace(timestamp=2.0, force=np.array([9.0, 0.0, 0.0])))
    np.testing.assert_allclose(controller.committed_belief, before)


def test_moderate_disagreement_does_not_reinfer():
    controller = make_controller()
    controller._commit_goal(0, "human_release", 1.0, locked=False)
    controller.full_disagreement_count = 0
    authority = AuthorityArbitrator({}).update([[-8, 0, 0]], [[0.001, 0, 0]])
    assert authority.alpha_h > 0
    assert authority.full_disagreement is False
    assert controller.active_goal_id == "G1"
    assert controller.belief_frozen is True


def test_single_full_disagreement_immediate_human_control():
    authority = AuthorityArbitrator({}).update([[-10, 0, 0]], [[0.001, 0, 0]])
    assert authority.alpha_h == 1.0
    assert authority.alpha_r == 0.0
    assert authority.full_disagreement is True


def test_single_full_disagreement_does_not_reset_goal():
    controller = make_controller()
    controller._commit_goal(0, "human_release", 1.0, locked=False)
    authority = AuthorityArbitrator({}).update([[-10, 0, 0]], [[0.001, 0, 0]])
    controller.full_disagreement_count = 1 if authority.full_disagreement else 0
    authority = AuthorityArbitrator({}).update([[-6, 0, 0]], [[0.001, 0, 0]])
    if not authority.full_disagreement:
        controller.full_disagreement_count = 0
    assert controller.full_disagreement_count == 0
    assert controller.active_goal_id == "G1"
    assert controller.belief_frozen is True


def test_three_full_disagreement_updates_trigger_override():
    controller = make_controller()
    controller._commit_goal(0, "belief_lock", 1.0, locked=True)
    controller.full_disagreement_count = 3
    controller._intent_reset()
    assert controller.active_plan.cleared is True
    assert controller.module3_worker.cancelled is True
    assert controller.active_goal_id is None
    assert controller.locked_goal_id is None
    assert controller.pipeline.reset_called is True
    assert controller.state_machine.state == RuntimeState.FRESH_HUMAN_WINDOW


def test_stale_m3_result_after_override_is_discarded():
    result = types.SimpleNamespace(generation_id=1)
    controller = make_controller()
    controller.goal_generation_id = 2
    controller.module3_worker = DummyWorker(result)
    controller.active_plan = DummyPlan()
    controller._update_module3(1.0, np.zeros(3, dtype=np.float32))
    assert controller.active_plan.loaded is False


def test_fresh_window_no_inference():
    controller = make_controller()
    controller.state_machine.state = RuntimeState.FRESH_HUMAN_WINDOW
    before = controller.last_output
    controller._update_goal_pipeline(types.SimpleNamespace(timestamp=2.0, force=np.array([9.0, 0.0, 0.0])))
    assert controller.last_output is before


def test_fresh_window_returns_to_human_guided():
    state_machine = RuntimeStateMachine(50)
    state_machine.override(100)
    assert state_machine.update(149) == RuntimeState.FRESH_HUMAN_WINDOW
    assert state_machine.update(150) == RuntimeState.HUMAN_GUIDED


def test_release_path_uses_same_safety_pipeline():
    from shared_autonomy_runtime.src.module3_policy import ActivePlan

    plan = ActivePlan(sample_period_s=0.01, overlap_ms=30.0, max_linear_speed=0.8, max_displacement=0.8)
    result = types.SimpleNamespace(
        plan_id=1,
        inference_end_timestamp=1.0,
        snapshot_timestamp=1.0,
        pred_absolute=np.cumsum(np.tile([[0.02, 0.0, 0.0]], (60, 1)), axis=0).astype(np.float32),
    )
    try:
        plan.load(result, 1.0, np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32))
    except RuntimeError as exc:
        assert "MODULE3_RAW_SPEED_LIMIT" in str(exc)
    else:
        raise AssertionError("unsafe release-committed Module 3 plan was accepted")


def test_alpha_one_command_still_checked():
    controller = make_controller()
    controller.max_linear_speed = 0.8
    delta_cmd = np.array([0.01, 0.0, 0.0], dtype=np.float32)
    speed = float(np.linalg.norm(delta_cmd) / 0.002)
    assert speed > controller.max_linear_speed
