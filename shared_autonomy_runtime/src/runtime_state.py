from enum import Enum


class RuntimeState(str, Enum):
    WARMUP = "WARMUP"
    HUMAN_GUIDED = "HUMAN_GUIDED"
    GOAL_COMMITTED_PENDING_M3 = "GOAL_COMMITTED_PENDING_M3"
    GOAL_LOCKED_PENDING_M3 = "GOAL_COMMITTED_PENDING_M3"
    SHARED_CONTROL = "SHARED_CONTROL"
    OVERRIDE_RECOVERY = "OVERRIDE_RECOVERY"
    FRESH_HUMAN_WINDOW = "FRESH_HUMAN_WINDOW"
    SAFE_STOP = "SAFE_STOP"
    SAFE_RETURN = "SAFE_RETURN"
    TERMINATED = "TERMINATED"


class RuntimeStateMachine:
    """Online shared-autonomy runtime state machine."""

    def __init__(self, history_steps, fresh_window_steps=None):
        self.history_steps = int(history_steps)
        self.fresh_window_steps = int(fresh_window_steps) if fresh_window_steps is not None else self.history_steps
        self.state = RuntimeState.WARMUP
        self._fresh_start_count = None

    def update(self, sample_count):
        if self.state == RuntimeState.WARMUP and sample_count >= self.history_steps:
            self.state = RuntimeState.HUMAN_GUIDED
        if self.state == RuntimeState.FRESH_HUMAN_WINDOW:
            if self._fresh_start_count is None:
                self._fresh_start_count = int(sample_count)
            if int(sample_count) - self._fresh_start_count >= self.fresh_window_steps:
                self.state = RuntimeState.HUMAN_GUIDED
                self._fresh_start_count = None
        return self.state

    def goal_committed(self):
        if self.state == RuntimeState.HUMAN_GUIDED:
            self.state = RuntimeState.GOAL_COMMITTED_PENDING_M3
        return self.state

    def goal_locked(self):
        return self.goal_committed()

    def module3_ready(self):
        if self.state == RuntimeState.GOAL_COMMITTED_PENDING_M3:
            self.state = RuntimeState.SHARED_CONTROL
        return self.state

    def override(self, sample_count):
        self.state = RuntimeState.FRESH_HUMAN_WINDOW
        self._fresh_start_count = int(sample_count)
        return self.state

    def safety_fault(self):
        self.state = RuntimeState.SAFE_STOP
        return self.state

    def safe_return(self):
        self.state = RuntimeState.SAFE_RETURN
        return self.state

    def terminate(self):
        self.state = RuntimeState.TERMINATED
        return self.state
