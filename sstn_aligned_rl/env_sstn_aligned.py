from __future__ import annotations

from typing import Any
import numpy as np


ACTION_WAIT_1 = 0
ACTION_WAIT_2 = 1
ACTION_WAIT_4 = 2
ACTION_WAIT_8 = 3
ACTION_START_SLOW = 4
ACTION_START_NORMAL = 5
ACTION_START_FAST = 6

ACTION_LABELS = ("wait_1", "wait_2", "wait_4", "wait_8", "start_slow", "start_normal", "start_fast")
MODE_NAMES = ("slow", "normal", "fast")


def mode_to_action(mode_name: str) -> int:
    if mode_name == "slow":
        return ACTION_START_SLOW
    if mode_name == "normal":
        return ACTION_START_NORMAL
    if mode_name == "fast":
        return ACTION_START_FAST
    raise ValueError(f"Unknown mode name {mode_name}")


WAIT_ACTION_TO_DELAY = {
    ACTION_WAIT_1: 1,
    ACTION_WAIT_2: 2,
    ACTION_WAIT_4: 4,
    ACTION_WAIT_8: 8,
}


def delay_to_wait_action(delay: int) -> int:
    delay = max(1, int(delay))
    best_action = ACTION_WAIT_1
    best_delay = 1
    for action_id, wait_delay in WAIT_ACTION_TO_DELAY.items():
        if wait_delay <= delay and wait_delay >= best_delay:
            best_action = action_id
            best_delay = wait_delay
    return best_action


class SSTNAlignedPeakEnv:
    IDLE = 0
    WORK = 1
    WAITING = 2

    def __init__(
        self,
        scenario: dict[str, Any],
        reward_power_weight: float = 1.0,
        power_exponent: float = 6.0,
        power_margin: float = 0.5,
        reward_cf_peak_weight: float = 0.5,
        reward_cf_area_weight: float = 0.3,
        reward_cf_finish_weight: float = 0.5,
        reward_alignment_weight: float = 0.25,
        slow_penalty: float = 0.01,
        fast_reward: float = 0.01,
        terminal_peak_weight: float = 2.0,
        terminal_time_weight: float = 4.0,
        terminal_incomplete_weight: float = 40.0,
        lookahead: int = 8,
        cf_horizon: int = 128,
        wait_delay_candidates: tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        self.scenario = scenario
        self.reward_power_weight = float(reward_power_weight)
        self.power_exponent = float(power_exponent)
        self.power_margin = float(power_margin)
        self.reward_cf_peak_weight = float(reward_cf_peak_weight)
        self.reward_cf_area_weight = float(reward_cf_area_weight)
        self.reward_cf_finish_weight = float(reward_cf_finish_weight)
        self.reward_alignment_weight = float(reward_alignment_weight)
        self.slow_penalty = float(slow_penalty)
        self.fast_reward = float(fast_reward)
        self.terminal_peak_weight = float(terminal_peak_weight)
        self.terminal_time_weight = float(terminal_time_weight)
        self.terminal_incomplete_weight = float(terminal_incomplete_weight)
        self.lookahead = int(lookahead)
        self.cf_horizon = int(cf_horizon)
        self.wait_delay_candidates = tuple(sorted({max(1, int(x)) for x in wait_delay_candidates}))

        self.horizon = int(scenario["horizon"])
        self.tasks_by_qc = scenario["tasks_by_qc"]
        self.initial_phase = {int(k): int(v) for k, v in scenario["initial_phase"].items()}
        self.qc_num = len(self.tasks_by_qc)
        self.tasks_per_qc = [len(tasks) for tasks in self.tasks_by_qc]
        self.total_tasks = sum(self.tasks_per_qc)
        self.action_dim = len(ACTION_LABELS)
        self.wait_action_ids = (ACTION_WAIT_1, ACTION_WAIT_2, ACTION_WAIT_4, ACTION_WAIT_8)
        self.state_trace_horizon = max(32, self.lookahead)
        self.state_trace_bins = 8
        self.local_other_trace_bins = 8
        self.local_action_trace_bins = 4
        self.local_action_score_dim = self.action_dim
        self.local_wait_mode_hint_dim = len(self.wait_action_ids)
        self.global_state_dim = 7 + self.state_trace_bins
        self.local_state_dim = (
            47
            + self.local_other_trace_bins
            + len(self.wait_action_ids) * self.local_action_trace_bins * 2
            + self.local_action_score_dim
            + self.local_wait_mode_hint_dim
        )

        all_curves = [
            np.asarray(task["mode_curves"][mode_name], dtype=np.float32)
            for qc_tasks in self.tasks_by_qc
            for task in qc_tasks
            for mode_name in MODE_NAMES
        ]
        max_peak = max(float(np.max(curve)) for curve in all_curves if len(curve) > 0)
        self.power_scale = max(1.0, max_peak * max(1, self.qc_num))
        self.baseline_peak_ref = max(1e-6, float(scenario["baseline_reference"]["peak_equipment"]))
        self.baseline_makespan_ref = max(1, int(scenario["baseline_reference"]["makespan"]))
        self.cf_area_ref = max(1.0, float(self.cf_horizon))
        self.opt_schedule_map = {
            (int(item["crane"]), int(item["task"])): item
            for item in scenario["opt_reference"]["schedule"]
        }

        self.qc: list[dict[str, Any]] = []
        self.t = 0
        self.peak = 0.0
        self.equipment_power = 0.0
        self.power_history: list[float] = []
        self.reward_power_total = 0.0
        self.reward_cf_total = 0.0
        self.reward_mode_bias_total = 0.0
        self.reward_alignment_total = 0.0
        self.reward_terminal_total = 0.0
        self.cf_peak_gain_sum = 0.0
        self.cf_area_gain_sum = 0.0
        self.cf_finish_loss_sum = 0.0
        self.cf_eval_count = 0
        self.alignment_score_sum = 0.0
        self.alignment_score_count = 0
        self.completed_tasks = 0
        self.reset()

    def reset(self, seed: int | None = None) -> tuple[list[int], np.ndarray, list[np.ndarray], np.ndarray, bool]:
        del seed
        self.t = 0
        self.peak = 0.0
        self.equipment_power = 0.0
        self.power_history = []
        self.reward_power_total = 0.0
        self.reward_cf_total = 0.0
        self.reward_mode_bias_total = 0.0
        self.reward_alignment_total = 0.0
        self.reward_terminal_total = 0.0
        self.cf_peak_gain_sum = 0.0
        self.cf_area_gain_sum = 0.0
        self.cf_finish_loss_sum = 0.0
        self.cf_eval_count = 0
        self.alignment_score_sum = 0.0
        self.alignment_score_count = 0
        self.completed_tasks = 0
        self.qc = []
        for _qc_id in range(self.qc_num):
            self.qc.append(
                {
                    "mode": self.IDLE,
                    "task_idx": 0,
                    "curve": None,
                    "prog": 0,
                    "power": 0.0,
                    "start_time": None,
                    "wait_total": 0,
                    "wait_remain": 0,
                }
            )
        return self.dispatch()

    def _all_done(self) -> bool:
        return self.completed_tasks >= self.total_tasks

    def action_to_mode(self, action_id: int) -> str | None:
        if action_id == ACTION_START_SLOW:
            return "slow"
        if action_id == ACTION_START_NORMAL:
            return "normal"
        if action_id == ACTION_START_FAST:
            return "fast"
        return None

    def action_to_wait_delay(self, action_id: int) -> int:
        return WAIT_ACTION_TO_DELAY.get(action_id, 0)

    def _task_exists(self, qc_id: int) -> bool:
        return self.qc[qc_id]["task_idx"] < len(self.tasks_by_qc[qc_id])

    def _current_task(self, qc_id: int) -> dict[str, Any] | None:
        if not self._task_exists(qc_id):
            return None
        return self.tasks_by_qc[qc_id][self.qc[qc_id]["task_idx"]]

    def _mode_curve(self, task: dict[str, Any], mode_name: str) -> np.ndarray:
        return np.asarray(task["mode_curves"][mode_name], dtype=np.float32)

    def _ready_qcs(self) -> list[int]:
        ready: list[int] = []
        for qc_id, qc_state in enumerate(self.qc):
            if qc_state["mode"] != self.IDLE:
                continue
            if not self._task_exists(qc_id):
                continue
            if self.t < self.initial_phase[qc_id]:
                continue
            ready.append(qc_id)
        return ready

    def _forecast_committed_equipment_power(
        self,
        horizon: int,
        extra_starts: dict[int, tuple[int, np.ndarray]] | None = None,
    ) -> np.ndarray:
        forecast = np.zeros(int(horizon), dtype=np.float32)
        extra_starts = extra_starts or {}

        for qc_id, qc_state in enumerate(self.qc):
            if qc_state["mode"] == self.WORK and qc_state["curve"] is not None:
                curve = qc_state["curve"]
                prog = int(qc_state["prog"])
                remaining = curve[prog:]
                upto = min(len(remaining), horizon)
                if upto > 0:
                    forecast[:upto] += remaining[:upto]

            if qc_id in extra_starts:
                delay, curve = extra_starts[qc_id]
                delay = int(delay)
                if delay >= horizon:
                    continue
                available = min(len(curve), horizon - delay)
                if available > 0:
                    forecast[delay:delay + available] += curve[:available]

        return forecast

    def _forecast_other_qcs_committed_power(self, exclude_qc_id: int, horizon: int) -> np.ndarray:
        forecast = np.zeros(int(horizon), dtype=np.float32)
        for qc_id, qc_state in enumerate(self.qc):
            if qc_id == exclude_qc_id:
                continue
            if qc_state["mode"] != self.WORK or qc_state["curve"] is None:
                continue
            curve = qc_state["curve"]
            prog = int(qc_state["prog"])
            remaining = curve[prog:]
            upto = min(len(remaining), horizon)
            if upto > 0:
                forecast[:upto] += remaining[:upto]
        return forecast

    def _forecast_reference_qc_trace(self, qc_id: int, horizon: int) -> np.ndarray:
        qc_state = self.qc[qc_id]
        task_idx = int(qc_state["task_idx"])
        if task_idx >= len(self.tasks_by_qc[qc_id]):
            return np.zeros(int(horizon), dtype=np.float32)

        segments: list[np.ndarray] = []
        if qc_state["mode"] == self.WORK and qc_state["curve"] is not None:
            curve = qc_state["curve"][int(qc_state["prog"]):]
            segments.append(np.asarray(curve, dtype=np.float32))
            future_tasks = self.tasks_by_qc[qc_id][task_idx + 1:]
        elif qc_state["mode"] == self.WAITING:
            wait_remain = max(0, int(qc_state["wait_remain"]))
            if wait_remain > 0:
                segments.append(np.zeros(wait_remain, dtype=np.float32))
            current_task = self.tasks_by_qc[qc_id][task_idx]
            segments.append(self._mode_curve(current_task, "normal"))
            future_tasks = self.tasks_by_qc[qc_id][task_idx + 1:]
        else:
            delay = max(0, self.initial_phase[qc_id] - self.t)
            if delay > 0:
                segments.append(np.zeros(delay, dtype=np.float32))
            current_task = self.tasks_by_qc[qc_id][task_idx]
            segments.append(self._mode_curve(current_task, "normal"))
            future_tasks = self.tasks_by_qc[qc_id][task_idx + 1:]

        for future_task in future_tasks:
            segments.append(self._mode_curve(future_task, "normal"))

        if not segments:
            return np.zeros(int(horizon), dtype=np.float32)
        trace = np.concatenate(segments).astype(np.float32, copy=False)
        if len(trace) < horizon:
            trace = np.pad(trace, (0, horizon - len(trace)))
        return trace[:horizon]

    def _forecast_reference_total_power(self, horizon: int, exclude_qc_id: int | None = None) -> np.ndarray:
        total = np.zeros(int(horizon), dtype=np.float32)
        for qc_id in range(self.qc_num):
            if exclude_qc_id is not None and qc_id == exclude_qc_id:
                continue
            total += self._forecast_reference_qc_trace(qc_id, horizon)
        return total

    def _downsample_trace(self, trace: np.ndarray, bins: int) -> np.ndarray:
        trace = np.asarray(trace, dtype=np.float32)
        if trace.size == 0:
            return np.zeros(int(bins), dtype=np.float32)
        chunks = np.array_split(trace, int(bins))
        return np.asarray(
            [float(np.mean(chunk)) if len(chunk) > 0 else 0.0 for chunk in chunks],
            dtype=np.float32,
        )

    def _aligned_peak_window_metrics(
        self,
        qc_id: int,
        action_id: int,
        mode_name: str,
        peak_ratio: float = 0.8,
    ) -> dict[str, float]:
        task = self._current_task(qc_id)
        if task is None:
            return {
                "other_mean": 0.0,
                "other_max": 0.0,
                "joint_peak": self.peak,
                "other_trace_bins": np.zeros(self.local_action_trace_bins, dtype=np.float32),
                "joint_trace_bins": np.zeros(self.local_action_trace_bins, dtype=np.float32),
                "mode_name": mode_name,
            }
        delay = self.action_to_wait_delay(action_id)
        curve = self._mode_curve(task, mode_name)
        horizon = max(self.state_trace_horizon, delay + len(curve), 1)
        other_trace = self._forecast_reference_total_power(horizon, exclude_qc_id=qc_id)
        aligned_other = other_trace[delay:delay + len(curve)]
        if len(aligned_other) < len(curve):
            aligned_other = np.pad(aligned_other, (0, len(curve) - len(aligned_other)))
        threshold = peak_ratio * float(np.max(curve)) if len(curve) > 0 else 0.0
        peak_mask = curve >= threshold
        if np.any(peak_mask):
            other_mean = float(np.mean(aligned_other[peak_mask]))
            other_max = float(np.max(aligned_other[peak_mask]))
        else:
            other_mean = 0.0
            other_max = 0.0
        joint_peak = max(self.peak, float(np.max(aligned_other + curve)) if len(curve) > 0 else self.peak)
        other_trace_bins = self._downsample_trace(aligned_other, self.local_action_trace_bins)
        joint_trace_bins = self._downsample_trace(aligned_other + curve, self.local_action_trace_bins)
        return {
            "other_mean": other_mean,
            "other_max": other_max,
            "joint_peak": joint_peak,
            "other_trace_bins": other_trace_bins,
            "joint_trace_bins": joint_trace_bins,
            "mode_name": mode_name,
        }

    def _action_alignment_metrics(
        self,
        qc_id: int,
        delay: int,
        mode_name: str,
    ) -> dict[str, Any]:
        task = self._current_task(qc_id)
        if task is None:
            return {
                "joint_peak": self.peak,
                "joint_area": 0.0,
                "finish_loss": 0.0,
                "other_trace": np.zeros(0, dtype=np.float32),
                "joint_trace": np.zeros(0, dtype=np.float32),
            }

        curve = self._mode_curve(task, mode_name)
        horizon = max(self.state_trace_horizon, delay + len(curve), 1)
        other_trace = self._forecast_reference_total_power(horizon, exclude_qc_id=qc_id)
        aligned_other = other_trace[delay:delay + len(curve)]
        if len(aligned_other) < len(curve):
            aligned_other = np.pad(aligned_other, (0, len(curve) - len(aligned_other)))
        joint_trace = aligned_other + curve
        joint_peak = max(self.peak, float(np.max(joint_trace)) if len(joint_trace) > 0 else self.peak)
        joint_area = self._congestion_area(joint_trace)
        finish_loss = float(delay + len(curve) - len(self._mode_curve(task, "normal")))
        return {
            "joint_peak": joint_peak,
            "joint_area": joint_area,
            "finish_loss": finish_loss,
            "other_trace": aligned_other.astype(np.float32, copy=False),
            "joint_trace": joint_trace.astype(np.float32, copy=False),
        }

    def _alignment_cost(self, metrics: dict[str, Any]) -> float:
        return float(
            self.reward_cf_peak_weight * (float(metrics["joint_peak"]) / self.baseline_peak_ref)
            + self.reward_cf_area_weight * (float(metrics["joint_area"]) / max(1.0, self.cf_area_ref))
            + self.reward_cf_finish_weight * (float(metrics["finish_loss"]) / self.baseline_makespan_ref)
        )

    def _mode_hint_value(self, mode_name: str) -> float:
        if mode_name == "slow":
            return -1.0
        if mode_name == "fast":
            return 1.0
        return 0.0

    def _action_alignment_score(
        self,
        qc_id: int,
        delay: int,
        mode_name: str,
        ref_metrics: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        ref_metrics = ref_metrics or self._action_alignment_metrics(qc_id, 0, "normal")
        act_metrics = self._action_alignment_metrics(qc_id, delay, mode_name)
        return {
            "score": self._alignment_cost(ref_metrics) - self._alignment_cost(act_metrics),
            "peak_gain": float(ref_metrics["joint_peak"] - act_metrics["joint_peak"]),
            "area_gain": float(ref_metrics["joint_area"] - act_metrics["joint_area"]),
            "finish_loss": float(act_metrics["finish_loss"]),
        }

    def _best_wait_alignment_score(
        self,
        qc_id: int,
        wait_action: int,
        ref_metrics: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        delay = self.action_to_wait_delay(wait_action)
        best: dict[str, float] | None = None
        best_mode_name = "normal"
        for mode_name in MODE_NAMES:
            score_metrics = self._action_alignment_score(qc_id, delay, mode_name, ref_metrics=ref_metrics)
            if best is None or score_metrics["score"] > best["score"]:
                best = score_metrics
                best_mode_name = mode_name
        if best is None:
            best = {
                "score": 0.0,
                "peak_gain": 0.0,
                "area_gain": 0.0,
                "finish_loss": 0.0,
            }
        best["mode_hint"] = self._mode_hint_value(best_mode_name)
        return best

    def _alignment_eval_for_action(
        self,
        qc_id: int,
        action_id: int,
        ref_metrics: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        wait_delay = self.action_to_wait_delay(action_id)
        if wait_delay > 0:
            return self._best_wait_alignment_score(qc_id, action_id, ref_metrics=ref_metrics)
        mode_name = self.action_to_mode(action_id)
        if mode_name is None:
            return {
                "score": 0.0,
                "peak_gain": 0.0,
                "area_gain": 0.0,
                "finish_loss": 0.0,
            }
        return self._action_alignment_score(qc_id, 0, mode_name, ref_metrics=ref_metrics)

    def _best_wait_window_metrics(self, qc_id: int, wait_action: int) -> dict[str, float]:
        best: dict[str, float] | None = None
        best_joint_peak = float("inf")
        for mode_name in MODE_NAMES:
            metrics = self._aligned_peak_window_metrics(qc_id, wait_action, mode_name)
            if metrics["joint_peak"] < best_joint_peak:
                best_joint_peak = metrics["joint_peak"]
                best = metrics
        if best is None:
            best = {
                "other_mean": 0.0,
                "other_max": 0.0,
                "joint_peak": self.peak,
            }
        return best

    def _remaining_chain_normal_duration(self, qc_id: int) -> int:
        qc_state = self.qc[qc_id]
        task_idx = int(qc_state["task_idx"])
        duration = 0
        for task in self.tasks_by_qc[qc_id][task_idx:]:
            duration += int(task["mode_durations"]["normal"])
        return duration

    def _remaining_chain_normal_peak_proxy(self, qc_id: int) -> float:
        qc_state = self.qc[qc_id]
        task_idx = int(qc_state["task_idx"])
        peaks = [
            float(task["mode_peaks"]["normal"])
            for task in self.tasks_by_qc[qc_id][task_idx:]
        ]
        return max(peaks) if peaks else 0.0

    def _simulate_remaining_chain(
        self,
        qc_id: int,
        action_id: int,
        cf_horizon: int | None = None,
        followup_mode: str = "normal",
    ) -> dict[str, Any]:
        task = self._current_task(qc_id)
        if task is None:
            return {
                "power_trace": np.zeros(0, dtype=np.float32),
                "peak": self.peak,
                "area_q": 0.0,
                "finish_time": self.t,
            }

        qc_state = self.qc[qc_id]
        delay = self.action_to_wait_delay(action_id)
        first_mode = "normal" if delay > 0 else self.action_to_mode(action_id)
        if first_mode is None:
            first_mode = "normal"

        own_segments: list[np.ndarray] = []
        if delay > 0:
            own_segments.append(np.zeros(delay, dtype=np.float32))
        own_segments.append(self._mode_curve(task, first_mode))
        for future_task in self.tasks_by_qc[qc_id][int(qc_state["task_idx"]) + 1:]:
            own_segments.append(self._mode_curve(future_task, followup_mode))

        own_trace = (
            np.concatenate(own_segments).astype(np.float32, copy=False)
            if own_segments
            else np.zeros(0, dtype=np.float32)
        )
        chain_duration = len(own_trace)
        horizon = max(
            int(cf_horizon or self.cf_horizon),
            chain_duration,
            1,
        )
        others_trace = self._forecast_other_qcs_committed_power(qc_id, horizon)
        if len(own_trace) < horizon:
            own_trace = np.pad(own_trace, (0, horizon - len(own_trace)))
        elif len(own_trace) > horizon:
            others_trace = np.pad(others_trace, (0, len(own_trace) - horizon))
            horizon = len(own_trace)

        combined = others_trace[:horizon] + own_trace[:horizon]
        peak = max(self.peak, float(np.max(combined)) if len(combined) > 0 else 0.0)
        area_q = self._congestion_area(combined)
        finish_time = self.t + chain_duration
        return {
            "power_trace": combined,
            "peak": peak,
            "area_q": area_q,
            "finish_time": finish_time,
        }

    def _evaluate_counterfactual(
        self,
        qc_id: int,
        action_id: int,
        reference_action_id: int = ACTION_START_NORMAL,
    ) -> dict[str, float]:
        act = self._simulate_remaining_chain(qc_id=qc_id, action_id=action_id)
        ref = self._simulate_remaining_chain(qc_id=qc_id, action_id=reference_action_id)
        peak_gain = float(ref["peak"] - act["peak"])
        area_gain = float(ref["area_q"] - act["area_q"])
        finish_loss = float(act["finish_time"] - ref["finish_time"])
        return {
            "peak_cf": float(act["peak"]),
            "area_cf": float(act["area_q"]),
            "finish_cf": float(act["finish_time"]),
            "peak_ref": float(ref["peak"]),
            "area_ref": float(ref["area_q"]),
            "finish_ref": float(ref["finish_time"]),
            "peak_gain": peak_gain,
            "area_gain": area_gain,
            "finish_loss": finish_loss,
            "best_wait_delay": float(self.action_to_wait_delay(action_id)),
        }

    def _counterfactual_score(self, cf_eval: dict[str, float]) -> float:
        return float(
            self.reward_cf_peak_weight * (cf_eval["peak_gain"] / self.baseline_peak_ref)
            + self.reward_cf_area_weight * (cf_eval["area_gain"] / max(1.0, self.cf_area_ref))
            - self.reward_cf_finish_weight * (cf_eval["finish_loss"] / self.baseline_makespan_ref)
        )

    def _mode_bias_reward(self, action_id: int) -> float:
        if action_id == ACTION_START_SLOW:
            return -self.slow_penalty
        if action_id == ACTION_START_FAST:
            return self.fast_reward
        return 0.0

    def reference_action(self, qc_id: int) -> int:
        qc_state = self.qc[qc_id]
        key = (qc_id, int(qc_state["task_idx"]))
        ref_item = self.opt_schedule_map.get(key)
        if ref_item is None:
            return ACTION_START_NORMAL
        ref_start = int(ref_item["start"])
        ref_mode = str(ref_item["mode"])
        if self.t < ref_start:
            return delay_to_wait_action(ref_start - self.t)
        return mode_to_action(ref_mode)

    def best_counterfactual_action(self, qc_id: int) -> tuple[int, dict[int, float]]:
        scores: dict[int, float] = {}
        feasible = self.enumerate_feasible_actions(qc_id)
        if not feasible:
            return ACTION_WAIT_1, scores
        for action_id in feasible:
            cf_eval = self._evaluate_counterfactual(qc_id, action_id, ACTION_START_NORMAL)
            scores[action_id] = self._counterfactual_score(cf_eval)
        best_action = max(scores.items(), key=lambda item: item[1])[0]
        return best_action, scores

    def _congestion_area(self, power_trace: np.ndarray | list[float]) -> float:
        trace = np.asarray(power_trace, dtype=np.float32)
        if trace.size == 0:
            return 0.0
        normalized = trace / self.baseline_peak_ref
        excess = np.clip(normalized - self.power_margin, a_min=0.0, a_max=None)
        return float(np.sum(np.power(excess, self.power_exponent)))

    def _preview_start_action(self, qc_id: int, mode_name: str) -> dict[str, Any]:
        return self._preview_with_delay(qc_id=qc_id, mode_name=mode_name, delay=0)

    def _preview_with_delay(self, qc_id: int, mode_name: str, delay: int) -> dict[str, Any]:
        task = self._current_task(qc_id)
        if task is None:
            return {
                "planned_start": self.t + delay,
                "mode_name": mode_name,
                "predicted_peak": self.peak,
                "predicted_finish": self.t + delay,
                "curve": np.zeros(0, dtype=np.float32),
                "committed_future_mean": 0.0,
                "committed_future_max": 0.0,
                "overlap_mass": 0.0,
                "incremental_peak": 0.0,
            }
        curve = self._mode_curve(task, mode_name)
        base_forecast = self._forecast_committed_equipment_power(self.lookahead + max(0, delay))
        committed_future_mean = float(np.mean(base_forecast)) if len(base_forecast) > 0 else 0.0
        committed_future_max = float(np.max(base_forecast)) if len(base_forecast) > 0 else 0.0
        forecast = self._forecast_committed_equipment_power(self.lookahead + max(0, delay), {qc_id: (delay, curve)})
        future_peak = float(np.max(forecast)) if len(forecast) > 0 else 0.0
        predicted_peak = max(self.peak, future_peak)
        overlap_mass = 0.0
        if len(base_forecast) > delay:
            available = min(len(curve), len(base_forecast) - delay)
            if available > 0:
                base_seg = base_forecast[delay:delay + available]
                curve_seg = np.maximum(curve[:available], 0.0)
                overlap_mass = float(np.sum(np.minimum(base_seg, curve_seg)))
        return {
            "planned_start": self.t + delay,
            "mode_name": mode_name,
            "predicted_peak": predicted_peak,
            "predicted_finish": self.t + delay + len(curve),
            "curve": curve,
            "committed_future_mean": committed_future_mean,
            "committed_future_max": committed_future_max,
            "overlap_mass": overlap_mass,
            "incremental_peak": max(0.0, predicted_peak - self.peak),
        }

    def _preview_wait_then_start_normal(self, qc_id: int) -> dict[str, Any]:
        return self._preview_with_delay(qc_id=qc_id, mode_name="normal", delay=1)

    def preview_action(self, qc_id: int, action_id: int) -> dict[str, Any]:
        wait_delay = self.action_to_wait_delay(action_id)
        if wait_delay > 0:
            return self._preview_with_delay(qc_id=qc_id, mode_name="normal", delay=wait_delay)
        mode_name = self.action_to_mode(action_id)
        if mode_name is None:
            raise ValueError(f"Unknown action id {action_id}")
        return self._preview_start_action(qc_id, mode_name)

    def evaluate_joint_action(self, actions: dict[int, int]) -> dict[str, float]:
        extra_starts: dict[int, tuple[int, np.ndarray]] = {}
        for qc_id, action_id in actions.items():
            preview = self.preview_action(qc_id, action_id)
            extra_starts[qc_id] = (self.action_to_wait_delay(action_id), preview["curve"])
        forecast = self._forecast_committed_equipment_power(self.lookahead, extra_starts)
        predicted_peak = max(self.peak, float(np.max(forecast)) if len(forecast) > 0 else 0.0)
        predicted_mean_power = float(np.mean(forecast)) if len(forecast) > 0 else 0.0
        return {
            "predicted_peak": predicted_peak,
            "predicted_mean_power": predicted_mean_power,
        }

    def enumerate_feasible_actions(self, qc_id: int) -> list[int]:
        if qc_id not in self._ready_qcs():
            return []
        start_actions = [
            ACTION_START_SLOW,
            ACTION_START_NORMAL,
            ACTION_START_FAST,
        ]
        feasible = list(start_actions)
        ref_align_metrics = self._action_alignment_metrics(qc_id, 0, "normal")
        best_start_score = max(
            self._alignment_eval_for_action(qc_id, action_id, ref_metrics=ref_align_metrics)["score"]
            for action_id in start_actions
        )
        for wait_action in self.wait_action_ids:
            wait_align = self._alignment_eval_for_action(qc_id, wait_action, ref_metrics=ref_align_metrics)
            if wait_align["score"] > best_start_score + 1e-6:
                feasible.append(wait_action)
        return feasible

    def _start_task(self, qc_id: int, mode_name: str) -> None:
        task = self._current_task(qc_id)
        if task is None:
            return
        curve = self._mode_curve(task, mode_name)
        self.qc[qc_id]["mode"] = self.WORK
        self.qc[qc_id]["curve"] = curve
        self.qc[qc_id]["prog"] = 0
        self.qc[qc_id]["power"] = float(curve[0]) if len(curve) > 0 else 0.0
        self.qc[qc_id]["start_time"] = self.t
        self.qc[qc_id]["wait_remain"] = 0

    def _start_wait(self, qc_id: int, wait_delay: int) -> None:
        self.qc[qc_id]["mode"] = self.WAITING
        self.qc[qc_id]["wait_total"] += int(wait_delay)
        self.qc[qc_id]["wait_remain"] = int(wait_delay)
        self.qc[qc_id]["curve"] = None
        self.qc[qc_id]["prog"] = 0
        self.qc[qc_id]["power"] = 0.0
        self.qc[qc_id]["start_time"] = None

    def _advance_one_second(self) -> tuple[float, dict[str, float]]:
        current_power = 0.0

        for qc_id, qc_state in enumerate(self.qc):
            if qc_state["mode"] == self.WAITING:
                qc_state["wait_remain"] = max(0, int(qc_state["wait_remain"]) - 1)
                qc_state["power"] = 0.0
                if qc_state["wait_remain"] <= 0:
                    qc_state["mode"] = self.IDLE
                continue

            if qc_state["mode"] != self.WORK or qc_state["curve"] is None:
                qc_state["power"] = 0.0
                continue

            curve = qc_state["curve"]
            prog = int(qc_state["prog"])
            power = float(curve[prog]) if prog < len(curve) else 0.0
            qc_state["power"] = power
            current_power += power

            qc_state["prog"] = prog + 1
            if qc_state["prog"] >= len(curve):
                qc_state["mode"] = self.IDLE
                qc_state["curve"] = None
                qc_state["power"] = 0.0
                qc_state["prog"] = 0
                qc_state["start_time"] = None
                qc_state["wait_remain"] = 0
                qc_state["task_idx"] += 1
                self.completed_tasks += 1

        self.equipment_power = current_power
        self.peak = max(self.peak, current_power)
        self.power_history.append(current_power)

        normalized_power = max(0.0, self.equipment_power / self.baseline_peak_ref)
        excess_power = max(0.0, normalized_power - self.power_margin)
        reward_power = -self.reward_power_weight * float(np.power(excess_power, self.power_exponent))
        reward = reward_power

        self.reward_power_total += reward_power
        self.t += 1

        return reward, {
            "reward_power": reward_power,
        }

    def _global_state(self) -> np.ndarray:
        forecast = self._forecast_reference_total_power(self.state_trace_horizon)
        future_mean = float(np.mean(forecast)) if len(forecast) > 0 else 0.0
        future_max = float(np.max(forecast)) if len(forecast) > 0 else 0.0
        if len(forecast) > 0 and future_max > 0:
            future_peak_slot = int(np.argmax(forecast)) / max(1, len(forecast))
            congestion_ratio = float(np.mean(forecast >= 0.8 * future_max))
        else:
            future_peak_slot = 0.0
            congestion_ratio = 0.0
        trace_bins = self._downsample_trace(forecast, self.state_trace_bins) / self.power_scale
        return np.concatenate(
            [
                np.asarray(
                    [
                        self.t / max(1, self.horizon),
                        self.equipment_power / self.power_scale,
                        self.peak / self.power_scale,
                        future_mean / self.power_scale,
                        future_max / self.power_scale,
                        future_peak_slot,
                        congestion_ratio,
                    ],
                    dtype=np.float32,
                ),
                trace_bins.astype(np.float32, copy=False),
            ]
        )

    def _local_state_for_qc(self, qc_id: int) -> np.ndarray:
        qc_state = self.qc[qc_id]
        task = self._current_task(qc_id)
        if task is None:
            return np.zeros(self.local_state_dim, dtype=np.float32)

        if qc_state["mode"] == self.IDLE and self.t >= self.initial_phase[qc_id]:
            cf_wait_1 = self._evaluate_counterfactual(qc_id, ACTION_WAIT_1)
            cf_wait_2 = self._evaluate_counterfactual(qc_id, ACTION_WAIT_2)
            cf_wait_4 = self._evaluate_counterfactual(qc_id, ACTION_WAIT_4)
            cf_wait_8 = self._evaluate_counterfactual(qc_id, ACTION_WAIT_8)
            cf_slow = self._evaluate_counterfactual(qc_id, ACTION_START_SLOW)
            cf_fast = self._evaluate_counterfactual(qc_id, ACTION_START_FAST)
            ref_align_metrics = self._action_alignment_metrics(qc_id, 0, "normal")
            wait1_align = self._best_wait_alignment_score(qc_id, ACTION_WAIT_1, ref_metrics=ref_align_metrics)
            wait2_align = self._best_wait_alignment_score(qc_id, ACTION_WAIT_2, ref_metrics=ref_align_metrics)
            wait4_align = self._best_wait_alignment_score(qc_id, ACTION_WAIT_4, ref_metrics=ref_align_metrics)
            wait8_align = self._best_wait_alignment_score(qc_id, ACTION_WAIT_8, ref_metrics=ref_align_metrics)
            slow_align = self._action_alignment_score(qc_id, 0, "slow", ref_metrics=ref_align_metrics)
            normal_align = self._action_alignment_score(qc_id, 0, "normal", ref_metrics=ref_align_metrics)
            fast_align = self._action_alignment_score(qc_id, 0, "fast", ref_metrics=ref_align_metrics)
        else:
            cf_wait_1 = {k: 0.0 for k in ("peak_gain", "area_gain", "finish_loss", "best_wait_delay")}
            cf_wait_2 = {k: 0.0 for k in ("peak_gain", "area_gain", "finish_loss", "best_wait_delay")}
            cf_wait_4 = {k: 0.0 for k in ("peak_gain", "area_gain", "finish_loss", "best_wait_delay")}
            cf_wait_8 = {k: 0.0 for k in ("peak_gain", "area_gain", "finish_loss", "best_wait_delay")}
            cf_slow = {k: 0.0 for k in ("peak_gain", "area_gain", "finish_loss")}
            cf_fast = {k: 0.0 for k in ("peak_gain", "area_gain", "finish_loss")}
            wait1_align = {k: 0.0 for k in ("score", "peak_gain", "area_gain", "finish_loss", "mode_hint")}
            wait2_align = {k: 0.0 for k in ("score", "peak_gain", "area_gain", "finish_loss", "mode_hint")}
            wait4_align = {k: 0.0 for k in ("score", "peak_gain", "area_gain", "finish_loss", "mode_hint")}
            wait8_align = {k: 0.0 for k in ("score", "peak_gain", "area_gain", "finish_loss", "mode_hint")}
            slow_align = {k: 0.0 for k in ("score", "peak_gain", "area_gain", "finish_loss")}
            normal_align = {k: 0.0 for k in ("score", "peak_gain", "area_gain", "finish_loss")}
            fast_align = {k: 0.0 for k in ("score", "peak_gain", "area_gain", "finish_loss")}
        base_forecast = self._forecast_other_qcs_committed_power(qc_id, self.lookahead)
        committed_future_mean = float(np.mean(base_forecast)) if len(base_forecast) > 0 else 0.0
        committed_future_max = float(np.max(base_forecast)) if len(base_forecast) > 0 else 0.0
        other_future_trace = self._forecast_reference_total_power(self.state_trace_horizon, exclude_qc_id=qc_id)
        other_future_trace_bins = self._downsample_trace(other_future_trace, self.local_other_trace_bins)
        wait1_window = self._best_wait_window_metrics(qc_id, ACTION_WAIT_1)
        wait2_window = self._best_wait_window_metrics(qc_id, ACTION_WAIT_2)
        wait4_window = self._best_wait_window_metrics(qc_id, ACTION_WAIT_4)
        wait8_window = self._best_wait_window_metrics(qc_id, ACTION_WAIT_8)

        task_count = max(1, len(self.tasks_by_qc[qc_id]))
        remaining_tasks = max(0, task_count - qc_state["task_idx"])

        feature_values: list[float] = [
            1.0 if qc_state["mode"] == self.IDLE else 0.0,
            1.0 if qc_state["mode"] == self.WORK else 0.0,
            1.0 if qc_state["mode"] == self.WAITING else 0.0,
            qc_state["task_idx"] / task_count,
            remaining_tasks / task_count,
            qc_state["wait_total"] / max(1, self.horizon),
            qc_state["wait_remain"] / max(1, self.wait_delay_candidates[-1]),
            task["mode_durations"]["slow"] / 100.0,
            task["mode_durations"]["normal"] / 100.0,
            task["mode_durations"]["fast"] / 100.0,
            task["mode_peaks"]["slow"] / self.power_scale,
            task["mode_peaks"]["normal"] / self.power_scale,
            task["mode_peaks"]["fast"] / self.power_scale,
            self._remaining_chain_normal_duration(qc_id) / self.baseline_makespan_ref,
            self._remaining_chain_normal_peak_proxy(qc_id) / self.power_scale,
            committed_future_mean / self.power_scale,
            committed_future_max / self.power_scale,
            cf_wait_1["peak_gain"] / self.baseline_peak_ref,
            cf_wait_1["area_gain"] / max(1.0, self.cf_area_ref),
            cf_wait_1["finish_loss"] / self.baseline_makespan_ref,
            cf_wait_2["peak_gain"] / self.baseline_peak_ref,
            cf_wait_2["area_gain"] / max(1.0, self.cf_area_ref),
            cf_wait_2["finish_loss"] / self.baseline_makespan_ref,
            cf_wait_4["peak_gain"] / self.baseline_peak_ref,
            cf_wait_4["area_gain"] / max(1.0, self.cf_area_ref),
            cf_wait_4["finish_loss"] / self.baseline_makespan_ref,
            cf_wait_8["peak_gain"] / self.baseline_peak_ref,
            cf_wait_8["area_gain"] / max(1.0, self.cf_area_ref),
            cf_wait_8["finish_loss"] / self.baseline_makespan_ref,
            wait1_window["other_mean"] / self.power_scale,
            wait1_window["other_max"] / self.power_scale,
            wait1_window["joint_peak"] / self.power_scale,
            wait2_window["other_mean"] / self.power_scale,
            wait2_window["other_max"] / self.power_scale,
            wait2_window["joint_peak"] / self.power_scale,
            wait4_window["other_mean"] / self.power_scale,
            wait4_window["other_max"] / self.power_scale,
            wait4_window["joint_peak"] / self.power_scale,
            wait8_window["other_mean"] / self.power_scale,
            wait8_window["other_max"] / self.power_scale,
            wait8_window["joint_peak"] / self.power_scale,
            cf_slow["peak_gain"] / self.baseline_peak_ref,
            cf_slow["area_gain"] / max(1.0, self.cf_area_ref),
            cf_slow["finish_loss"] / self.baseline_makespan_ref,
            cf_fast["peak_gain"] / self.baseline_peak_ref,
            cf_fast["area_gain"] / max(1.0, self.cf_area_ref),
            cf_fast["finish_loss"] / self.baseline_makespan_ref,
        ]

        feature_values.extend((other_future_trace_bins / self.power_scale).tolist())
        for wait_window in (wait1_window, wait2_window, wait4_window, wait8_window):
            feature_values.extend((wait_window["other_trace_bins"] / self.power_scale).tolist())
            feature_values.extend((wait_window["joint_trace_bins"] / self.power_scale).tolist())
        feature_values.extend(
            [
                wait1_align["score"],
                wait2_align["score"],
                wait4_align["score"],
                wait8_align["score"],
                slow_align["score"],
                normal_align["score"],
                fast_align["score"],
                wait1_align["mode_hint"],
                wait2_align["mode_hint"],
                wait4_align["mode_hint"],
                wait8_align["mode_hint"],
            ]
        )

        return np.asarray(feature_values, dtype=np.float32)

    def dispatch(self) -> tuple[list[int], np.ndarray, list[np.ndarray], np.ndarray, bool]:
        done = self._all_done() or self.t >= self.horizon
        ready = [] if done else self._ready_qcs()
        s_global = self._global_state()
        s_local = [self._local_state_for_qc(qc_id) for qc_id in range(self.qc_num)]
        mask = np.zeros((self.qc_num, self.action_dim), dtype=np.float32)
        for qc_id in ready:
            feasible = self.enumerate_feasible_actions(qc_id)
            mask[qc_id, feasible] = 1.0
        busy = (len(ready) == 0) and (not done)
        return ready, s_global, s_local, mask, busy

    def step(
        self,
        actions: dict[int, int],
    ) -> tuple[list[int], np.ndarray, list[np.ndarray], np.ndarray, bool, float, bool, dict[str, Any]]:
        ready_before = self._ready_qcs()
        started_qcs: set[int] = set()
        actual_actions = {qc_id: int(actions.get(qc_id, ACTION_WAIT_1)) for qc_id in ready_before}
        cf_evals: list[dict[str, float]] = []
        alignment_evals: list[dict[str, float]] = []
        mode_bias_values: list[float] = []
        if ready_before:
            for qc_id in ready_before:
                ref_align_metrics = self._action_alignment_metrics(qc_id, 0, "normal")
                cf_eval = self._evaluate_counterfactual(qc_id, actual_actions[qc_id], ACTION_START_NORMAL)
                alignment_eval = self._alignment_eval_for_action(qc_id, actual_actions[qc_id], ref_metrics=ref_align_metrics)
                cf_evals.append(cf_eval)
                alignment_evals.append(alignment_eval)
                mode_bias_values.append(self._mode_bias_reward(actual_actions[qc_id]))
            reward_cf = float(np.mean([self._counterfactual_score(item) for item in cf_evals]))
            reward_alignment = self.reward_alignment_weight * float(
                np.mean([item["score"] for item in alignment_evals])
            )
            reward_mode_bias = float(np.mean(mode_bias_values)) if mode_bias_values else 0.0
            self.cf_peak_gain_sum += float(np.sum([item["peak_gain"] for item in cf_evals]))
            self.cf_area_gain_sum += float(np.sum([item["area_gain"] for item in cf_evals]))
            self.cf_finish_loss_sum += float(np.sum([item["finish_loss"] for item in cf_evals]))
            self.cf_eval_count += len(cf_evals)
            self.alignment_score_sum += float(np.sum([item["score"] for item in alignment_evals]))
            self.alignment_score_count += len(alignment_evals)
        else:
            reward_cf = 0.0
            reward_alignment = 0.0
            reward_mode_bias = 0.0

        for qc_id in ready_before:
            action_id = actual_actions[qc_id]
            wait_delay = self.action_to_wait_delay(action_id)
            if wait_delay > 0:
                self._start_wait(qc_id, wait_delay)
                continue
            mode_name = self.action_to_mode(action_id)
            if mode_name is None:
                self._start_wait(qc_id, 1)
                continue
            self._start_task(qc_id, mode_name)
            started_qcs.add(qc_id)

        reward, reward_terms = self._advance_one_second()
        reward += reward_cf
        reward += reward_alignment
        reward += reward_mode_bias
        self.reward_cf_total += reward_cf
        self.reward_alignment_total += reward_alignment
        self.reward_mode_bias_total += reward_mode_bias
        done = self._all_done() or self.t >= self.horizon
        completion_ratio = self.completed_tasks / max(1, self.total_tasks)

        if done:
            peak_gap = (self.peak - self.baseline_peak_ref) / self.baseline_peak_ref
            makespan_gap = (self.t - self.baseline_makespan_ref) / self.baseline_makespan_ref
            completion_shortfall = 1.0 - completion_ratio
            terminal_reward = (
                -self.terminal_peak_weight * peak_gap
                -self.terminal_time_weight * makespan_gap
                -self.terminal_incomplete_weight * completion_shortfall
            )
            reward += terminal_reward
            self.reward_terminal_total += terminal_reward
        else:
            terminal_reward = 0.0

        free, s_global, s_local, mask, busy = self.dispatch()
        info = {
            "t": self.t,
            "equipment_power": self.equipment_power,
            "peak_equipment": self.peak,
            "completion_ratio": completion_ratio,
            "reward_power": reward_terms["reward_power"],
            "reward_cf": reward_cf,
            "reward_alignment": reward_alignment,
            "reward_mode_bias": reward_mode_bias,
            "reward_terminal": terminal_reward,
            "reward_power_total": self.reward_power_total,
            "reward_cf_total": self.reward_cf_total,
            "reward_alignment_total": self.reward_alignment_total,
            "reward_mode_bias_total": self.reward_mode_bias_total,
            "reward_terminal_total": self.reward_terminal_total,
            "cf_peak_gain_mean": self.cf_peak_gain_sum / max(1, self.cf_eval_count),
            "cf_area_gain_mean": self.cf_area_gain_sum / max(1, self.cf_eval_count),
            "cf_finish_loss_mean": self.cf_finish_loss_sum / max(1, self.cf_eval_count),
            "alignment_score_mean": self.alignment_score_sum / max(1, self.alignment_score_count),
        }
        return free, s_global, s_local, mask, busy, reward, done, info
