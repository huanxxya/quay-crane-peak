from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any
import argparse
import json

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env_sstn_aligned import ACTION_LABELS, ACTION_START_NORMAL, SSTNAlignedPeakEnv, WAIT_ACTION_TO_DELAY
from ppo_minimal import PPOAgent, PPOArgs, ReplayBuffer
from scenario_sstn_aligned import load_sstn_run_as_scenario


def build_env_from_run(
    run_dir: str,
    reward_power_weight: float,
    power_exponent: float,
    power_margin: float,
    reward_cf_peak_weight: float,
    reward_cf_area_weight: float,
    reward_cf_finish_weight: float,
    reward_alignment_weight: float,
    slow_penalty: float,
    fast_reward: float,
    terminal_peak_weight: float,
    terminal_time_weight: float,
    terminal_incomplete_weight: float,
    lookahead: int,
    cf_horizon: int,
) -> SSTNAlignedPeakEnv:
    scenario = load_sstn_run_as_scenario(run_dir, drop_base_load=True)
    return SSTNAlignedPeakEnv(
        scenario=scenario,
        reward_power_weight=reward_power_weight,
        power_exponent=power_exponent,
        power_margin=power_margin,
        reward_cf_peak_weight=reward_cf_peak_weight,
        reward_cf_area_weight=reward_cf_area_weight,
        reward_cf_finish_weight=reward_cf_finish_weight,
        reward_alignment_weight=reward_alignment_weight,
        slow_penalty=slow_penalty,
        fast_reward=fast_reward,
        terminal_peak_weight=terminal_peak_weight,
        terminal_time_weight=terminal_time_weight,
        terminal_incomplete_weight=terminal_incomplete_weight,
        lookahead=lookahead,
        cf_horizon=cf_horizon,
    )


def run_policy_episode(
    env: SSTNAlignedPeakEnv,
    agent: PPOAgent | None = None,
    deterministic: bool = True,
    capture_trace: bool = False,
) -> dict[str, Any]:
    ready, s_global, s_local, mask, busy = env.reset()
    done = False
    reward_total = 0.0
    action_counter: Counter[str] = Counter()
    reference_counter: Counter[str] = Counter()
    cf_best_counter: Counter[str] = Counter()
    policy_ref_match = 0
    cf_ref_match = 0
    policy_wait_match = 0
    cf_wait_match = 0
    policy_wait_beneficial_match = 0
    decision_count = 0
    beneficial_wait_count = 0
    policy_wait_count = 0
    reference_wait_count = 0
    cf_wait_count = 0
    best_wait_delay_sum = 0.0
    best_wait_peak_gain_sum = 0.0
    info = {
        "peak_equipment": 0.0,
        "completion_ratio": 0.0,
        "reward_power_total": 0.0,
        "reward_cf_total": 0.0,
        "reward_alignment_total": 0.0,
        "reward_mode_bias_total": 0.0,
        "reward_terminal_total": 0.0,
        "cf_peak_gain_mean": 0.0,
        "cf_area_gain_mean": 0.0,
        "cf_finish_loss_mean": 0.0,
        "alignment_score_mean": 0.0,
    }

    while not done:
        if busy:
            ready, s_global, s_local, mask, busy, reward, done, info = env.step({})
            reward_total += reward
            continue

        actions: dict[int, int] = {}
        for qc_id in ready:
            ref_action = env.reference_action(qc_id)
            cf_best_action, cf_scores = env.best_counterfactual_action(qc_id)
            wait_scores = {aid: score for aid, score in cf_scores.items() if aid in WAIT_ACTION_TO_DELAY}
            if wait_scores:
                best_wait_action = max(wait_scores.items(), key=lambda item: item[1])[0]
                cf_wait_eval = env._evaluate_counterfactual(qc_id, best_wait_action)
            else:
                best_wait_action = None
                cf_wait_eval = {"best_wait_delay": 0.0, "peak_gain": 0.0}
            reference_counter[ACTION_LABELS[ref_action]] += 1
            cf_best_counter[ACTION_LABELS[cf_best_action]] += 1
            if agent is None:
                action = ACTION_START_NORMAL
            elif deterministic:
                action = agent.evaluate(s_global, s_local[qc_id], mask[qc_id])
            else:
                action, _ = agent.choose_action(s_global, s_local[qc_id], mask[qc_id])
            actions[qc_id] = action
            action_counter[ACTION_LABELS[action]] += 1
            decision_count += 1
            if action == ref_action:
                policy_ref_match += 1
            if cf_best_action == ref_action:
                cf_ref_match += 1
            ref_wait = int(ref_action in WAIT_ACTION_TO_DELAY)
            policy_wait = int(action in WAIT_ACTION_TO_DELAY)
            cf_wait = int(cf_best_action in WAIT_ACTION_TO_DELAY)
            policy_wait_count += policy_wait
            reference_wait_count += ref_wait
            cf_wait_count += cf_wait
            if ref_wait == policy_wait:
                policy_wait_match += 1
            if ref_wait == cf_wait:
                cf_wait_match += 1
            wait_score = max(wait_scores.values()) if wait_scores else float("-inf")
            normal_score = cf_scores.get(ACTION_START_NORMAL, float("-inf"))
            wait_beneficial = int(wait_score > normal_score)
            beneficial_wait_count += wait_beneficial
            best_wait_delay_sum += float(cf_wait_eval.get("best_wait_delay", 0.0))
            best_wait_peak_gain_sum += float(cf_wait_eval.get("peak_gain", 0.0))
            if policy_wait == wait_beneficial:
                policy_wait_beneficial_match += 1

        ready, s_global, s_local, mask, busy, reward, done, info = env.step(actions)
        reward_total += reward

    result = {
        "reward_total": reward_total,
        "peak_equipment": float(info["peak_equipment"]),
        "completion_ratio": float(info["completion_ratio"]),
        "reward_power_total": float(info["reward_power_total"]),
        "reward_cf_total": float(info["reward_cf_total"]),
        "reward_alignment_total": float(info["reward_alignment_total"]),
        "reward_mode_bias_total": float(info["reward_mode_bias_total"]),
        "reward_terminal_total": float(info["reward_terminal_total"]),
        "cf_peak_gain_mean": float(info["cf_peak_gain_mean"]),
        "cf_area_gain_mean": float(info["cf_area_gain_mean"]),
        "cf_finish_loss_mean": float(info["cf_finish_loss_mean"]),
        "alignment_score_mean": float(info["alignment_score_mean"]),
        "finish_t": float(env.t),
        "policy_ref_match_accuracy": policy_ref_match / max(1, decision_count),
        "cf_rank_accuracy": cf_ref_match / max(1, decision_count),
        "policy_wait_alignment_accuracy": policy_wait_match / max(1, decision_count),
        "cf_wait_alignment_accuracy": cf_wait_match / max(1, decision_count),
        "policy_wait_beneficial_accuracy": policy_wait_beneficial_match / max(1, decision_count),
        "beneficial_wait_rate": beneficial_wait_count / max(1, decision_count),
        "policy_wait_rate": policy_wait_count / max(1, decision_count),
        "reference_wait_rate": reference_wait_count / max(1, decision_count),
        "cf_wait_rate": cf_wait_count / max(1, decision_count),
        "best_wait_delay_mean": best_wait_delay_sum / max(1, decision_count),
        "best_wait_peak_gain_mean": best_wait_peak_gain_sum / max(1, decision_count),
        "decision_count": float(decision_count),
    }
    for label in ACTION_LABELS:
        result[f"action_count_{label}"] = float(action_counter[label])
        result[f"reference_action_count_{label}"] = float(reference_counter[label])
        result[f"cf_best_action_count_{label}"] = float(cf_best_counter[label])
    if capture_trace:
        result["equipment_power_trace"] = [float(x) for x in env.power_history]
    return result


def collect_training_batch(env: SSTNAlignedPeakEnv, agent: PPOAgent, replay_buffer: ReplayBuffer) -> int:
    replay_buffer.reset()
    steps_collected = 0

    while replay_buffer.count < replay_buffer.batch_size:
        ready, s_global, s_local, mask, busy = env.reset()
        done = False

        while not done and replay_buffer.count < replay_buffer.batch_size:
            if busy:
                ready, s_global, s_local, mask, busy, _reward, done, _info = env.step({})
                steps_collected += 1
                continue

            actions: dict[int, int] = {}
            logprobs: dict[int, float] = {}
            for qc_id in ready:
                action, logprob = agent.choose_action(s_global, s_local[qc_id], mask[qc_id])
                actions[qc_id] = action
                logprobs[qc_id] = logprob

            ready_next, s_global_next, s_local_next, mask_next, busy_next, reward, done, _info = env.step(actions)
            for qc_id in ready:
                if replay_buffer.count >= replay_buffer.batch_size:
                    break
                replay_buffer.store(
                    s_global=s_global,
                    s_local=s_local[qc_id],
                    action=actions[qc_id],
                    action_logprob=logprobs[qc_id],
                    reward=reward,
                    s_global_next=s_global_next,
                    s_local_next=s_local_next[qc_id],
                    done=float(done),
                    delta_t=1.0,
                    mask=mask[qc_id],
                )

            ready, s_global, s_local, mask, busy = ready_next, s_global_next, s_local_next, mask_next, busy_next
            steps_collected += 1

    return steps_collected


def evaluate_agent(env: SSTNAlignedPeakEnv, agent: PPOAgent | None = None) -> dict[str, float]:
    rollout = run_policy_episode(env, agent=agent, deterministic=True)
    baseline_peak = float(env.scenario["baseline_reference"]["peak_equipment"])
    opt_peak = float(env.scenario["opt_reference"]["peak_equipment"])
    baseline_makespan = float(env.scenario["baseline_reference"]["makespan"])
    opt_makespan = float(env.scenario["opt_reference"]["makespan"])
    rl_peak = float(rollout["peak_equipment"])
    reduction_vs_baseline = (baseline_peak - rl_peak) / baseline_peak if baseline_peak > 0 else 0.0
    gap_to_optimum = (rl_peak - opt_peak) / baseline_peak if baseline_peak > 0 else 0.0
    makespan_gap_vs_baseline = (rollout["finish_t"] - baseline_makespan) / max(1.0, baseline_makespan)
    makespan_gap_vs_optimum = (rollout["finish_t"] - opt_makespan) / max(1.0, baseline_makespan)
    if rollout["completion_ratio"] < 0.999:
        selection_score = -1000.0 - (1.0 - rollout["completion_ratio"])
    else:
        selection_score = reduction_vs_baseline - 0.5 * max(0.0, makespan_gap_vs_baseline)
    return {
        "baseline_peak_equipment": baseline_peak,
        "baseline_makespan": baseline_makespan,
        "opt_peak_equipment": opt_peak,
        "opt_makespan": opt_makespan,
        "rl_peak_equipment": rl_peak,
        "reduction_vs_baseline": reduction_vs_baseline,
        "gap_to_optimum": gap_to_optimum,
        "makespan_gap_vs_baseline": makespan_gap_vs_baseline,
        "makespan_gap_vs_optimum": makespan_gap_vs_optimum,
        "selection_score": selection_score,
        "target_40_met": float(reduction_vs_baseline >= 0.40),
        **rollout,
    }


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sum_crane_power_trace(solution_payload: dict[str, Any]) -> list[float]:
    crane_power = solution_payload.get("crane_power", {})
    if not crane_power:
        return []
    ordered_keys = sorted(crane_power.keys(), key=int)
    horizon = max(len(crane_power[key]) for key in ordered_keys)
    total = [0.0] * horizon
    for key in ordered_keys:
        trace = crane_power[key]
        for idx, value in enumerate(trace):
            total[idx] += float(value)
    return total


def load_reference_equipment_traces(env: SSTNAlignedPeakEnv) -> dict[str, list[float]]:
    run_dir = Path(env.scenario["config"]["run_dir"])
    baseline_solution = _load_json(run_dir / "baseline_solution.json")
    optimum_solution = _load_json(run_dir / "solution.json")
    return {
        "baseline": _sum_crane_power_trace(baseline_solution),
        "optimum": _sum_crane_power_trace(optimum_solution),
    }


def save_peak_curve_artifacts(
    output_dir: Path,
    env: SSTNAlignedPeakEnv,
    agent: PPOAgent,
    eval_summary: dict[str, float],
) -> None:
    rollout = run_policy_episode(env, agent=agent, deterministic=True, capture_trace=True)
    rl_trace = [float(x) for x in rollout.get("equipment_power_trace", [])]
    reference_traces = load_reference_equipment_traces(env)
    baseline_trace = reference_traces["baseline"]
    optimum_trace = reference_traces["optimum"]

    trace_payload = {
        "baseline_equipment_trace": baseline_trace,
        "optimum_equipment_trace": optimum_trace,
        "best_rl_equipment_trace": rl_trace,
        "summary": eval_summary,
    }
    save_summary(output_dir / "best_power_traces.json", trace_payload)

    fig, ax = plt.subplots(figsize=(11, 6))
    curve_specs = [
        ("Baseline", baseline_trace, "#6c757d", "--"),
        ("SSTN optimum", optimum_trace, "#1f77b4", "-."),
        ("Best RL", rl_trace, "#d62728", "-"),
    ]
    for label, trace, color, linestyle in curve_specs:
        if not trace:
            continue
        xs = list(range(len(trace)))
        peak_value = max(trace)
        peak_idx = max(range(len(trace)), key=lambda idx: trace[idx])
        ax.plot(xs, trace, label=f"{label} peak={peak_value:.2f}", color=color, linestyle=linestyle, linewidth=2.0)
        ax.scatter([peak_idx], [peak_value], color=color, s=36, zorder=3)

    ax.set_title(
        "Best RL Equipment Power Trace Comparison\n"
        f"Reduction vs baseline: {eval_summary['reduction_vs_baseline']:.2%}, "
        f"makespan gap: {eval_summary['makespan_gap_vs_baseline']:.2%}"
    )
    ax.set_xlabel("Time step (s)")
    ax.set_ylabel("Equipment power")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "best_peak_curve_comparison.png", dpi=200)
    plt.close(fig)


def save_summary(path: Path, payload: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on SSTN-aligned QC peak-shaving environment.")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--output_dir", default=r"C:\Users\huanx\Desktop\Codex\peak\sstn_aligned_rl\outputs")
    parser.add_argument("--max_train_steps", type=int, default=20000)
    parser.add_argument("--eval_freq", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--mini_batch_size", type=int, default=128)
    parser.add_argument("--hidden_width", type=int, default=128)
    parser.add_argument("--lr_actor", type=float, default=1e-4)
    parser.add_argument("--lr_critic", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lamda", type=float, default=0.95)
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--k_epochs", type=int, default=4)
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument("--reward_power_weight", type=float, default=1.0)
    parser.add_argument("--power_exponent", type=float, default=6.0)
    parser.add_argument("--power_margin", type=float, default=0.5)
    parser.add_argument("--reward_cf_peak_weight", type=float, default=0.5)
    parser.add_argument("--reward_cf_area_weight", type=float, default=0.3)
    parser.add_argument("--reward_cf_finish_weight", type=float, default=0.5)
    parser.add_argument("--reward_alignment_weight", type=float, default=0.25)
    parser.add_argument("--slow_penalty", type=float, default=0.01)
    parser.add_argument("--fast_reward", type=float, default=0.01)
    parser.add_argument("--terminal_peak_weight", type=float, default=2.0)
    parser.add_argument("--terminal_time_weight", type=float, default=4.0)
    parser.add_argument("--terminal_incomplete_weight", type=float, default=40.0)
    parser.add_argument("--lookahead", type=int, default=8)
    parser.add_argument("--cf_horizon", type=int, default=128)
    args = parser.parse_args()

    env = build_env_from_run(
        run_dir=args.run_dir,
        reward_power_weight=args.reward_power_weight,
        power_exponent=args.power_exponent,
        power_margin=args.power_margin,
        reward_cf_peak_weight=args.reward_cf_peak_weight,
        reward_cf_area_weight=args.reward_cf_area_weight,
        reward_cf_finish_weight=args.reward_cf_finish_weight,
        reward_alignment_weight=args.reward_alignment_weight,
        slow_penalty=args.slow_penalty,
        fast_reward=args.fast_reward,
        terminal_peak_weight=args.terminal_peak_weight,
        terminal_time_weight=args.terminal_time_weight,
        terminal_incomplete_weight=args.terminal_incomplete_weight,
        lookahead=args.lookahead,
        cf_horizon=args.cf_horizon,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ppo_args = PPOArgs(
        global_dim=env.global_state_dim,
        local_dim=env.local_state_dim,
        action_dim=env.action_dim,
        batch_size=args.batch_size,
        mini_batch_size=args.mini_batch_size,
        hidden_width=args.hidden_width,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        gamma=args.gamma,
        lamda=args.lamda,
        epsilon=args.epsilon,
        k_epochs=args.k_epochs,
        entropy_coef=args.entropy_coef,
    )
    agent = PPOAgent(ppo_args)
    replay_buffer = ReplayBuffer(
        batch_size=ppo_args.batch_size,
        global_dim=ppo_args.global_dim,
        local_dim=ppo_args.local_dim,
        action_dim=ppo_args.action_dim,
    )

    baseline_eval = evaluate_agent(env, agent=None)
    print(
        "[reference] baseline_peak={:.6f}, optimum_peak={:.6f}, target_reduction={:.2%}".format(
            baseline_eval["baseline_peak_equipment"],
            baseline_eval["opt_peak_equipment"],
            (baseline_eval["baseline_peak_equipment"] - baseline_eval["opt_peak_equipment"])
            / max(1e-9, baseline_eval["baseline_peak_equipment"]),
        )
    )

    total_steps = 0
    best_score = baseline_eval["selection_score"]
    last_eval: dict[str, float] = baseline_eval
    best_saved = False

    while total_steps < args.max_train_steps:
        collected = collect_training_batch(env, agent, replay_buffer)
        total_steps += collected
        agent.update(replay_buffer)

        if total_steps % args.eval_freq < collected or total_steps >= args.max_train_steps:
            eval_summary = evaluate_agent(env, agent=agent)
            last_eval = eval_summary
            print(
                "[eval] steps={} rl_peak={:.6f} baseline={:.6f} optimum={:.6f} reduction={:.2%} gap={:.2%} finish_t={:.0f}".format(
                    total_steps,
                    eval_summary["rl_peak_equipment"],
                    eval_summary["baseline_peak_equipment"],
                    eval_summary["opt_peak_equipment"],
                    eval_summary["reduction_vs_baseline"],
                    eval_summary["gap_to_optimum"],
                    eval_summary["finish_t"],
                )
            )
            print(
                "[eval] reward_power_total={:.6f} reward_cf_total={:.6f} reward_alignment_total={:.6f} reward_terminal_total={:.6f}".format(
                    eval_summary["reward_power_total"],
                    eval_summary["reward_cf_total"],
                    eval_summary["reward_alignment_total"],
                    eval_summary["reward_terminal_total"],
                )
            )
            print(
                "[eval] reward_mode_bias_total={:.6f}".format(
                    eval_summary["reward_mode_bias_total"],
                )
            )
            print(
                "[eval] cf_peak_gain_mean={:.6f} cf_area_gain_mean={:.6f} cf_finish_loss_mean={:.6f} align_score_mean={:.6f} makespan_gap_base={:.2%} score={:.6f}".format(
                    eval_summary["cf_peak_gain_mean"],
                    eval_summary["cf_area_gain_mean"],
                    eval_summary["cf_finish_loss_mean"],
                    eval_summary["alignment_score_mean"],
                    eval_summary["makespan_gap_vs_baseline"],
                    eval_summary["selection_score"],
                )
            )
            print(
                "[eval] cf_rank_accuracy={:.2%} policy_ref_match_accuracy={:.2%}".format(
                    eval_summary["cf_rank_accuracy"],
                    eval_summary["policy_ref_match_accuracy"],
                )
            )
            print(
                "[eval] policy_wait_alignment={:.2%} cf_wait_alignment={:.2%} policy_wait_beneficial={:.2%} beneficial_wait_rate={:.2%}".format(
                    eval_summary["policy_wait_alignment_accuracy"],
                    eval_summary["cf_wait_alignment_accuracy"],
                    eval_summary["policy_wait_beneficial_accuracy"],
                    eval_summary["beneficial_wait_rate"],
                )
            )
            print(
                "[eval] policy_wait_rate={:.2%} reference_wait_rate={:.2%} cf_wait_rate={:.2%} best_wait_delay_mean={:.2f} best_wait_peak_gain_mean={:.4f}".format(
                    eval_summary["policy_wait_rate"],
                    eval_summary["reference_wait_rate"],
                    eval_summary["cf_wait_rate"],
                    eval_summary["best_wait_delay_mean"],
                    eval_summary["best_wait_peak_gain_mean"],
                )
            )
            if eval_summary["reduction_vs_baseline"] < 0.40:
                print("[eval] below 40% target")

            if (
                eval_summary["completion_ratio"] >= 0.999
                and eval_summary["selection_score"] > best_score
            ):
                best_score = eval_summary["selection_score"]
                best_saved = True
                torch.save(agent.actor.state_dict(), output_dir / "actor_best.pt")
                torch.save(agent.critic.state_dict(), output_dir / "critic_best.pt")
                save_summary(output_dir / "best_summary.json", eval_summary)
                save_peak_curve_artifacts(output_dir, env, agent, eval_summary)

    torch.save(agent.actor.state_dict(), output_dir / "actor_last.pt")
    torch.save(agent.critic.state_dict(), output_dir / "critic_last.pt")
    save_summary(output_dir / "final_summary.json", last_eval)
    if not best_saved:
        print("[eval] no feasible checkpoint improved on baseline; best checkpoint not updated")


if __name__ == "__main__":
    main()
