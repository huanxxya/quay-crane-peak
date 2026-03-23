# SSTN-Aligned RL

This directory contains a separate RL prototype aligned to
[`qc_state_space_time_network.py`](/Users/huanx/Desktop/Codex/peak/qc_state_space_time_network.py).

## Scope

- No `base load`
- Fixed task chains
- Initial phase comes from SSTN runs
- Baseline matches SSTN baseline: immediate `normal` execution in serial order
- Main metric is device-side peak reduction versus the SSTN baseline

## Action Space

- `wait_1`
- `wait_2`
- `wait_4`
- `wait_8`
- `start_slow`
- `start_normal`
- `start_fast`

## Observation Notes

- `global_state` includes a downsampled future total reference load trace
- `local_state` includes a crane-specific future trace of other cranes' total load
- for each `wait_k`, `local_state` now also includes downsampled aligned `other_load` and `joint_load` traces so the policy can see which low-load window its own peak would move into
- `local_state` also includes explicit per-action alignment scores based on joint peak, congestion area, and finish loss; `wait_k` uses the best follow-up mode when scoring the waiting window
- `wait_k` is only marked feasible when its alignment score is positive, so waiting is treated as a selective peak-avoidance action instead of an always-available noop

## Reward

The current `v2` reward has three parts:

```text
r_total = r_power + r_cf + r_align + r_terminal
```

```text
r_power = - power_weight * max(0, P / P_ref - margin)^q
```

```text
r_cf =
  + w_peak   * peak_gain_cf
  + w_area   * area_gain_cf
  - w_finish * finish_loss_cf
```

```text
r_align =
  + w_align * alignment_score(action)
```

```text
r_terminal =
  - w_peak_terminal * peak_gap_vs_baseline
  - w_time_terminal * makespan_gap_vs_baseline
  - w_incomplete    * completion_shortfall
```

The counterfactual term compares the chosen action against `start_normal` on the
same crane's remaining chain while keeping other cranes' already committed
trajectories fixed.

The alignment term uses the explicit future-load matching features. For waiting
actions it evaluates the waiting window with the best follow-up mode before
assigning the shaping score.

## Reference Lines

Every evaluation compares:

- SSTN baseline peak
- RL policy peak
- SSTN optimum peak

The `40%` target means device-side peak reduction versus the SSTN baseline.

## Example

```powershell
python C:\Users\huanx\Desktop\Codex\peak\sstn_aligned_rl\train_sstn_aligned.py `
  --run_dir C:\Users\huanx\Desktop\Codex\peak\qc_sstn_outputs\run_20260319_141506 `
  --output_dir C:\Users\huanx\Desktop\Codex\peak\sstn_aligned_rl\outputs\run_20260319_141506
```
