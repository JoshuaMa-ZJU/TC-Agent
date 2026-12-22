"""Launch CoT-GRPO for basin-level track prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from grpo_tc_agent import main
    from rl_rewards import combine_format_task_cot_rewards, cot_judge_reward, parse_completion_json, parse_json_loose, track_reward_components, valid_agent_format
except ModuleNotFoundError:
    from scripts.grpo_tc_agent import main
    from scripts.rl_rewards import combine_format_task_cot_rewards, cot_judge_reward, parse_completion_json, parse_json_loose, track_reward_components, valid_agent_format


def track_grpo_reward(completions: list[Any], *, target_json: list[str] | str, judge_inputs: list[Any] | None = None, **_: Any) -> list[float]:
    """
    Reward for 24h Track Forecast Agent.

    Required model output:
    {
      "reasoning": {
        "multimodal_history_analysis": "...",
        "motion_tendency_analysis": "...",
        "forecast_track_analysis": "..."
      },
      "results": {
        "basin": "...",
        "storms": [
          {
            "storm_id": "WP-001",
            "current_center": {"lat": float, "lon": float},
            "forecast_24h_center": {"lat": float, "lon": float},
            "motion": {"direction_deg": float, "speed_kt": float},
            "confidence": float
          }
        ]
      }
    }

    Format/schema failure returns 0 immediately.
    Valid outputs receive format reward 1, task-error reward in [0, 1], and Qwen judge CoT reward in [0, 1].
    """
    targets = target_json if isinstance(target_json, list) else [target_json for _ in completions]
    rewards = []
    for index, (completion, target_text) in enumerate(zip(completions, targets, strict=True)):
        pred = parse_completion_json(completion)
        target = parse_json_loose(target_text)
        if not isinstance(pred, dict) or not isinstance(target, dict) or not valid_agent_format(pred, "track", target):
            rewards.append(0.0)
            continue
        task_rewards = track_reward_components(pred, target, track_scale_km=500.0)
        rewards.append(combine_format_task_cot_rewards(1.0, task_rewards, cot_judge_reward("track", pred, judge_inputs[index] if judge_inputs else None)))
    return rewards


if __name__ == "__main__":
    main(
        stage="track",
        default_output_dir=str(Path(__file__).resolve().parents[1] / "outputs" / "grpo" / "track"),
        reward_func=track_grpo_reward,
    )
