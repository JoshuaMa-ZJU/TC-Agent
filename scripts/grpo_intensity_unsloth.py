"""Launch CoT-GRPO for per-storm intensity prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from grpo_tc_agent import main
    from rl_rewards import combine_format_task_cot_rewards, cot_judge_reward, intensity_reward_components, parse_completion_json, parse_json_loose, valid_agent_format
except ModuleNotFoundError:
    from scripts.grpo_tc_agent import main
    from scripts.rl_rewards import combine_format_task_cot_rewards, cot_judge_reward, intensity_reward_components, parse_completion_json, parse_json_loose, valid_agent_format


def intensity_grpo_reward(completions: list[Any], *, target_json: list[str] | str, judge_inputs: list[Any] | None = None, **_: Any) -> list[float]:
    """
    Reward for Intensity Estimation and 24h Intensity Forecast Agent.

    Required model output:
    {
      "reasoning": {
        "local_multimodal_history_analysis": "...",
        "current_intensity_analysis": "...",
        "forecast_intensity_analysis": "..."
      },
      "results": {
        "basin": "...",
        "storms": [
          {
            "storm_id": "WP-001",
            "center": {"lat": float, "lon": float},
            "current_intensity": {"vmax_kt": float, "confidence": float},
            "forecast_24h_intensity": {"vmax_kt": float, "confidence": float}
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
        if not isinstance(pred, dict) or not isinstance(target, dict) or not valid_agent_format(pred, "intensity", target):
            rewards.append(0.0)
            continue
        task_rewards = intensity_reward_components(pred, target, intensity_scale_kt=30.0)
        rewards.append(combine_format_task_cot_rewards(1.0, task_rewards, cot_judge_reward("intensity", pred, judge_inputs[index] if judge_inputs else None)))
    return rewards


if __name__ == "__main__":
    main(
        stage="intensity",
        default_output_dir=str(Path(__file__).resolve().parents[1] / "outputs" / "grpo" / "intensity"),
        reward_func=intensity_grpo_reward,
    )
