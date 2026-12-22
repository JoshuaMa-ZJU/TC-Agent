"""Launch CoT-GRPO for detection and localization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from grpo_tc_agent import main
    from rl_rewards import combine_format_task_cot_rewards, cot_judge_reward, detection_reward_components, parse_completion_json, parse_json_loose, valid_agent_format
except ModuleNotFoundError:
    from scripts.grpo_tc_agent import main
    from scripts.rl_rewards import combine_format_task_cot_rewards, cot_judge_reward, detection_reward_components, parse_completion_json, parse_json_loose, valid_agent_format


def detection_grpo_reward(completions: list[Any], *, target_json: list[str] | str, judge_inputs: list[Any] | None = None, **_: Any) -> list[float]:
    """
    Reward for Detection and Center Localization Agent.

    Required model output:
    {
      "reasoning": {
        "input_analysis": "...",
        "candidate_region_analysis": "...",
        "physical_decision": "..."
      },
      "results": {
        "basin": "...",
        "tc_count": int,
        "detections": [
          {"storm_id": "WP-001", "center_lat": float, "center_lon": float, "confidence": float}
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
        if not isinstance(pred, dict) or not isinstance(target, dict) or not valid_agent_format(pred, "detection", target):
            rewards.append(0.0)
            continue
        task_rewards = detection_reward_components(pred, target, count_scale=2.0, distance_scale_km=500.0)
        rewards.append(combine_format_task_cot_rewards(1.0, task_rewards, cot_judge_reward("detection", pred, judge_inputs[index] if judge_inputs else None)))
    return rewards


if __name__ == "__main__":
    main(
        stage="detection",
        default_output_dir=str(Path(__file__).resolve().parents[1] / "outputs" / "grpo" / "detection"),
        reward_func=detection_grpo_reward,
    )
