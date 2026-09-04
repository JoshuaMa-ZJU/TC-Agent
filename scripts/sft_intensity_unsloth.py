"""Launch CoT-SFT for the per-storm intensity LLM."""

from __future__ import annotations

from pathlib import Path

from sft_forecast_unsloth import main


if __name__ == "__main__":
    main(
        stage="intensity",
        default_output_dir=str(Path(__file__).resolve().parents[1] / "outputs" / "sft" / "intensity"),
    )
