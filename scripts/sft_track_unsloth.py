"""Launch CoT-SFT for the basin-level track LLM."""

from __future__ import annotations

from pathlib import Path

from sft_forecast_unsloth import main


if __name__ == "__main__":
    main(
        stage="track",
        default_output_dir=str(Path(__file__).resolve().parents[1] / "outputs" / "sft" / "track"),
    )
