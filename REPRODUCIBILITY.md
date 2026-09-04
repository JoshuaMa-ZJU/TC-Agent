# Reproducing TC-Agent

This document maps the main reproducibility claims in the paper to the source
files in this repository. The released repository contains implementation and
configuration files only; datasets, trained checkpoints, generated reasoning
labels, and experimental outputs are not included because of their size.

## Paper-to-code map

| Paper component | Implementation |
| --- | --- |
| Lifecycle orchestration and shared storm state | `tc_agent/graph.py`, `tc_agent/agents.py`, `tc_agent/schemas.py` |
| Data lookup, temporal alignment, basin fields, and storm crops | `tc_agent/data_agent.py`, `tc_agent/basin_processor.py`, `configs/data_sources.json` |
| Task prompts and structured outputs | `tc_agent/prompts.py`, `tc_agent/schemas.py` |
| Deterministic physical checks | `tc_agent/physical_rules.py`, `tc_agent/physics.py` |
| LLM physical review and targeted ERA5 evidence | `tc_agent/physics_llm.py`, `tc_agent/supplemental.py`, `tc_agent/api_downloader.py` |
| Teacher reasoning generation | `scripts/generate_reasoning_labels_qwen35.py` |
| CoT-SFT | `scripts/sft_detection_unsloth.py`, `scripts/sft_intensity_unsloth.py`, `scripts/sft_track_unsloth.py` |
| CoT-GRPO and reward functions | `scripts/grpo_*_unsloth.py`, `scripts/grpo_tc_agent.py`, `scripts/rl_rewards.py`, `configs/reward.json` |
| Metrics and physical-audit outcomes | `scripts/evaluate_results.py` |
| Model endpoints and training hyperparameters | `configs/model_endpoints.json`, `configs/training.json` |

## 1. Environment

The reported experiments use Python 3.11, CUDA 12.x, and four NVIDIA H800
GPUs. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Copy `.env.example` to `.env` and replace only the local paths, endpoint URLs,
and credentials required by your environment. Do not commit `.env` or
`.cdsapirc`; both are ignored by Git.

## 2. Data catalog

Prepare one JSON object per line in `data/data_catalog.jsonl`, following the
catalog schema documented in `README.md`. Set `TC_AGENT_CATALOG` to that file
and `TC_AGENT_DATA_ROOT` to the processed-data root. The temporal protocol is
configured in `configs/data_sources.json`; the paper gives the chronological
train/validation/test split and data-source details.

The public data inputs are GridSat-B1, ERA5, and IBTrACS. External retrieval is
disabled by default. To allow missing GridSat or ERA5 fields to be fetched,
configure the relevant provider credentials and set
`TC_AGENT_ENABLE_EXTERNAL_DOWNLOAD=1`.

## 3. Teacher reasoning and training

Generate structured teacher reasoning separately for each task:

```bash
python scripts/generate_reasoning_labels_qwen35.py --stage detection --backend vllm
python scripts/generate_reasoning_labels_qwen35.py --stage intensity --backend vllm
python scripts/generate_reasoning_labels_qwen35.py --stage track --backend vllm
```

Run CoT-SFT, then initialize CoT-GRPO from the matching SFT checkpoint:

```bash
python scripts/sft_detection_unsloth.py
python scripts/sft_intensity_unsloth.py
python scripts/sft_track_unsloth.py

python scripts/grpo_detection_unsloth.py
python scripts/grpo_intensity_unsloth.py
python scripts/grpo_track_unsloth.py
```

The command-line defaults reproduce the hyperparameters in
`configs/training.json` and `configs/reward.json`. Use `--help` on the full SFT
and GRPO entry points to override paths or resources without editing source.

## 4. End-to-end inference

Serve OpenAI-compatible endpoints for the three task models and the physical
review model, update `.env`, and run:

```bash
python -m tc_agent.cli \
  --time 2024-08-20T00:00:00 \
  --basin WP \
  --mode openai \
  --pretty \
  --output outputs/example.json
```

The final JSON contains audited storm objects, task reasoning, audit records,
and provenance. The model-facing payload is separated from labels and removes
absolute times, date-bearing paths, and official storm identifiers.

## 5. Evaluation

Recompute task metrics from result JSONL files with:

```bash
python -m scripts.evaluate_results --task detection --input results/detection.jsonl
python -m scripts.evaluate_results --task intensity --input results/intensity.jsonl
python -m scripts.evaluate_results --task track --input results/track.jsonl
```

Detection uses Hungarian matching and a 300 km true-positive threshold.
Intensity and track report MAE and RMSE in knots and kilometers. If audit
records are present, the evaluator also reports pass, improved, harmed, and
net-correction rates.

## 6. Expected artifacts

For a complete numerical reproduction, place the following external artifacts
under the ignored local directories or pass explicit paths on the command
line:

- processed GridSat-B1, ERA5, and IBTrACS cases plus split manifests;
- Qwen3.5-9B and Qwen3.5-397B-A17B model weights or compatible endpoints;
- generated teacher-reasoning JSONL files;
- task-specific SFT and GRPO checkpoints; and
- prediction JSONL files used by the evaluation entry point.

Random seeds, decoding settings, reward weights, and training hyperparameters
are exposed in the configuration files and command-line interfaces. The paper
appendix reports the multi-seed protocol, significance tests, reward
sensitivity, and physical-audit analyses.
