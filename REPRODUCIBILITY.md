# Reproducing TC-Agent

To score existing predictions, follow the [CPU example](README.md#evaluate-a-sample)
and skip to section 5. Training requires the processed data, split manifests,
teacher labels and model weights. These artifacts are not bundled with the code.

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

For Bash, copy the example once, edit the paths and endpoints, then export
the settings in each shell that runs the workflow. Keep credentials local.

```bash
cp -n .env.example .env
# Edit .env before continuing.
set -a
source .env
set +a
```

The teacher commands below use vLLM. Install a CUDA-compatible build in
the teacher environment with `python -m pip install -e '.[teacher]'`.
For the Transformers backend, replace `--backend vllm` with `--backend transformers`.

## 2. Data catalog

Prepare one JSON object per line in `data/data_catalog.jsonl`, following the
catalog schema documented in `README.md`. Set `TC_AGENT_CATALOG` to that file
and `TC_AGENT_DATA_ROOT` to the processed-data root. The temporal protocol is
configured in `configs/data_sources.json`; split training and test cases chronologically. Randomly hold out 10% of the training data for validation. Save the selected case IDs and reuse them for reward selection and baseline input comparisons.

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

Each JSONL row contains the model response under `pred` and the reference
task fields directly under `gt`. The evaluator compares `pred.results` with
`gt`. Pair each stage with its labels before scoring. For intensity and track,
use the same anonymous `storm_id` values on both sides.

- Detection requires `tc_count` and `detections` with `center_lat` and `center_lon`.
  For negative cases, set `tc_count` to 0 and `detections` to an empty list.
- Intensity reads `storms` with `current_intensity.vmax_kt` and `forecast_24h_intensity.vmax_kt`.
- Track reads `storms` with `forecast_24h_center.lat` and `forecast_24h_center.lon`.

Detection uses Hungarian matching and a 300 km true-positive threshold.
Intensity and track report MAE and RMSE in knots and kilometers. If physics_audit entries include outcome labels (pass, improved or harmed), the evaluator also reports pass, improved, harmed, and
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
