# TC-Agent

TC-Agent is a multimodal large language model agent for tropical cyclone (TC)
lifecycle analysis. It connects detection and center localization, current and
24-hour intensity prediction, and 24-hour track prediction through a shared
storm state. Each prediction stage produces structured meteorological
reasoning and is followed by an inspectable physical consistency audit.

For data preparation, training and evaluation, see [Reproducing TC-Agent](REPRODUCIBILITY.md).
The repository does not include processed data, checkpoints or predictions.

## Evaluate a sample

Run these commands from the repository root with Python 3.11 or later.
The example uses synthetic coordinates and needs no GPU or model server.
It should give an F1 of 1 and zero localization error.

```bash
python -m pip install -e '.[evaluation]'
echo '{"pred":{"reasoning":{},"results":{"basin":"WP","tc_count":1,"detections":[{"storm_id":"WP-001","center_lat":15,"center_lon":130,"confidence":0.9}]}},"gt":{"basin":"WP","tc_count":1,"detections":[{"storm_id":"WP-001","center_lat":15,"center_lon":130}]}}' > sample.jsonl
python -m scripts.evaluate_results --task detection --input sample.jsonl
```

## System Overview

The online workflow runs in the following order:

```text
Data Agent
  -> Detection and Localization LLM
  -> Detection Physical Audit
  -> Per-Storm Intensity LLM Calls
  -> Merged Intensity Physical Audit
  -> Basin-Level Track LLM
  -> Track Physical Audit
  -> Structured Storm Objects
```

- The Data Agent checks the local catalog first and can retrieve missing
  GridSat and ERA5 fields on demand.
- Detection and track run once per basin; intensity runs once per detected
  storm, and all storm-wise intensity outputs are merged before one audit.
- Downstream LLMs receive compact audited state, reasoning summaries, and
  audit records from upstream stages.
- Absolute time, date-bearing paths, official storm identifiers, and
  ground-truth targets are removed before any task or audit LLM call.

## Repository Layout

```text
tc_agent/
  agents.py            Workflow nodes and shared-state propagation
  data_agent.py        Local lookup, history alignment, rendering, and crops
  graph.py             LangGraph lifecycle orchestration
  prompts.py           Task and physical-audit system prompts
  physical_rules.py    Inspectable rule catalog used by the audit LLM
  physics.py           Deterministic rule checks
  physics_llm.py       Initial audit, evidence request, and re-audit
  supplemental.py      ERA5 diagnostics and rule-guided revisions
  schemas.py           Workflow state schema
scripts/
  generate_reasoning_labels_qwen35.py
  sft_*_unsloth.py
  grpo_*_unsloth.py
  rl_rewards.py
configs/
  data_sources.json
  model_endpoints.json
  reward.json
  training.json
REPRODUCIBILITY.md   Paper-to-code map and reproduction checklist
```

## Environment

The reported training configuration uses Python 3.11, CUDA 12.x, and four
NVIDIA H800 GPUs.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

On Windows PowerShell, activate the environment with
`.\.venv\Scripts\Activate.ps1` instead.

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

## Data Catalog

The catalog is a JSONL file with one basin-time case per row:

```json
{
  "time_key": "YYYYMMDD_HHMM",
  "basin": "WP",
  "image": "/path/to/gridsat_or_processed_satellite",
  "gph": "/path/to/era5_gph_array",
  "sst": "/path/to/era5_sst_array",
  "label": "/path/to/training_target"
}
```

`image`, `gph`, and `sst` are required for prediction. `label` is used only
for teacher-reasoning construction, training, and evaluation. The model-facing
payload is built separately and excludes the catalog time, official storm
identity, paths, and labels. Detected storms receive workflow-local IDs such as
`WP-001`.

The stage-specific visual inputs are:

- Detection: current basin-scale satellite and SST images plus GPH at 1000,
  850, 700, 500, 300, and 200 hPa.
- Intensity: separate 10-degree satellite, SST, and 500 hPa GPH crops for one
  detected storm, plus four preceding 6-hourly local cases.
- Track: basin-scale satellite, SST, and 500 hPa GPH images, plus four
  preceding 6-hourly basin cases.

## Run the Workflow

Start OpenAI-compatible endpoints for Qwen3.5-9B and set the variables shown in
`.env.example`, then run:

```bash
python -m tc_agent.cli \
  --time 2024-08-20T00:00:00 \
  --basin WP \
  --mode openai \
  --pretty \
  --output outputs/example.json
```

If `TC_AGENT_ENABLE_EXTERNAL_DOWNLOAD=1`, missing source fields can be
retrieved through the configured GridSat and ERA5 services. During physical
auditing, an uncertain case may request only the decision-relevant ERA5
diagnostics needed for a second review.

## Physical Consistency Audit

See [audit modes](REPRODUCIBILITY.md#audit-ablations-table-3) and [workflow evaluation](REPRODUCIBILITY.md#common-workflow-subset-table-5) for Tables 3 and 5.

`tc_agent/physical_rules.py` is the single rule catalog used by the audit
workflow. It records the same task-dependent checks, thresholds, and numerical
revision directions applied to:

- TC count and center plausibility;
- intensity range, SST support, temporal change, shear, and circulation;
- track translation, basin/equator validity, motion continuity, and steering.

Each audit receives the same stage-visible images as the corresponding task
LLM, the proposed prediction and reasoning, the audited upstream state, and
the deterministic rule-check record. The Qwen3.5-9B audit backbone uses greedy
decoding and returns schema-conforming JSON. If evidence is insufficient, the
agent can request selected ERA5 diagnostics and perform a second audit.

## Reasoning-Aligned Training

Use the same catalog across stages. SFT and GRPO reserve 10% of training
cases for validation and save the split in each output directory. See
[time boundaries and validation](REPRODUCIBILITY.md#time-boundaries-and-validation)
for the date filters, manifest reuse and pre-split catalogs.

### Teacher reasoning

Qwen3.5-397B-A17B receives the student input and reference task result and
generates only the structured reasoning fields. Generation is greedy, and the
reasoning is filtered to prevent copied targets, dates, and official storm
identifiers.

```bash
python scripts/generate_reasoning_labels_qwen35.py --stage detection --backend vllm
python scripts/generate_reasoning_labels_qwen35.py --stage intensity --backend vllm
python scripts/generate_reasoning_labels_qwen35.py --stage track --backend vllm
```

### CoT-SFT

```bash
python scripts/sft_detection_unsloth.py
python scripts/sft_intensity_unsloth.py
python scripts/sft_track_unsloth.py
```

The defaults use 4-bit QLoRA with rank 16, alpha 16, zero LoRA dropout, all
linear target modules, maximum prompt length 8192, batch size 1, gradient
accumulation 8, one epoch, learning rate `2e-4`, warmup ratio 0.03, and 8-bit
AdamW.

### CoT-GRPO

Serve a separate Qwen3.5-9B reasoning judge, then run:

```bash
python scripts/grpo_detection_unsloth.py
python scripts/grpo_intensity_unsloth.py
python scripts/grpo_track_unsloth.py
```

GRPO starts from the matching CoT-SFT checkpoint and uses 8 candidates,
maximum prompt/completion lengths of 8192/768, temperature 0.8, top-p 0.95,
batch size 1, gradient accumulation 8, one epoch, learning rate `5e-6`, and
8-bit AdamW. The final reward weights for format validity, task accuracy, and
CoT quality are `(1, 2, 1)`. A malformed or schema-invalid output receives
zero total reward.

## Structured Outputs

Each task LLM returns one JSON object with exactly two top-level fields:
`reasoning` and `results`. The final workflow output contains audited storm
objects, stage-specific reasoning traces, and physical-audit records. The
task schemas and physical-rule catalog are implemented in `tc_agent/prompts.py`,
`tc_agent/schemas.py`, and `tc_agent/physical_rules.py`.

## Evaluation

The task metrics reported by the workflow can be recomputed from result JSONL
files with a common evaluation entry point:

```bash
python -m scripts.evaluate_results --task detection --input results/detection.jsonl
python -m scripts.evaluate_results --task intensity --input results/intensity.jsonl
python -m scripts.evaluate_results --task track --input results/track.jsonl
```

Detection evaluation uses Hungarian center matching, a 300 km true-positive
threshold, and haversine localization distances. Intensity and track evaluation
report MAE and RMSE in knots and kilometers, respectively. When audit records
are present, the script also reports pass, improved, harmed, and net-correction
rates.

## Data Availability

See [the data catalog instructions](REPRODUCIBILITY.md#2-data-catalog) for the required inputs.

## License

The code is released under the [MIT License](LICENSE).
