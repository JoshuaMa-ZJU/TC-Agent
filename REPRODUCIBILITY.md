# Reproducing TC-Agent

To score existing predictions, follow the [CPU example](README.md#evaluate-a-sample)
and skip to section 5. Training requires the processed data, split manifests,
teacher labels and model weights. These artifacts are not bundled with the code.

## Module overview

| Component | Implementation |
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
configured in `configs/data_sources.json`.

### Time boundaries and validation

Use `--catalog` to pass the same JSONL catalog to the teacher, SFT and GRPO
commands. These entry points restrict initialization times to 2019-01-01
through 2023-06-22 UTC. Forecast labels must also fall within this window.
Detection uses 00 and 12 UTC, including storm-free cases. Intensity and
track use 00, 06, 12 and 18 UTC. Teacher generation, SFT and GRPO filter
initialization times before shuffling or limiting samples. Missing times
are not interpolated. Apply the same schedule when preparing test manifests.

June 23-30 is a buffer. The test period runs from 2023-07-01 through
2026-03-30. If the catalog includes both periods, SFT and GRPO check
`tc_sids` across them and stop on overlap or missing storm IDs. With a
training-only catalog, verify test isolation separately. Use trusted NumPy
labels and keep original storm IDs in the labels for this check.

SFT and GRPO reserve 10% of eligible training basin-time keys using a
separate split seed (default 42). The sorted catalog keys determine membership
before task filters or sample limits. The split is independent of training
order and the training seed. It is not grouped by storm.
The teacher can generate targets for both partitions. Only training rows
enter the optimizer. Holding out rows does not enable periodic evaluation.

```bash
python scripts/sft_detection_unsloth.py --catalog data/data_catalog.jsonl --output-dir outputs/detection --split-seed 42
python scripts/sft_track_unsloth.py --catalog data/data_catalog.jsonl --validation-manifest outputs/detection/split_manifest.json
```

For repeated runs, vary `--seed` (42, 2027 or 3407) and use a separate
output directory per run. Keep `--split-seed 42` fixed. It also controls
catalog shuffling before `--max-samples` truncation. The training seed
sets LoRA initialization and both Trainer seeds (`seed` and `data_seed`).
LoRA dropout defaults to zero. For vLLM rollouts, record the engine seed
and parallel configuration separately from the Trainer seed.

Reuse `split_manifest.json` for the other SFT and GRPO runs, reward selection
and baseline input comparisons. Its `train` and `validation` arrays contain
`BASIN:YYYYMMDD_HHMM` keys. IDs describe the parent partition before task
eligibility filters. The manifest overrides the sampling options. With an
already partitioned training catalog, use `--eval-fraction 0` to avoid a second
holdout and evaluate on the separate validation set. To reproduce a specific split, pass its saved case IDs via `--validation-manifest`.

Inference requires exact catalog timestamps by default. Only explicit
`nearest=True` lookups can substitute an earlier case within six hours.
Check the timestamps inside processed files and regenerate any older caches
created by rounding observation times before evaluating.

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

### Forecast eligibility and teacher supervision

Forecast training requires the same unique SID at initialization and at the
forecast horizon. Cases without all four basin observations at -24, -18,
-12 and -6 hours are excluded. Detection uses the current observation only.
For online use only, `TC_ALLOW_PARTIAL_HISTORY=1` allows missing history
slots without substituting off-grid times. Keep this option disabled during evaluation.
After changing the catalog or eligibility filter, regenerate labels with
`--no-resume` before training. Do not reuse labels from a different split.

Use `--teacher-target-mode guided` (default) or `blind`.
Blind generation omits the task answer from teacher prompts and retries.
The student still receives the task label. Keep model outputs separate.

```bash
python scripts/generate_reasoning_labels_qwen35.py --stage intensity --teacher-target-mode blind --no-resume
python scripts/sft_intensity_unsloth.py --reasoning-labels outputs/teacher_reasoning/blind/intensity.jsonl --output-dir outputs/sft_blind/intensity
```

### Shared-state ablation

Use `TC_SHARED_STATE_MODE=full`, `no_reasoning` or `none`. The second omits
upstream rationales from downstream task prompts. The last retains anonymous
IDs and the same input images, including detection-conditioned crops, while
omitting upstream predictions, explicit crop coordinates and audit records.
Audit settings are independent. Use the same detection outputs and reference
subset for all runs. Changing the flag alone does not freeze model outputs.

GRPO requires a single JSON object with the task schema, valid confidence
scores and unique storm IDs. Downstream IDs must match the input storms.
Invalid completions receive zero reward before the judge is called.

### Audit ablations

Keep the task checkpoints, case list and decoding settings fixed. Select one
`TC_AUDIT_MODE` per run. The output records the selected mode.

| Mode | Audit |
|---|---|
| `none` | Pass through the predictions without review |
| `rules` | Deterministic checks only |
| `llm` | One review without explicit rules or deterministic results |
| `llm_rules` | One review with explicit rules and deterministic results |
| `full` | Rules and review with optional retrieval and a second review |

```bash
for mode in none rules llm llm_rules full; do
  TC_AUDIT_MODE="$mode" python -m tc_agent.cli --time 20240820_0000 --basin WP --output "outputs/$mode.json"
done
```

Use complete local inputs and the same cached evidence or provider settings.
Only full review requests supplemental evidence. Online retrieval requires
`TC_AGENT_ENABLE_EXTERNAL_DOWNLOAD=1` and appropriate provider credentials.
Inspect retrieval failures before interpreting ablations.

#### Track review defaults

ERA5 diagnostics are keyed by storm ID. The default radii are 250 km
for mean 500 hPa steering winds, 500 km for mean 200-850 hPa shear
magnitude, 150 km for maximum absolute 850 hPa vorticity and 250 km for
mean 200 hPa divergence. Only finite observations at the requested pressure
levels are used. Missing fields are omitted.

The track check searches the basin grid from six hours earlier for a
strict 850 hPa height minimum within 450 km of each current center. A single
unshared low with at least 1 km of displacement provides a proxy for recent
motion. This estimate uses the six-layer north-to-south grid and no
best-track labels. The audit record associates each estimate with a storm ID.

The steering proposal uses a 24-hour projection of the local wind. It
triggers when endpoint disagreement exceeds 300 km or the predicted motion
differs by more than 90 degrees from both steering and estimated motion.
The distance test remains available if the motion estimate is missing.

For an endpoint separation of `d` km, the model weight is
`max(0.20, 0.75 * 300 / max(300, d))`. The final reviewer receives the
proposed endpoint alongside the evidence.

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
Intensity and track report MAE and RMSE in knots and kilometers.
The evaluator rejects inconsistent counts and invalid coordinates. Omit
`physics_audit` for unaudited runs. Otherwise provide one outcome per detection
case or one per downstream storm with its `storm_id`. Allowed values are
`pass`, `improved` and `harmed`. Audited files require a unique
`time` and `basin` pair per row. Equivalent timestamps and basin codes that
differ only in case count as duplicates.

For full-test evaluation, add `--reference-manifest test.jsonl`. Prepare this
task-specific file from the eligible test split before running inference.
Include every basin-time, including negative detection cases. Example rows
for detection and downstream tasks, respectively, are

```jsonl
{"time":"20240820_0000","basin":"WP"}
{"time":"20240820_0000","basin":"WP","storm_ids":["WP-001","WP-002"]}
```

Use one format per file. `audit_coverage_file` uses the cases or storms in
the result file. `audit_coverage_test` uses the manifest and is null without
one. Missing cases or storms stop evaluation and report both fractions.
Unexpected cases, unknown storm IDs and duplicate keys also stop evaluation.

Add `--before before.jsonl` to compare pre-audit predictions with the
post-audit file supplied via `--input`. Both files need unique `time` and
`basin` pairs and identical references. The `recomputed` section compares
errors independently for each metric. Detection count error and total misses
plus false alarms use all cases. Localization uses reference centers matched
in both runs. Equal error can include changed predictions.

### Common workflow subset

```bash
python -m scripts.evaluate_results --task workflow --input reference.jsonl --workflows baseline1.jsonl baseline2.jsonl baseline3.jsonl tc_agent.jsonl --common-subset common.json
```

Use one compact CLI output per line in each prediction file. All four files
must cover exactly the same basin-times as the reference, with distinct file
stems. Use empty storm lists for genuine zero detections. A missing case is
an error. For other systems, convert predictions to the same workflow schema.
Reference example with synthetic values:

```json
{"time":"20240820_0000","basins":{"WP":{"storms":[{"storm_id":"ref1","eligible":true,"center":{"lat":15,"lon":130},"intensity":{"vmax_kt":60},"forecast_24h":{"center":{"lat":16,"lon":128},"intensity":{"vmax_kt":65}}}]}}}
```

Supply all reference centers. Mark eligibility from the joint task split
before matching. Match within each basin-time using minimum total haversine
distance, then retain pairs within 300 km. Coverage uses all eligible references.
Intersect matched (time, basin, reference ID) keys across the four systems
before computing MAEs. Missing forecasts on the intersection are errors.
Expected test counts are 2,113 basin-times, 2,855 eligible instances and
2,456 shared matches. The evaluator computes these counts from the supplied files.
The oracle experiment needs separate predictions with reference upstream inputs.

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
are exposed in the configuration files and command-line interfaces.
