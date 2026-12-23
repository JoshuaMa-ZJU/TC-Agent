"""Generate schema-conforming teacher reasoning for CoT-SFT."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.sft_detection_unsloth import label_to_detection_target, load_rows as load_detection_rows
from scripts.sft_forecast_unsloth import build_target_bundle, filter_rows_with_targets, load_case_with_history, load_light_case
from scripts.sft_forecast_unsloth import load_rows as load_forecast_rows
from scripts.reasoning_polish_utils import polish_reasoning
from tc_agent.data_agent import CatalogRow, DataAgent, build_intensity_case_package, build_llm_case_package
from tc_agent.llm_client import sanitize_model_payload
from tc_agent.prompts import DETECTION_PROMPT, INTENSITY_PROMPT, TRACK_PROMPT
from tc_agent.time_utils import parse_time


DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "models" / "Qwen3.5-397B-A17B")
DEFAULT_CATALOG = str(PROJECT_ROOT / "data" / "data_catalog.jsonl")
DEFAULT_OUTPUT_DIR = str(PROJECT_ROOT / "outputs" / "teacher_reasoning")


@dataclass(frozen=True)
class ReasoningRow:
    time_key: str
    basin: str
    paths: dict[str, str]
    storm_index: int | None = None

    @property
    def dt(self):
        return parse_time(self.time_key)


def main() -> None:
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path = Path(args.failures_output) if args.failures_output else out_path.with_suffix(out_path.suffix + ".failed")
    if args.resume and out_path.exists():
        with out_path.open(encoding="utf-8") as records:
            for line in records:
                if line.strip() and json.loads(line).get("teacher_target_mode", "guided") != args.teacher_target_mode:
                    raise ValueError("Cannot resume teacher labels from another target mode")
    done = load_done(out_path) if args.resume else set()
    failed_done = load_done(failures_path) if args.resume and args.skip_existing_failures else set()

    processor, model = load_model(args)
    agent = DataAgent(catalog_path=args.catalog, history_hours=args.history_hours, training=True)
    rows = load_rows(args)

    written = 0
    with out_path.open("a" if args.resume else "w", encoding="utf-8") as f, failures_path.open("a", encoding="utf-8") as failure_f:
        if args.batch_size <= 1:
            for row in rows:
                row_key = teacher_row_key(args.stage, row)
                if row_key in done or row_key in failed_done:
                    continue
                record = safe_build_record(args, agent, row, processor, model)
                written += write_record(record, row_key, f, failure_f, args, written)
        else:
            batch: list[ReasoningRow | CatalogRow] = []
            for row in rows:
                row_key = teacher_row_key(args.stage, row)
                if row_key in done or row_key in failed_done:
                    continue
                batch.append(row)
                if len(batch) >= args.batch_size:
                    written += process_and_write_batch(args, agent, batch, processor, model, f, failure_f, written)
                    batch = []
            if batch:
                written += process_and_write_batch(args, agent, batch, processor, model, f, failure_f, written)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate structured reasoning labels with Qwen3.5-397B-A17B.")
    parser.add_argument("--stage", choices=["detection", "intensity", "track"], required=True)
    parser.add_argument("--model-path", default=os.getenv("TC_REASONING_MODEL_PATH", DEFAULT_MODEL_PATH))
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--output", default=None)
    parser.add_argument("--teacher-target-mode", choices=("guided", "blind"), default="guided")
    parser.add_argument("--failures-output", default=None, help="JSONL path for generations that fail quality checks.")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--split-mode", choices=["sequential", "shuffle"], default="sequential")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history-hours", type=int, choices=(24,), default=24)
    parser.add_argument("--forecast-hours", type=int, default=24)
    parser.add_argument("--max-images", type=int, default=15)
    parser.add_argument("--gph-level-hpa", type=int, default=500)
    parser.add_argument("--max-new-tokens", type=int, default=1200)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--load-in-8bit", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--gpu-memory", default="76GiB", help="Per-GPU max memory passed to Transformers when device_map=auto.")
    parser.add_argument("--cpu-memory", default="120GiB", help="CPU max memory passed to Transformers when device_map=auto.")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1, help="Number of samples to decode together. Use 1 for the original serial path.")
    parser.add_argument("--backend", choices=["transformers", "vllm"], default=os.getenv("TC_REASONING_BACKEND", "transformers"))
    parser.add_argument("--vllm-tensor-parallel-size", type=int, default=int(os.getenv("TC_REASONING_VLLM_TP", "4")))
    parser.add_argument("--vllm-max-model-len", type=int, default=int(os.getenv("TC_REASONING_VLLM_MAX_MODEL_LEN", "16384")))
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=float(os.getenv("TC_REASONING_VLLM_GPU_MEMORY_UTILIZATION", "0.88")))
    parser.add_argument("--vllm-mm-processor-cache-gb", type=float, default=float(os.getenv("TC_REASONING_VLLM_MM_PROCESSOR_CACHE_GB", "4")))
    parser.add_argument("--vllm-enforce-eager", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--skip-existing-failures",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="When resuming, skip keys already present in the failures file so old rejects are repaired in a separate pass.",
    )
    args = parser.parse_args()
    if args.output is None:
        folder = Path(DEFAULT_OUTPUT_DIR)
        if args.teacher_target_mode == "blind":
            folder = folder / "blind"
        args.output = str(folder / f"{args.stage}.jsonl")
    return args


def load_model(args: argparse.Namespace):
    if args.backend == "vllm":
        return load_vllm_model(args)

    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    patch_bitsandbytes_params4bit()
    quantization_config = None
    if args.load_in_8bit:
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=args.device_map == "auto",
        )
    elif args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer is not None:
        tokenizer.padding_side = "left"
    max_memory = None
    if args.device_map == "auto":
        gpu_count = torch.cuda.device_count()
        max_memory = {idx: args.gpu_memory for idx in range(gpu_count)}
        max_memory["cpu"] = args.cpu_memory
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map=args.device_map,
        max_memory=max_memory,
        quantization_config=quantization_config,
        trust_remote_code=True,
    )
    model.eval()
    return processor, model


class VLLMReasoningModel:
    def __init__(self, args: argparse.Namespace):
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        self.processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token = tokenizer.eos_token
        if tokenizer is not None:
            tokenizer.padding_side = "left"
        self.llm = LLM(
            model=args.model_path,
            trust_remote_code=True,
            tensor_parallel_size=args.vllm_tensor_parallel_size,
            dtype="bfloat16",
            max_model_len=args.vllm_max_model_len,
            gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            enforce_eager=args.vllm_enforce_eager,
            limit_mm_per_prompt={"image": args.max_images},
            mm_processor_cache_gb=args.vllm_mm_processor_cache_gb,
        )
        self.SamplingParams = SamplingParams
        self.StructuredOutputsParams = StructuredOutputsParams

    def render_prompt(self, prompt: str, images: list[Image.Image]) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        content.extend({"type": "image", "image": image} for image in images)
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return {"prompt": text, "multi_modal_data": {"image": images}}

    def generate_batch(self, prompts: list[str], images_per_prompt: list[list[Image.Image]], args: argparse.Namespace) -> list[str]:
        rendered = [self.render_prompt(prompt, images) for prompt, images in zip(prompts, images_per_prompt)]
        sampling_params = self.SamplingParams(
            max_tokens=args.max_new_tokens,
            temperature=args.temperature,
            structured_outputs=self.StructuredOutputsParams(
                json=reasoning_output_json_schema(args.stage),
                disable_additional_properties=True,
            ),
        )
        outputs = self.llm.generate(rendered, sampling_params)
        return [output.outputs[0].text.strip() for output in outputs]


def load_vllm_model(args: argparse.Namespace):
    model = VLLMReasoningModel(args)
    return model.processor, model


def patch_bitsandbytes_params4bit() -> None:
    try:
        from bitsandbytes.nn import Int8Params, Params4bit
    except Exception:
        return
    if getattr(Params4bit, "_tc_agent_new_patched", False):
        return
    original_new = Params4bit.__new__

    def patched_new(cls, data=None, requires_grad=False, **kwargs):
        allowed = {
            "quant_state",
            "blocksize",
            "compress_statistics",
            "quant_type",
            "quant_storage",
            "module",
            "bnb_quantized",
        }
        filtered = {key: value for key, value in kwargs.items() if key in allowed}
        return original_new(cls, data=data, requires_grad=requires_grad, **filtered)

    Params4bit.__new__ = staticmethod(patched_new)
    Params4bit._tc_agent_new_patched = True

    if not getattr(Int8Params, "_tc_agent_new_patched", False):
        original_int8_new = Int8Params.__new__

        def patched_int8_new(cls, data=None, requires_grad=True, **kwargs):
            allowed = {"has_fp16_weights", "CB", "SCB"}
            filtered = {key: value for key, value in kwargs.items() if key in allowed}
            return original_int8_new(cls, data=data, requires_grad=requires_grad, **filtered)

        Int8Params.__new__ = staticmethod(patched_int8_new)
        Int8Params._tc_agent_new_patched = True


def load_rows(args: argparse.Namespace) -> list[ReasoningRow | CatalogRow]:
    if args.stage == "detection":
        return load_detection_rows(
            args.catalog, positive_only=False, max_samples=args.max_samples,
            seed=args.seed, split_mode=args.split_mode,
        )

    rows = load_forecast_rows(args.catalog, max_samples=0, seed=args.seed, split_mode=args.split_mode)
    class ForecastArgs:
        stage = args.stage
        forecast_hours = args.forecast_hours
    agent = DataAgent(catalog_path=args.catalog, history_hours=args.history_hours, training=True)
    rows = filter_rows_with_targets(agent, rows, ForecastArgs)
    if args.stage == "intensity":
        expanded = []
        for row in rows:
            case = load_case_with_history(agent, row)
            bundle = build_target_bundle(agent, row, case, ForecastArgs)
            for storm_index in range(len(bundle["target"].get("storms", []))):
                expanded.append(
                    ReasoningRow(
                        time_key=row.time_key,
                        basin=row.basin,
                        paths=row.paths,
                        storm_index=storm_index,
                    )
                )
        rows = expanded
    if args.split_mode == "shuffle":
        rng = random.Random(args.seed)
        rng.shuffle(rows)
    return rows[: args.max_samples] if args.max_samples > 0 else rows


def safe_build_record(args: argparse.Namespace, agent: DataAgent, row: CatalogRow, processor: Any, model: Any) -> dict[str, Any]:
    try:
        return build_record(args, agent, row, processor, model)
    except Exception as exc:
        return {
            "stage": args.stage,
            "time_key": row.time_key,
            "basin": row.basin,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def write_record(
    record: dict[str, Any],
    row_key: str,
    f: Any,
    failure_f: Any,
    args: argparse.Namespace,
    previous_written: int,
) -> int:
    if record.get("ok") and not record.get("quality_warnings"):
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        current_written = previous_written + 1
        if current_written % args.log_every == 0:
            print(f"wrote={current_written} last={row_key}", flush=True)
        return 1
    failure_f.write(json.dumps(record, ensure_ascii=False) + "\n")
    failure_f.flush()
    print(f"rejected={row_key} warnings={record.get('quality_warnings') or record.get('error')}", flush=True)
    return 0


def process_and_write_batch(
    args: argparse.Namespace,
    agent: DataAgent,
    rows: list[CatalogRow],
    processor: Any,
    model: Any,
    f: Any,
    failure_f: Any,
    previous_written: int,
) -> int:
    try:
        records = build_records_batch(args, agent, rows, processor, model)
    except Exception as exc:
        records = [
            {
                "stage": args.stage,
                "time_key": row.time_key,
                "basin": row.basin,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            for row in rows
        ]
    written = 0
    for row, record in zip(rows, records):
        row_key = teacher_row_key(args.stage, row)
        written += write_record(record, row_key, f, failure_f, args, previous_written + written)
    return written


def build_record(args: argparse.Namespace, agent: DataAgent, row: CatalogRow, processor: Any, model: Any) -> dict[str, Any]:
    request = prepare_record_request(args, agent, row)
    if "record" in request:
        return request["record"]
    raw, reasoning, quality_warnings = run_generation_with_retries(processor, model, request, args)
    return generation_record(args, row, request["target"], raw, reasoning, quality_warnings)


def build_records_batch(
    args: argparse.Namespace,
    agent: DataAgent,
    rows: list[CatalogRow],
    processor: Any,
    model: Any,
) -> list[dict[str, Any]]:
    requests: list[dict[str, Any] | None] = []
    records: list[dict[str, Any] | None] = []
    for row in rows:
        try:
            request = prepare_record_request(args, agent, row)
        except Exception as exc:
            request = None
            records.append(
                {
                    "stage": args.stage,
                    "time_key": row.time_key,
                    "basin": row.basin,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        else:
            if "record" in request:
                record = request["record"]
                request = None
                records.append(record)
            else:
                records.append(None)
        requests.append(request)

    active = [(idx, request) for idx, request in enumerate(requests) if request is not None]
    if active:
        batch_outputs = run_generation_batch_with_retries(processor, model, [request for _, request in active], args)
        for (idx, request), (raw, reasoning, quality_warnings) in zip(active, batch_outputs):
            records[idx] = generation_record(args, rows[idx], request["target"], raw, reasoning, quality_warnings)

    return [record for record in records if record is not None]


def prepare_record_request(args: argparse.Namespace, agent: DataAgent, row: CatalogRow) -> dict[str, Any]:
    if args.stage == "detection":
        case = load_light_case(row)
        case["history"] = []
        gph_levels_hpa = [500] if args.stage in {"intensity", "track"} else None
        payload = build_llm_case_package(case, include_label=False, include_features=False, include_docs=False, gph_levels_hpa=gph_levels_hpa)
        image_inputs = payload.pop("_image_inputs", [])[: args.max_images]
        target = label_to_detection_target(case)
    else:
        class Args:
            stage = args.stage
            forecast_hours = args.forecast_hours

        case = load_case_with_history(agent, row)
        bundle = build_target_bundle(agent, row, case, Args)
        target = bundle["target"]
        if not target.get("storms"):
            return {"record": empty_record(args, row, wrap_target(default_reasoning(args.stage), target))}
        if args.stage == "intensity":
            storm_index = int(getattr(row, "storm_index", 0))
            detection_item = bundle["detections"]["detections"][storm_index]
            detection = {"basin": row.basin, "tc_count": 1, "detections": [detection_item]}
            payload = build_intensity_case_package(
                case,
                detection,
                include_label=False,
                crop_radius_deg=10.0,
                gph_levels_hpa=[500],
            )
            image_inputs = payload.pop("_image_inputs", [])[: args.max_images]
            target = {"basin": row.basin, "storms": [bundle["target"]["storms"][storm_index]]}
            payload["detections"] = detection
        else:
            payload = build_llm_case_package(case, include_label=False, include_features=False, include_docs=False)
            image_inputs = select_image_inputs(payload.pop("_image_inputs", []), args)
            payload["intensity"] = bundle["track_input_intensity"]

    guidance = target if args.teacher_target_mode == "guided" else None
    prompt = build_prompt(args.stage, payload, guidance)
    images = [item["_pil_image"] for item in image_inputs if isinstance(item.get("_pil_image"), Image.Image)]
    return {"prompt": prompt, "images": images, "guidance": guidance, "target": target, "payload": payload}


def run_generation_with_retries(
    processor: Any,
    model: Any,
    request: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[str, Any, list[str]]:
    raw = ""
    reasoning: Any = default_reasoning(args.stage)
    quality_warnings: list[str] = []
    prompt = request["prompt"]
    for attempt in range(args.max_retries + 1):
        raw = generate_json(processor, model, prompt, request["images"], args)
        reasoning = sanitize_reasoning(parse_reasoning_response(raw) or default_reasoning(args.stage), request["guidance"] or {}, args.stage)
        if isinstance(reasoning, str):
            reasoning = polish_reasoning(reasoning, request["guidance"] or {}, args.stage)
        quality_warnings = reasoning_quality_warnings(reasoning_text(reasoning), request["guidance"] or {}, args.stage, request["payload"])
        if not quality_warnings:
            break
        prompt = build_retry_prompt(prompt, quality_warnings)
    return raw, reasoning, quality_warnings


def run_generation_batch_with_retries(
    processor: Any,
    model: Any,
    requests: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[tuple[str, Any, list[str]]]:
    prompts = [request["prompt"] for request in requests]
    outputs: list[tuple[str, Any, list[str]] | None] = [None] * len(requests)
    active = list(range(len(requests)))
    for attempt in range(args.max_retries + 1):
        if not active:
            break
        raw_texts = generate_json_batch(
            processor,
            model,
            [prompts[idx] for idx in active],
            [requests[idx]["images"] for idx in active],
            args,
        )
        retry_indices: list[int] = []
        for idx, raw in zip(active, raw_texts):
            request = requests[idx]
            reasoning = sanitize_reasoning(parse_reasoning_response(raw) or default_reasoning(args.stage), request["guidance"] or {}, args.stage)
            if isinstance(reasoning, str):
                reasoning = polish_reasoning(reasoning, request["guidance"] or {}, args.stage)
            quality_warnings = reasoning_quality_warnings(reasoning_text(reasoning), request["guidance"] or {}, args.stage, request["payload"])
            outputs[idx] = (raw, reasoning, quality_warnings)
            if quality_warnings and attempt < args.max_retries:
                prompts[idx] = build_retry_prompt(prompts[idx], quality_warnings)
                retry_indices.append(idx)
        active = retry_indices
    return [output if output is not None else ("", default_reasoning(args.stage), ["generation_missing"]) for output in outputs]


def generation_record(
    args: argparse.Namespace,
    row: CatalogRow,
    target: dict[str, Any],
    raw: str,
    reasoning: Any,
    quality_warnings: list[str],
) -> dict[str, Any]:
    return {
        "stage": args.stage,
        "time_key": row.time_key,
        "basin": row.basin,
        "storm_index": getattr(row, "storm_index", None),
        "ok": True,
        "model_path": args.model_path,
        "teacher_target_mode": args.teacher_target_mode,
        "target": wrap_target(reasoning, target),
        "quality_warnings": quality_warnings,
    }


def build_prompt(stage: str, payload: dict[str, Any], target: dict[str, Any] | None) -> str:
    reasoning_schema = reasoning_schema_for_stage(stage)
    guidance = ""
    if target is not None:
        guidance = (
            "Use the fixed alignment data to support the correct result. "
            "Never mention or copy its exact values.\n"
            + json.dumps(sanitize_model_payload(target), ensure_ascii=False)
        )
    return (
        "You generate final teacher-label reasoning for a tropical cyclone multimodal LLM agent.\n\n"
        "STRICT OUTPUT FORMAT:\n"
        "1. The first character of the response must be { and the last character must be }.\n"
        "2. Return exactly one valid JSON object with exactly one key: \"reasoning\".\n"
        "3. The value of \"reasoning\" must be a JSON object with exactly the stage-specific keys shown below.\n"
        "4. Do not return Markdown, bullets, numbered lists, headings, code fences, comments, or any extra keys.\n"
        "5. Do not put numeric task results in the JSON. This step generates reasoning only.\n\n"
        "REQUIRED JSON SHAPE:\n"
        f"{json.dumps({'reasoning': reasoning_schema}, ensure_ascii=False, indent=2)}\n\n"
        "REASONING REQUIREMENTS:\n"
        "Each reasoning field must be final narrative prose, not a plan, rubric, checklist, self-review, or draft. "
        "Each field must begin directly with meteorological analysis of the case and every sentence must be complete, grammatical, and self-contained. "
        "Keep each reasoning field concise: write 2 to 4 complete sentences per field, normally 45 to 110 words. "
        "For multi-storm cases, cover all listed storms by grouping similar systems when needed instead of writing long storm-by-storm mini-essays. "
        "Every field must end with a complete sentence and final punctuation. "
        "Write like finished scientific case-note sections, not like image inspection notes or a working draft. "
        "Use the attached satellite, SST, and GPH images together with the case metadata below. "
        f"{gph_stage_guidance(stage)} "
        "Physical threshold values used as general meteorological knowledge, such as warm SST support for tropical cyclones, are allowed.\n"
        f"{structured_stage_guidance(stage)}\n"
        "For multi-storm cases, describe each listed storm separately using qualitative location or structural descriptions, not storm_id strings. "
        "The fields must include both supporting and contradictory signals when present, and must be specific to this case rather than generic.\n\n"
        "FORBIDDEN IN THE REASONING STRING:\n"
        "Do not include exact latitude, longitude, storm count, wind, motion, confidence, storm_id, or sid_hint values. "
        "Do not include the words or phrases prompt, schema, JSON, target, reference, ground truth, label, alignment data, private object, quality check, validator, draft, checklist, payload, image_assets, image number, low resolution, user, provided answer, or fixed result. "
        "Do not write self-talk, visual-debug notes, or command-style wording such as I should, I need to, I have to, let's, assume, identify, discuss, note, confirm, explain why, justify, ensure, draft, apply, check, conclude with, look at, looking at, image 1, image 2, GPH images, thumbnail, blurry, maybe, step, reasoning, conclusion, candidate:, satellite:, SST:, or GPH:. "
        "Do not enumerate evidence as numbered items or pressure-level checklists; synthesize the satellite, SST, and GPH evidence into natural scientific prose. "
        "Use qualitative phrases such as western basin, near the coast, southern sector, poleward side, compact convection, broad trough, warm ocean support, weak steering, or vertically aligned low instead of copied exact values.\n\n"
        "Return exactly the required JSON shape and nothing else.\n\n"
        f"Task stage: {stage}\n"
        f"Case payload:\n{json.dumps(sanitize_model_payload(payload), ensure_ascii=False)}\n\n"
        f"{guidance}"
    )


def reasoning_schema_for_stage(stage: str) -> dict[str, str]:
    schemas = {
        "detection": {
            "input_analysis": "<satellite/SST/GPH basin-wide analysis>",
            "candidate_region_analysis": "<candidate or false-alarm region analysis>",
            "physical_decision": "<TC physics decision supporting the final detection result>",
        },
        "intensity": {
            "local_multimodal_history_analysis": "<storm-local satellite/SST/GPH and historical intensity analysis>",
            "current_intensity_analysis": "<current intensity physical interpretation>",
            "forecast_intensity_analysis": "<24h intensity trend and forecast interpretation>",
        },
        "track": {
            "multimodal_history_analysis": "<basin-scale satellite/SST/GPH and historical track analysis>",
            "motion_tendency_analysis": "<24h motion tendency from history and steering context>",
            "forecast_track_analysis": "<24h forecast center physical interpretation>",
        },
    }
    return schemas[stage]


def reasoning_output_json_schema(stage: str) -> dict[str, Any]:
    properties = {
        key: {"type": "string", "minLength": 1}
        for key in reasoning_schema_for_stage(stage)
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["reasoning"],
        "properties": {
            "reasoning": {
                "type": "object",
                "additionalProperties": False,
                "required": list(properties),
                "properties": properties,
            }
        },
    }


def structured_stage_guidance(stage: str) -> str:
    guidance = {
        "detection": (
            "For detection, fill input_analysis with the satellite, SST, and GPH evidence; "
            "candidate_region_analysis with the main candidate or false-alarm regions; "
            "and physical_decision with the tropical-cyclone physical interpretation. "
            "For no-storm cases, describe how the strongest false-alarm-looking regions fail to jointly satisfy organized convection, warm-ocean support, and coherent low-level circulation. "
            "For storm cases, describe why the listed outcome and reported center regions are physically plausible without stating exact counts or coordinates."
        ),
        "intensity": (
            "For intensity, fill local_multimodal_history_analysis with satellite, SST, GPH, and history near each listed storm; "
            "current_intensity_analysis with structure and environmental physics supporting the current intensity category; "
            "and forecast_intensity_analysis with historical tendency and environmental support for the future intensity category. "
            "Use qualitative intensity language rather than exact wind values."
        ),
        "track": (
            "For track, fill multimodal_history_analysis with basin-scale satellite, SST, GPH, and historical track observations for each listed storm; "
            "motion_tendency_analysis with persistence and broad steering/GPH interpretation; "
            "and forecast_track_analysis with the physically plausible future region. "
            "Use qualitative motion and region language rather than exact coordinates, speeds, or directions."
        ),
    }
    return guidance[stage]


def gph_stage_guidance(stage: str) -> str:
    if stage == "detection":
        return "Detection may use the attached multi-level GPH context when it is present."
    return (
        "For this stage, the attached GPH evidence is restricted to 500 hPa; describe it as mid-level/environmental context only, "
        "and do not mention 1000, 850, 700, 300, 200 hPa, multi-level GPH, vertical wind shear, or upper-level divergence unless such supplemental fields are explicitly present in the payload."
    )


def generate_json(processor: Any, model: Any, prompt: str, images: list[Image.Image], args: argparse.Namespace) -> str:
    return generate_json_batch(processor, model, [prompt], [images], args)[0]


def generate_json_batch(
    processor: Any,
    model: Any,
    prompts: list[str],
    images_per_prompt: list[list[Image.Image]],
    args: argparse.Namespace,
) -> list[str]:
    if hasattr(model, "generate_batch"):
        return model.generate_batch(prompts, images_per_prompt, args)

    texts = []
    all_images: list[Image.Image] = []
    for prompt, images in zip(prompts, images_per_prompt):
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        content.extend({"type": "image", "image": image} for image in images)
        texts.append(processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
        all_images.extend(images)
    proc_kwargs = {"text": texts, "return_tensors": "pt", "padding": True}
    if all_images:
        proc_kwargs["images"] = all_images
    inputs = processor(**proc_kwargs)
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature if args.temperature > 0 else None,
            pad_token_id=getattr(getattr(processor, "tokenizer", None), "pad_token_id", None),
        )
    new_tokens = generated[:, inputs["input_ids"].shape[-1] :]
    return [text.strip() for text in processor.batch_decode(new_tokens, skip_special_tokens=True)]


def parse_reasoning_response(text: str) -> Any:
    try:
        data = json.loads(text)
        reasoning = data.get("reasoning") if isinstance(data, dict) else None
        if usable_reasoning(reasoning):
            return clean_reasoning_value(reasoning)
    except Exception:
        pass
    for match in re.finditer(r"\{.*?\}", text, re.S):
        try:
            data = json.loads(match.group(0))
        except Exception:
            continue
        reasoning = data.get("reasoning") if isinstance(data, dict) else None
        if usable_reasoning(reasoning):
            return clean_reasoning_value(reasoning)
    return clean_freeform_reasoning(text)


def usable_reasoning(reasoning: Any) -> bool:
    if isinstance(reasoning, str):
        stripped = reasoning.strip()
        return bool(stripped) and stripped not in {"...", "<...>"}
    if isinstance(reasoning, dict):
        return any(isinstance(value, str) and value.strip() for value in reasoning.values())
    return False


def clean_reasoning_value(reasoning: Any) -> Any:
    if isinstance(reasoning, dict):
        return {str(key): clean_freeform_reasoning(value) for key, value in reasoning.items() if isinstance(value, str)}
    return clean_freeform_reasoning(str(reasoning))


def reasoning_text(reasoning: Any) -> str:
    if isinstance(reasoning, dict):
        return " ".join(str(value) for value in reasoning.values() if value)
    if isinstance(reasoning, list):
        return " ".join(str(value) for value in reasoning if value)
    return str(reasoning or "")


def clean_freeform_reasoning(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    bad_prefix_tokens = (
        "user wants",
        "fixed numeric",
        "target current",
        "target forecast",
        "reasoning strategy",
        "constraint",
        "constraints",
        "current center",
        "json object",
        "schema",
        "prompt",
        "payload",
        "image_assets",
        "previous draft",
        "plan:",
        "forbidden list",
        "time:",
        "basin:",
        "grid:",
        "images:",
        "lat [",
        "lon [",
        "i need to",
        "wait,",
        "goal:",
        "structure:",
        "drafting the content",
        "drafting content",
        "revised draft",
        "refining the text",
        "mention ",
        "avoid specific",
    )
    physical_anchor = re.search(
        r"(?i)(?:^|\n|\s)(?:\d+\.\s*)?(?:[-*]\s*)?(?:\*\*)?(satellite image|satellite imagery|the satellite imagery|the satellite image|analysis of the satellite imagery|visual analysis|image analysis|input data analysis|reasoning construction|drafting the text|drafting the content|drafting content|revised draft|refining the text)\b",
        cleaned,
    )
    if physical_anchor and any(token in cleaned[: physical_anchor.start()].lower() for token in bad_prefix_tokens):
        cleaned = cleaned[physical_anchor.start() :].strip()

    explicit_analysis = re.search(r"(?i)(?:\*\*)?input(?: data)? analysis:?(?:\*\*)?", cleaned)
    if explicit_analysis:
        cleaned = cleaned[explicit_analysis.end() :].strip()
        cleaned = re.sub(r"(?i)^input(?: data)? analysis:\s*", "", cleaned).strip()
        return cleaned.lstrip("* \n\t").rstrip("* \n\t")

    visual_analysis = re.search(r"(?i)(?:\*\*)?visual analysis(?:\s*\([^)]*\))?:?(?:\*\*)?", cleaned)
    if visual_analysis:
        cleaned = cleaned[visual_analysis.end() :].strip()
        cleaned = re.sub(r"(?i)^visual analysis(?:\s*\([^)]*\))?:\s*", "", cleaned).strip()
        cleaned = re.sub(r"(?i)^\(?generated[^)]*\)?[:*\s-]*", "", cleaned).strip()
        return cleaned.lstrip("* \n\t").rstrip("* \n\t")

    image_analysis = re.search(r"(?i)(?:\*\*)?image analysis:?(?:\*\*)?", cleaned)
    if image_analysis:
        cleaned = cleaned[image_analysis.end() :].strip()
        cleaned = re.sub(r"(?i)^image analysis:\s*", "", cleaned).strip()
        return cleaned.lstrip("* \n\t").rstrip("* \n\t")

    reasoning_construction = re.search(r"(?i)(?:\*\*)?reasoning construction:?(?:\*\*)?", cleaned)
    if reasoning_construction:
        cleaned = cleaned[reasoning_construction.end() :].strip()
        cleaned = re.sub(r"(?i)^reasoning construction:\s*", "", cleaned).strip()
        return cleaned.lstrip("* \n\t").rstrip("* \n\t")

    drafting_text = re.search(r"(?i)(?:\*\*)?drafting the text:?(?:\*\*)?", cleaned)
    if drafting_text:
        cleaned = cleaned[drafting_text.end() :].strip()
        cleaned = re.sub(r"(?i)^drafting the text:\s*", "", cleaned).strip()
        return cleaned.lstrip("* \n\t").rstrip("* \n\t")

    refining_text = re.search(r"(?i)(?:\*\*)?refining the text:?(?:\*\*)?", cleaned)
    if refining_text:
        cleaned = cleaned[refining_text.end() :].strip()
        cleaned = re.sub(r"(?i)^refining the text:\s*", "", cleaned).strip()
        return cleaned.lstrip("* \n\t").rstrip("* \n\t\"")

    drafting_content = re.search(r"(?i)(?:\*\*)?drafting (?:the )?content:?(?:\*\*)?", cleaned)
    if drafting_content:
        cleaned = cleaned[drafting_content.end() :].strip()
        cleaned = re.sub(r"(?i)^drafting (?:the )?content:\s*", "", cleaned).strip()
        return cleaned.lstrip("* \n\t").rstrip("* \n\t")

    revised_draft = re.search(r"(?i)(?:\*\*)?revised draft:?(?:\*\*)?", cleaned)
    if revised_draft:
        cleaned = cleaned[revised_draft.end() :].strip()
        cleaned = re.sub(r"(?i)^revised draft:\s*", "", cleaned).strip()
        return cleaned.lstrip("* \n\t").rstrip("* \n\t")

    narrative = re.search(r"(?i)i need to construct a physically plausible narrative\.?", cleaned)
    if narrative:
        cleaned = cleaned[narrative.end() :].strip()

    anchors = [
        r"(?:\*\*)?storm\s+[_-]?id\b.*?:?(?:\*\*)?",
        r"(?:\*\*)?candidate(?: cyclone)?(?: regions?)?:?(?:\*\*)?",
        r"for storm\s+1\b",
    ]
    for pattern in anchors:
        match = re.search(pattern, cleaned, flags=re.I)
        if match and match.start() > 0:
            prefix = cleaned[: match.start()].lower()
            if any(token in prefix for token in ("user wants", "fixed numeric", "schema", "json", "template", "prompt", "reasoning string")):
                cleaned = cleaned[match.start() :].strip()
                break

        cleaned = re.sub(r"(?is)^the user wants.*?(?=(?:\*\*)?(?:input|satellite|storm|candidate|physical)|1\.)", "", cleaned).strip()
        cleaned = re.sub(r"(?is)^i need to .*?(?=(?:\*\*)?(?:input|satellite|storm|candidate|physical)|1\.)", "", cleaned).strip()
        cleaned = re.sub(r"(?is)^.*?fixed numeric target.*?(?=(?:\*\*)?(?:input|satellite|storm|candidate|physical)|1\.)", "", cleaned).strip()
        cleaned = re.sub(r"(?i)^input(?: data)? analysis:\s*", "", cleaned).strip()
    cleaned = cleaned.lstrip("* \n\t").rstrip("* \n\t")
    return cleaned


def sanitize_reasoning(reasoning: Any, target: dict[str, Any], stage: str) -> Any:
    if isinstance(reasoning, dict):
        expected = reasoning_schema_for_stage(stage)
        sanitized = {}
        for key in expected:
            value = reasoning.get(key, "")
            sanitized[key] = sanitize_reasoning(str(value or ""), target, stage)
        return sanitized

    cleaned = clean_freeform_reasoning(reasoning)
    cleaned = strip_front_matter_metadata(cleaned)
    cleaned = re.split(
        r"(?is)(?:\*\*)?(?:refining\b[^:：?!]*(?::|：|$)|this looks good|final answer draft|final polish|polishing the reasoning):?(?:\*\*)?",
        cleaned,
        maxsplit=1,
    )[0].strip()
    cleaned = re.sub(r"(?is)(?:\*\*)?reasoning strategy:?(?:\*\*)?.*?(?=(?:\*\*)?(?:satellite|visual|input)|-\s*\*\*satellite|$)", "", cleaned).strip()
    cleaned = re.sub(r"(?is)(?:\*\*)?constraints:?(?:\*\*)?.*?(?=(?:\*\*)?(?:image analysis|satellite|visual|input)|-\s*\*\*satellite|$)", "", cleaned).strip()
    cleaned = re.sub(r"(?is)^\s*(?:\*\*)?goal:?(?:\*\*)?.*?(?=(?:\*\*)?(?:satellite|candidate|physical|step\s*1)|\*\s+\*\*satellite|$)", "", cleaned).strip()
    cleaned = re.sub(r"(?is)(?:\*\*)?structure:?(?:\*\*)?.*?(?=(?:\*\*)?(?:satellite|candidate|physical|step\s*1)|\*\s+\*\*satellite|$)", "", cleaned).strip()
    polished_anchor = re.search(
        r"(?i)\b(the satellite imagery|the satellite image|satellite imagery reveals|analysis of the satellite imagery|the visible satellite imagery)\b",
        cleaned,
    )
    if polished_anchor and any(token in cleaned[: polished_anchor.start()].lower() for token in ("mention", "avoid specific", "refining", "reasoning", "candidate 1", "candidate 2")):
        cleaned = cleaned[polished_anchor.start() :].strip()
        cleaned = re.sub(r"(?im)^.*\b(?:target|fixed numeric|constraint|schema|prompt|json object|user wants|correction|drafting the reasoning|drafting the text|drafting the content|drafting content|revised draft|refining the text|synthesizing the reasoning|payload|image_assets|previous draft|i need to|goal:|structure:|mention\b|avoid specific)\b.*$", "", cleaned).strip()
    cleaned = re.sub(
        r"(?is)[^.?!]*\b(?:history_truth\s*/|content order|reasoning must|must follow|do not output|do not mention|return only json)[^.?!]*[.?!]",
        "",
        cleaned,
    ).strip()
    cleaned = re.sub(r"(?is)[^.?!]*(?:->|make it physically|final decision|final count|must be|must not)[^.?!]*[.?!]", "", cleaned).strip()
    cleaned = re.sub(r"(?is)(?:^|\s)\d+\.\s*(?:analyze|identify|apply|conclude)\b[^.?!]*[.?!]", " ", cleaned).strip()
    cleaned = re.sub(r"(?is)(?:^|\s)(?:step\s*\d+|start with)\s*[:.-]?\s*[^.?!]*[.?!]", " ", cleaned).strip()
    cleaned = re.sub(r"(?is)^\s*(?:satellite,\s*sst,\s*gph|satellite/sst/gph)\s+evidence\.\s*", "", cleaned).strip()
    cleaned = re.sub(r"(?im)^\s*[-*]?\s*(?:move to|note|make sure|checklist)\b[:\s-]*", "", cleaned)
    cleaned = re.sub(r"(?is)[^.?!]*\b(?:ensure it sounds|make it sound|sounds like a physical analysis)\b[^.?!]*[.?!]", "", cleaned).strip()
    cleaned = re.sub(r"(?i)\bcount\s*=\s*\d+\b", "the final detection count", cleaned)
    cleaned = re.sub(r"(?is)[^.?!]*\b(?:wait,|let's look|i will assume|i need to)\b[^.?!]*[.?!]", "", cleaned).strip()
    cleaned = re.sub(r"(?i)\b(?:wait,|actually,|let's look closer\.?)\s*", "", cleaned)
    cleaned = replace_target_values(cleaned, target, stage)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    cleaned = cleaned.strip(" \n\t\"'")
    return cleaned or default_reasoning(stage)


def strip_front_matter_metadata(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"(?im)^\s*[-*]?\s*\*{0,2}(?:time|basin|alignment data|images?)\*{0,2}\s*[:：].*(?:\n|$)", "", cleaned)
    for _ in range(3):
        cleaned = re.sub(r"(?is)^\s*(?:[-*]\s*)?(?:\*\*)?time(?:\*\*)?\s*[:：]\s*[^.?!]*[.?!]\s*", "", cleaned).strip()
        cleaned = re.sub(r"(?is)^\s*(?:[-*]\s*)?(?:\*\*)?basin(?:\*\*)?\s*[:：]\s*[^.?!]*[.?!]\s*", "", cleaned).strip()
        cleaned = re.sub(r"(?is)^\s*(?:[-*]\s*)?(?:\*\*)?alignment data(?:\*\*)?\s*[:：]\s*[^.?!]*[.?!]\s*", "", cleaned).strip()
        cleaned = re.sub(r"(?is)^\s*(?:this means|the alignment data indicates)[^.?!]*[.?!]\s*", "", cleaned).strip()
        cleaned = re.sub(r"(?is)^\s*(?:[-*]\s*)?(?:\*\*)?images?(?:\*\*)?\s*[:：]\s*", "", cleaned).strip()
        cleaned = re.sub(r"(?i)\b(?:satellite|sst|gph)\s*\(image\s*\d+\)\s*[:：]\s*", "", cleaned)
        cleaned = re.sub(r"(?i)\bimage\s*\d+\s*[:：]\s*", "", cleaned)
    return cleaned.strip()


def replace_target_values(text: str, target: dict[str, Any], stage: str) -> str:
    replacements: dict[str, str] = {}

    def add_number(value: Any, replacement: str) -> None:
        if value is None:
            return
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return
        forms = {f"{numeric:g}", f"{numeric:.1f}"}
        if numeric.is_integer():
            forms.add(str(int(numeric)))
        for form in forms:
            replacements[form] = replacement

    if stage == "detection":
        for det in target.get("detections", []):
            add_number(det.get("center_lat"), "the reported center latitude")
            add_number(det.get("center_lon"), "the reported center longitude")
    else:
        for storm in target.get("storms", []):
            if stage == "intensity":
                current_vmax = (storm.get("current_intensity") or {}).get("vmax_kt")
                forecast_vmax = (storm.get("forecast_24h_intensity") or {}).get("vmax_kt")
                add_number(current_vmax, describe_intensity(current_vmax))
                forecast = storm.get("forecast_24h_intensity", {})
                add_number(forecast.get("vmax_kt"), describe_intensity_forecast(forecast_vmax, current_vmax))
            if stage == "track":
                motion = storm.get("motion", {})
                add_number(motion.get("speed_kt"), describe_motion_speed(motion.get("speed_kt")))
                add_number(motion.get("direction_deg"), describe_motion_direction(motion.get("direction_deg")))

    cleaned = text
    for form, replacement in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
        escaped = re.escape(form)
        cleaned = re.sub(rf"(?<![A-Za-z0-9.]){escaped}\s*(?:kt|kts|knots?|degrees?|deg|°)(?![A-Za-z0-9])", replacement, cleaned)
    return cleaned


def describe_intensity(value: Any) -> str:
    try:
        vmax = float(value)
    except (TypeError, ValueError):
        return "the current storm intensity"
    if vmax < 25:
        return "weak tropical-depression strength"
    if vmax < 35:
        return "organized tropical-depression strength near tropical-storm threshold"
    if vmax < 50:
        return "tropical-storm strength"
    if vmax < 65:
        return "strong tropical-storm strength"
    return "typhoon/hurricane strength"


def describe_intensity_forecast(value: Any, current_value: Any) -> str:
    base = describe_intensity(value)
    try:
        delta = float(value) - float(current_value)
    except (TypeError, ValueError):
        return f"a forecast near {base}"
    if delta >= 10:
        return f"a strengthening forecast toward {base}"
    if delta <= -10:
        return f"a weakening forecast toward {base}"
    if delta > 0:
        return f"a slightly stronger forecast near {base}"
    if delta < 0:
        return f"a slightly weaker forecast near {base}"
    return f"a steady forecast near {base}"


def describe_motion_speed(value: Any) -> str:
    try:
        speed = float(value)
    except (TypeError, ValueError):
        return "the forecast motion speed"
    if speed < 8:
        return "slow translation"
    if speed < 16:
        return "moderate translation"
    return "fast translation"


def describe_motion_direction(value: Any) -> str:
    try:
        direction = float(value) % 360
    except (TypeError, ValueError):
        return "the forecast motion direction"
    sectors = [
        (22.5, "northward"),
        (67.5, "northeastward"),
        (112.5, "eastward"),
        (157.5, "southeastward"),
        (202.5, "southward"),
        (247.5, "southwestward"),
        (292.5, "westward"),
        (337.5, "northwestward"),
        (360.0, "northward"),
    ]
    for limit, label in sectors:
        if direction < limit:
            return label
    return "northward"


def reasoning_quality_warnings(reasoning: str, target: dict[str, Any], stage: str, payload: dict[str, Any]) -> list[str]:
    warnings = []
    stripped = reasoning.strip()
    if not stripped:
        return ["possibly_truncated"]
    if re.search(r"\b(?:in|with|and|or|of|by|from|to|the|a|an|visible in|shown in)\s*$", stripped, flags=re.I):
        warnings.append("possibly_truncated")
    if re.search(r"\b(?:disorganized|warm-core|warm core|vertical alignment|closed circulation|deep convection|low-level center|defined center)\s*$", stripped, flags=re.I):
        warnings.append("possibly_truncated")
    if re.search(r"(?:conclusion|final decision|final count)\s*[:.]?\s*$", stripped, flags=re.I):
        warnings.append("possibly_truncated")
    if not re.search(r"[.!?。！？]", stripped):
        warnings.append("possibly_truncated")
    return sorted(set(warnings))


def find_exact_target_leaks(reasoning: str, target: dict[str, Any], stage: str) -> list[str]:
    leaks: list[str] = []
    lower = reasoning.lower()
    storms = []
    if stage == "detection":
        storms.extend(target.get("detections") or [])
    else:
        storms.extend(target.get("storms") or [])
    for storm in storms:
        for key in ("storm_id", "sid_hint"):
            value = storm.get(key)
            if value and str(value).lower() in lower:
                leaks.append(key)
        values = []
        center = storm.get("center") or {}
        for key in ("center_lat", "center_lon"):
            values.append(storm.get(key))
        for key in ("lat", "lon"):
            values.append(center.get(key))
        if stage == "track":
            forecast = storm.get("forecast_24h_center") or {}
            values.extend([forecast.get("lat"), forecast.get("lon")])
        for value in values:
            for form in numeric_leak_forms(value):
                if re.search(rf"(?<![\d.-]){re.escape(form)}\s*[NSEW]?(?![\d.-])", reasoning):
                    leaks.append(form)
                    break
    return sorted(set(leaks))


def numeric_leak_forms(value: Any) -> set[str]:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return set()
    forms = {f"{numeric:g}", f"{numeric:.1f}", f"{numeric:.2f}"}
    forms.update(form.rstrip("0").rstrip(".") for form in list(forms))
    if numeric < 0:
        forms.update(form[1:] for form in list(forms) if form.startswith("-"))
    return {form for form in forms if len(form) >= 3}


def collect_answer_value_strings(target: dict[str, Any], stage: str) -> set[str]:
    values: set[str] = set()

    def add(value: Any) -> None:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return
        values.add(f"{numeric:g}")
        values.add(f"{numeric:.1f}")
        if numeric.is_integer():
            values.add(str(int(numeric)))

    if stage == "detection":
        add(target.get("tc_count"))
        for det in target.get("detections", []):
            center = det.get("center", {})
            add(center.get("lat"))
            add(center.get("lon"))
            add(det.get("center_lat"))
            add(det.get("center_lon"))
    else:
        for storm in target.get("storms", []):
            center = storm.get("center", {})
            add(center.get("lat"))
            add(center.get("lon"))
            if stage == "intensity":
                add((storm.get("current_intensity") or {}).get("vmax_kt"))
                add((storm.get("forecast_24h_intensity") or {}).get("vmax_kt"))
            elif stage == "track":
                forecast = storm.get("forecast_24h_center") or {}
                future = forecast
                motion = forecast.get("motion") or {}
                add(future.get("lat"))
                add(future.get("lon"))
                add((storm.get("motion") or {}).get("speed_kt"))
                add((storm.get("motion") or {}).get("direction_deg"))
    return values


def build_retry_prompt(prompt: str, warnings: list[str]) -> str:
    return (
        prompt
        + "\n\nCorrection constraints for the next response; do not mention these constraints in the output: "
        + ", ".join(warnings)
        + ". Return exactly one JSON object with exactly one key, \"reasoning\". The value must be the required stage-specific JSON object, every section must be polished narrative prose, must start directly with meteorological analysis, must cover satellite/SST/GPH evidence, must avoid meta or checklist language, and must not copy exact internal alignment values."
    )


def parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def wrap_target(reasoning: Any, results: dict[str, Any]) -> dict[str, Any]:
    return {"reasoning": reasoning, "results": results}


def default_reasoning(stage: str) -> dict[str, str]:
    defaults = {
        "detection": {
            "input_analysis": "Analyze basin-scale satellite, SST, and GPH images for possible tropical-cyclone disturbance signals.",
            "candidate_region_analysis": "Use overlapping multimodal evidence to screen tropical-cyclone and non-tropical candidate regions.",
            "physical_decision": "Apply tropical-cyclone physical constraints to determine the final detection result.",
        },
        "intensity": {
            "local_multimodal_history_analysis": "Analyze storm-local multimodal image features and historical intensity context.",
            "current_intensity_analysis": "Use cloud organization, thermal support, and environmental consistency to analyze current intensity.",
            "forecast_intensity_analysis": "Use historical trend and environmental signals to forecast 24h intensity.",
        },
        "track": {
            "multimodal_history_analysis": "Analyze basin-scale multimodal image features and historical track context.",
            "motion_tendency_analysis": "Use historical motion and GPH steering context to infer future motion tendency.",
            "forecast_track_analysis": "Apply physical constraints to forecast the 24h center position.",
        },
    }
    return defaults[stage]


def select_image_inputs(image_inputs: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    selected = []
    for item in image_inputs:
        modality = item.get("modality")
        level = item.get("level_hpa")
        if modality in {"satellite_image", "sea_surface_temperature"}:
            selected.append(item)
        elif modality == "geopotential_height" and int(level or -999) == int(args.gph_level_hpa):
            selected.append(item)
    return selected[: args.max_images]


def empty_record(args: argparse.Namespace, row: CatalogRow, target: dict[str, Any]) -> dict[str, Any]:
    return {
        "stage": args.stage,
        "teacher_target_mode": args.teacher_target_mode,
        "time_key": row.time_key,
        "basin": row.basin,
        "storm_index": getattr(row, "storm_index", None),
        "ok": True,
        "target": target,
    }


def teacher_row_key(stage: str, row: CatalogRow) -> str:
    storm_index = getattr(row, "storm_index", None)
    suffix = f":{int(storm_index):03d}" if storm_index is not None else ""
    return f"{stage}:{row.basin}:{row.time_key}{suffix}"


def load_done(path: Path) -> set[str]:
    done = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except Exception:
            continue
        if raw.get("ok"):
            storm_index = raw.get("storm_index")
            suffix = f":{int(storm_index):03d}" if storm_index is not None else ""
            done.add(f"{raw.get('stage')}:{raw.get('basin')}:{raw.get('time_key')}{suffix}")
    return done


if __name__ == "__main__":
    main()
