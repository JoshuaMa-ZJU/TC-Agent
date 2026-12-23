"""Shared CoT-GRPO trainer for the three task-specific LLMs."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import unsloth              
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.rl_rewards import check_cot_judge_available, judge_observations, tc_reward_func
from scripts.sft_detection_unsloth import build_detection_user_text, label_to_detection_target
from scripts.sft_detection_unsloth import load_reasoning_targets as load_detection_reasoning_targets
from scripts.sft_detection_unsloth import load_rows as load_detection_rows
from scripts.sft_forecast_unsloth import build_target_bundle, filter_rows_with_targets, load_case_with_history
from scripts.sft_forecast_unsloth import load_reasoning_targets as load_forecast_reasoning_targets
from scripts.sft_forecast_unsloth import load_rows as load_forecast_rows
from scripts.sft_forecast_unsloth import prune_payload_image_assets, select_temporal_image_inputs
from tc_agent.data_agent import split_training_rows
from tc_agent.data_agent import CatalogRow, DataAgent, build_intensity_case_package, build_llm_case_package
from tc_agent.llm_client import sanitize_model_payload
from tc_agent.prompts import INTENSITY_PROMPT, TRACK_PROMPT


DEFAULT_MODEL_PATH = None
DEFAULT_CATALOG = str(PROJECT_ROOT / "data" / "data_catalog.jsonl")
DEFAULT_OUTPUT_ROOT = str(PROJECT_ROOT / "outputs" / "grpo")


def main(stage: str | None = None, default_output_dir: str | None = None, reward_func: Any | None = None) -> None:
    args = parse_args(stage, default_output_dir)
    seed_everything(args.seed)
    if args.check_cot_judge:
        check_cot_judge_available()

    try:
        from unsloth import FastVisionModel
        from trl import GRPOConfig, GRPOTrainer
    except Exception as exc:
        raise SystemExit(
            "Missing GRPO dependencies. This environment currently needs TRL GRPO imports to work. "
            "If the error mentions mergekit, install it with: pip install mergekit. "
            f"Original import error: {exc}"
        ) from exc

    rows = build_rows(args)
    agent = DataAgent(catalog_path=args.catalog, history_hours=args.history_hours, training=True)
    args.reasoning_targets = load_reasoning_targets_for_stage(args)
    train_rows, eval_rows = split_training_rows(rows, args)
    if args.require_reasoning_labels:
        train_rows = [row for row in train_rows if row_has_reasoning(args.stage, row, args.reasoning_targets)]
        eval_rows = [row for row in eval_rows if row_has_reasoning(args.stage, row, args.reasoning_targets)]
    if args.stage in {"intensity", "track"}:
        train_rows = filter_rows_with_targets(agent, train_rows, args)
        eval_rows = filter_rows_with_targets(agent, eval_rows, args)

    train_dataset = LazyGRPODataset(agent, train_rows, args, "train")
    should_build_eval = bool(eval_rows) and args.eval_strategy != "no"
    eval_dataset = LazyGRPODataset(agent, eval_rows, args, "eval") if should_build_eval else None
    model, processor = FastVisionModel.from_pretrained(
        model_name=args.model_path,
        max_seq_length=args.max_prompt_length + args.max_completion_length,
        load_in_4bit=args.load_in_4bit,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        use_gradient_checkpointing="unsloth" if args.gradient_checkpointing else False,
        trust_remote_code=True,
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=args.finetune_vision_layers,
        finetune_language_layers=args.finetune_language_layers,
        finetune_attention_modules=args.finetune_attention_modules,
        finetune_mlp_modules=args.finetune_mlp_modules,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        random_state=args.seed,
        use_rslora=args.use_rslora,
        loftq_config=None,
        target_modules=args.target_modules,
    )
    FastVisionModel.for_training(model)
    patch_generate_unused_mm_kwargs(model)
    training_args = GRPOConfig(
        seed=args.seed,
        data_seed=args.seed,
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps if eval_dataset and args.eval_strategy == "steps" else None,
        eval_strategy=args.eval_strategy if eval_dataset else "no",
        save_total_limit=args.save_total_limit,
        bf16=True,
        report_to=args.report_to,
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        num_generations=args.num_generations,
        temperature=args.temperature,
        top_p=args.top_p,
        generation_kwargs={"use_cache": False},
        beta=args.beta,
        optim=args.optim,
        use_vllm=args.use_vllm,
        vllm_mode=args.vllm_mode,
        vllm_model_impl=args.vllm_model_impl,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_tensor_parallel_size=args.vllm_tensor_parallel_size,
        vllm_enable_sleep_mode=args.vllm_enable_sleep_mode,
        vllm_server_base_url=args.vllm_server_base_url,
        vllm_server_host=args.vllm_server_host,
        vllm_server_port=args.vllm_server_port,
        vllm_server_timeout=args.vllm_server_timeout,
        model_init_kwargs={
            "dtype": "bfloat16",
            "trust_remote_code": True,
            "load_in_4bit": args.load_in_4bit,
            "attn_implementation": args.attn_implementation,
        },
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_func or tc_reward_func,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    write_manifest(args, rows, train_rows, eval_rows)


def parse_args(stage: str | None, default_output_dir: str | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO/GSPO-style RL fine-tuning for TC LLM agents.")
    parser.add_argument("--stage", choices=["detection", "intensity", "track"], default=stage)
    parser.add_argument("--model-path", default=os.getenv("TC_VL_MODEL_PATH", DEFAULT_MODEL_PATH))
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--output-dir", default=default_output_dir)
    parser.add_argument("--reasoning-labels", default=None)
    parser.add_argument("--require-reasoning-labels", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--eval-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-manifest", help="Reuse a split_manifest.json instead of sampling.")
    parser.add_argument("--split-mode", choices=["sequential", "shuffle"], default="sequential")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history-hours", type=int, choices=(24,), default=24)
    parser.add_argument("--forecast-hours", type=int, default=24)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument(
        "--image-max-side",
        type=int,
        default=0,
        help="Resize attached PIL images so the longest side is at most this many pixels. 0 keeps original size.",
    )
    parser.add_argument("--gph-level-hpa", type=int, default=500)
    parser.add_argument("--max-prompt-length", type=int, default=8192)
    parser.add_argument("--max-completion-length", type=int, default=768)
    parser.add_argument(
        "--compact-rl-reasoning",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use shorter reasoning instructions for GRPO rollout while preserving the reasoning+results schema.",
    )
    parser.add_argument("--attn-implementation", default=os.getenv("TC_ATTN_IMPLEMENTATION", "flash_attention_2"))
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--target-modules", default="all-linear")
    parser.add_argument("--use-rslora", action="store_true")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--finetune-vision-layers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--finetune-language-layers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--finetune-attention-modules", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--finetune-mlp-modules", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--beta", type=float, default=0.0, help="KL coefficient; 0 avoids loading a reference model.")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--eval-strategy", choices=["no", "steps", "epoch"], default="no")
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--optim", default="adamw_8bit")
    parser.add_argument("--use-vllm", action=argparse.BooleanOptionalAction, default=os.getenv("TC_GRPO_USE_VLLM", "1").lower() not in {"0", "false", "no"})
    parser.add_argument("--vllm-mode", choices=["server", "colocate"], default=os.getenv("TC_GRPO_VLLM_MODE", "colocate"))
    parser.add_argument("--vllm-model-impl", choices=["transformers", "vllm"], default=os.getenv("TC_GRPO_VLLM_MODEL_IMPL", "transformers"))
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=float(os.getenv("TC_GRPO_VLLM_GPU_MEMORY_UTILIZATION", "0.25")))
    parser.add_argument("--vllm-tensor-parallel-size", type=int, default=int(os.getenv("TC_GRPO_VLLM_TP", "1")))
    parser.add_argument("--vllm-enable-sleep-mode", action=argparse.BooleanOptionalAction, default=os.getenv("TC_GRPO_VLLM_SLEEP_MODE", "1").lower() not in {"0", "false", "no"})
    parser.add_argument("--vllm-server-base-url", default=os.getenv("TC_GRPO_VLLM_SERVER_BASE_URL"))
    parser.add_argument("--vllm-server-host", default=os.getenv("TC_GRPO_VLLM_SERVER_HOST", "0.0.0.0"))
    parser.add_argument("--vllm-server-port", type=int, default=int(os.getenv("TC_GRPO_VLLM_SERVER_PORT", "8000")))
    parser.add_argument("--vllm-server-timeout", type=float, default=float(os.getenv("TC_GRPO_VLLM_SERVER_TIMEOUT", "240")))
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--check-cot-judge", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.stage is None:
        parser.error("--stage is required when using grpo_tc_agent.py directly")
    if args.output_dir is None:
        args.output_dir = str(Path(DEFAULT_OUTPUT_ROOT) / args.stage)
    if args.model_path is None:
        args.model_path = str(PROJECT_ROOT / "outputs" / "sft" / args.stage)
    if args.max_images is None:
        args.max_images = 8 if args.stage == "detection" else 15
    if args.reasoning_labels is None:
        env_name = f"TC_{args.stage.upper()}_REASONING_LABELS"
        args.reasoning_labels = os.getenv(
            env_name,
            str(PROJECT_ROOT / "outputs" / "teacher_reasoning" / f"{args.stage}.jsonl"),
        )
    if args.gradient_accumulation_steps * args.batch_size % args.num_generations != 0:
        parser.error("batch_size * gradient_accumulation_steps must be divisible by num_generations for GRPO.")
    return args


def build_rows(args: argparse.Namespace) -> list[CatalogRow]:
    if args.stage == "detection":
        return load_detection_rows(args.catalog, positive_only=False, max_samples=args.max_samples, seed=args.split_seed, split_mode=args.split_mode)
    return load_forecast_rows(args.catalog, max_samples=args.max_samples, seed=args.split_seed, split_mode=args.split_mode)


def build_grpo_example(
    agent: DataAgent,
    row: CatalogRow,
    args: argparse.Namespace,
    storm_index: int | None = None,
) -> dict[str, Any]:
    if args.stage == "detection":
        case = agent.load_case(row, include_arrays=False)
        case["history"] = []
        payload = build_llm_case_package(case, include_label=False, include_features=False, include_docs=False)
        image_inputs = payload.pop("_image_inputs", [])[: args.max_images]
        images = resize_images_for_grpo(
            [item["_pil_image"] for item in image_inputs if isinstance(item.get("_pil_image"), Image.Image)],
            args.image_max_side,
        )
        target = wrap_reasoning_target(args.stage, label_to_detection_target(case), args.reasoning_targets.get(row_key(args.stage, row)))
        user_text = (
            build_detection_user_text(payload)
            + compact_reasoning_instruction(args.stage, args.compact_rl_reasoning)
            + "\nReward is zero if the output is not valid JSON or does not follow the required schema."
        )
    else:
        case = load_case_with_history(agent, row)
        bundle = build_target_bundle(agent, row, case, args)
        if args.stage == "intensity":
            index = int(storm_index)
            detection_item = bundle["detections"]["detections"][index]
            detection = {"basin": row.basin, "tc_count": 1, "detections": [detection_item]}
            payload = build_intensity_case_package(
                case,
                detection,
                include_label=False,
                crop_radius_deg=10.0,
                gph_levels_hpa=[500],
            )
            image_inputs = payload.pop("_image_inputs", [])[: args.max_images]
            target_results = {"basin": row.basin, "storms": [bundle["target"]["storms"][index]]}
            payload["detections"] = detection
            prompt_text = INTENSITY_PROMPT
        else:
            payload = build_llm_case_package(case, include_label=False, include_features=False, include_docs=False)
            image_inputs = select_temporal_image_inputs(payload.pop("_image_inputs", []), args)
            prune_payload_image_assets(payload, {item["id"] for item in image_inputs})
            target_results = bundle["target"]
            payload["intensity"] = bundle["track_input_intensity"]
            prompt_text = TRACK_PROMPT
        images = resize_images_for_grpo(
            [item["_pil_image"] for item in image_inputs if isinstance(item.get("_pil_image"), Image.Image)],
            args.image_max_side,
        )
        target = wrap_reasoning_target(
            args.stage,
            target_results,
            args.reasoning_targets.get(row_key(args.stage, row, storm_index)),
        )
        payload["image_selection"] = {
            "spatial_scope": "10-degree storm-local crops" if args.stage == "intensity" else "basin-scale fields",
            "temporal_window": "current time plus four preceding 6-hourly cases",
            "per_time_images": ["satellite_image", "sea_surface_temperature", f"GPH {args.gph_level_hpa} hPa"],
            "max_attached_images": args.max_images,
        }
        user_text = (
            prompt_text
            + "\nUse the attached images as primary multimodal inputs. "
            + f"For each available time, use satellite image, SST heatmap, and GPH {args.gph_level_hpa} hPa heatmap; the sequence includes current plus the observations at -24, -18, -12 and -6 hours. "
            + "The JSON payload lists attached image IDs, modalities, units, GPH levels, and relative historical observations. Absolute times and storm identities are withheld. "
            + compact_reasoning_instruction(args.stage, args.compact_rl_reasoning)
            + "Reward is zero if the output is not valid JSON or does not follow the required schema.\n\n"
            + json.dumps(sanitize_model_payload(payload), ensure_ascii=False)
        )
    prompt = [{"role": "user", "content": user_text}]
    return {
        "prompt": prompt,
        "images": images,
        "judge_inputs": judge_observations(
            images, [v for v in image_inputs if isinstance(v.get("_pil_image"), Image.Image)],
            payload.get("history", []),
        ),
        "stage": args.stage,
        "target_json": json.dumps(target, ensure_ascii=False),
    }


def build_grpo_examples(agent: DataAgent, rows: list[CatalogRow], args: argparse.Namespace, split_name: str) -> list[dict[str, Any]]:
    total = len(rows)
    progress_every = max(1, int(os.getenv("TC_GRPO_DATASET_PROGRESS_EVERY", "100")))
    started = time.time()
    print(
        f"[grpo] building {split_name} dataset: rows={total}, stage={args.stage}, max_images={args.max_images}",
        flush=True,
    )
    examples: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        examples.append(build_grpo_example(agent, row, args))
        if idx == total or idx % progress_every == 0:
            elapsed = max(0.001, time.time() - started)
            rate = idx / elapsed
            remaining = (total - idx) / rate if rate > 0 else 0.0
            print(
                f"[grpo] {split_name} dataset {idx}/{total} "
                f"({rate:.2f} rows/s, eta={remaining / 60:.1f} min)",
                flush=True,
            )
    return examples


def resize_images_for_grpo(images: list[Image.Image], max_side: int) -> list[Image.Image]:
    if max_side <= 0:
        return images
    resized: list[Image.Image] = []
    for image in images:
        width, height = image.size
        longest = max(width, height)
        if longest <= max_side:
            resized.append(image)
            continue
        scale = max_side / float(longest)
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        resample = getattr(Image, "Resampling", Image).BICUBIC
        resized.append(image.resize(new_size, resample=resample))
    return resized


def compact_reasoning_instruction(stage: str, enabled: bool) -> str:
    if not enabled:
        return "\n"
    keys = {
        "detection": ["input_analysis", "candidate_region_analysis", "physical_decision"],
        "intensity": [
            "local_multimodal_history_analysis",
            "current_intensity_analysis",
            "forecast_intensity_analysis",
        ],
        "track": ["multimodal_history_analysis", "motion_tendency_analysis", "forecast_track_analysis"],
    }[stage]
    key_text = ", ".join(keys)
    return (
        "\nFor this GRPO rollout, keep reasoning compact: write exactly one concise sentence for each reasoning key "
        f"({key_text}), then output the numeric results. Do not expand into long case notes. "
        "Finish immediately after the final JSON closing brace.\n"
    )


class ListDataset(Dataset):
    """Avoid Hugging Face Arrow conversion for multimodal samples with PIL images."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


class LazyGRPODataset(Dataset):
    """Build multimodal samples on demand so large PIL image sets are not cached in RAM."""

    def __init__(self, agent: DataAgent, rows: list[CatalogRow], args: argparse.Namespace, split_name: str) -> None:
        self.agent = agent
        self.args = args
        self.split_name = split_name
        self.items: list[tuple[CatalogRow, int | None]] = []
        for row in rows:
            if args.stage == "intensity":
                case = load_case_with_history(agent, row)
                bundle = build_target_bundle(agent, row, case, args)
                for storm_index in range(len(bundle["target"].get("storms", []))):
                    key = row_key(args.stage, row, storm_index)
                    if not args.require_reasoning_labels or key in args.reasoning_targets:
                        self.items.append((row, storm_index))
            else:
                self.items.append((row, None))
        print(
            f"[grpo] using lazy {split_name} dataset: rows={len(self.items)}, "
            f"stage={args.stage}, max_images={args.max_images}",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row, storm_index = self.items[idx]
        return build_grpo_example(self.agent, row, self.args, storm_index)


def patch_generate_unused_mm_kwargs(model: Any) -> None:
    """Let generate keep Qwen3.5-VL's mm_token_type_ids while bypassing stale validation."""

    def wrap_validator(obj: Any) -> None:
        old_validator = getattr(obj, "_validate_model_kwargs", None)
        if old_validator is None or getattr(old_validator, "_tc_agent_patched", False):
            return

        def validate_without_mm_token_type_ids(model_kwargs: dict[str, Any]) -> Any:
            validation_kwargs = dict(model_kwargs)
            validation_kwargs.pop("mm_token_type_ids", None)
            return old_validator(validation_kwargs)

        validate_without_mm_token_type_ids._tc_agent_patched = True                              
        setattr(obj, "_validate_model_kwargs", validate_without_mm_token_type_ids)

    wrap_validator(model)
    base_model = getattr(model, "base_model", None)
    if base_model is not None:
        wrap_validator(base_model)
    inner_model = getattr(base_model, "model", None) if base_model is not None else None
    if inner_model is not None:
        wrap_validator(inner_model)


def wrap_reasoning_target(stage: str, results: dict[str, Any], teacher_target: dict[str, Any] | None = None) -> dict[str, Any]:
    if teacher_target and teacher_target.get("results") != results:
        raise ValueError("Teacher targets differ from the current case. Regenerate the reasoning labels.")
    if teacher_target and isinstance(teacher_target.get("reasoning"), dict):
        return {"reasoning": teacher_target["reasoning"], "results": results}
    templates = {
        "detection": {
            "input_analysis": "Analyze satellite, SST, and geopotential-height images for tropical-cyclone-related signals.",
            "candidate_region_analysis": "Screen candidate tropical-cyclone regions and explain why each is retained or rejected.",
            "physical_decision": "Apply physical constraints to decide whether a tropical cyclone exists and where its center is located.",
        },
        "intensity": {
            "local_multimodal_history_analysis": "Analyze satellite, SST, GPH, and historical intensity near the identified storm.",
            "current_intensity_analysis": "Estimate current intensity using tropical-cyclone physical knowledge.",
            "forecast_intensity_analysis": "Use historical and environmental signals to forecast the 24h intensity trend.",
        },
        "track": {
            "multimodal_history_analysis": "Analyze basin-scale multimodal storm features and historical track evidence.",
            "motion_tendency_analysis": "Infer future motion from historical displacement and environmental steering.",
            "forecast_track_analysis": "Predict the 24h center position under physical track constraints.",
        },
    }
    return {"reasoning": templates[stage], "results": results}


def load_reasoning_targets_for_stage(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    if args.stage == "detection":
        return load_detection_reasoning_targets(args.reasoning_labels, args.stage)
    return load_forecast_reasoning_targets(args.reasoning_labels, args.stage)


def row_key(stage: str, row: CatalogRow, storm_index: int | None = None) -> str:
    suffix = f":{int(storm_index):03d}" if storm_index is not None else ""
    return f"{stage}:{row.basin}:{row.time_key}{suffix}"


def row_has_reasoning(stage: str, row: CatalogRow, targets: dict[str, dict[str, Any]]) -> bool:
    key = row_key(stage, row)
    if key in targets:
        return True
    prefix = key + ":"
    return any(candidate.startswith(prefix) for candidate in targets)


def write_manifest(args: argparse.Namespace, rows: list[CatalogRow], train_rows: list[CatalogRow], eval_rows: list[CatalogRow]) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "backend": "trl_grpo",
        "note": "GRPO/GSPO-style RL fine-tuning. Invalid output format receives reward 0 before task-error rewards are computed.",
        "stage": args.stage,
        "model_path": args.model_path,
        "catalog": args.catalog,
        "total_rows": len(rows),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "eval_fraction": args.eval_fraction,
        "seed": args.seed,
        "data_seed": args.seed,
        "split_mode": args.split_mode,
        "max_images": args.max_images,
        "image_max_side": args.image_max_side,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "num_generations": args.num_generations,
        "compact_rl_reasoning": args.compact_rl_reasoning,
        "learning_rate": args.learning_rate,
        "reward_weights": {
            "format": os.getenv("TC_RL_FORMAT_REWARD_WEIGHT", "1.0"),
            "task": os.getenv("TC_RL_TASK_REWARD_WEIGHT", "2.0"),
            "cot": os.getenv("TC_RL_COT_REWARD_WEIGHT", "1.0"),
        },
        "reward": reward_description(args.stage),
    }
    (out / "grpo_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def reward_description(stage: str) -> str:
    if stage == "detection":
        return "Format gate, then count reward and localization reward in [0, 1], plus Qwen CoT judge reward; default weights are format=1, mean task reward=2, cot=1."
    if stage == "intensity":
        return "Format gate, then current-vmax and 24h-forecast-vmax rewards in [0, 1], plus Qwen CoT judge reward; default weights are format=1, mean task reward=2, cot=1."
    return "Format gate, then 24h forecast-center haversine reward in [0, 1], plus Qwen CoT judge reward; default weights are format=1, task=2, cot=1."


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
