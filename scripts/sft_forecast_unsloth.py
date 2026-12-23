"""Shared QLoRA trainer for intensity and track prediction."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tc_agent.data_agent import split_training_rows, training_time
from tc_agent.data_agent import CatalogRow, DataAgent, build_intensity_case_package, build_llm_case_package
from tc_agent.llm_client import sanitize_model_payload
from tc_agent.geo import bearing_deg, haversine_km
from tc_agent.prompts import INTENSITY_PROMPT, TRACK_PROMPT


DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "models" / "Qwen3.5-9B")
DEFAULT_CATALOG = str(PROJECT_ROOT / "data" / "data_catalog.jsonl")
DEFAULT_OUTPUT_ROOT = str(PROJECT_ROOT / "outputs" / "sft")
DEFAULT_REASONING_LABEL_ROOT = str(PROJECT_ROOT / "outputs" / "teacher_reasoning")


def main(stage: str | None = None, default_output_dir: str | None = None) -> None:
    args = parse_args(stage=stage, default_output_dir=default_output_dir)
    seed_everything(args.seed)

    try:
        from unsloth import FastVisionModel
        from unsloth.trainer import UnslothVisionDataCollator
        from trl import SFTConfig, SFTTrainer
    except Exception as exc:
        raise SystemExit(
            "Missing Unsloth training dependencies. Install Unsloth first, then rerun. "
            f"Original import error: {exc}"
        ) from exc

    rows = load_rows(args.catalog, args.max_samples, args.split_seed, args.split_mode)
    train_rows_raw, eval_rows_raw = split_training_rows(rows, args)

    agent = DataAgent(catalog_path=args.catalog, history_hours=args.history_hours, training=True)
    reasoning_targets = load_reasoning_targets(args.reasoning_labels, args.stage)
    if args.require_reasoning_labels:
        train_rows_raw = [row for row in train_rows_raw if row_has_reasoning(args.stage, row, reasoning_targets)]
        eval_rows_raw = [row for row in eval_rows_raw if row_has_reasoning(args.stage, row, reasoning_targets)]
    train_rows = filter_rows_with_targets(agent, train_rows_raw, args)
    eval_rows = filter_rows_with_targets(agent, eval_rows_raw, args)

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=args.model_path,
        max_seq_length=args.max_seq_length,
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

    train_dataset = ForecastUnslothDataset(agent, train_rows, args, reasoning_targets)
    eval_dataset = ForecastUnslothDataset(agent, eval_rows, args, reasoning_targets) if eval_rows else None
    training_args = SFTConfig(
        seed=args.seed,
        data_seed=args.seed,
        output_dir=args.output_dir,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps if eval_dataset and args.eval_strategy == "steps" else None,
        eval_strategy=args.eval_strategy if eval_dataset else "no",
        save_total_limit=args.save_total_limit,
        bf16=True,
        optim=args.optim,
        report_to=args.report_to,
        dataloader_num_workers=args.dataloader_num_workers,
        max_seq_length=args.max_seq_length,
    )
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(
            model,
            tokenizer,
            max_seq_length=args.max_seq_length,
            train_on_responses_only=args.train_on_responses_only,
            instruction_part=args.instruction_part,
            response_part=args.response_part,
            completion_only_loss=True,
        ),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    write_training_manifest(args, rows, train_rows_raw, eval_rows_raw, train_rows, eval_rows)


def parse_args(stage: str | None, default_output_dir: str | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unsloth QLoRA SFT for TC intensity or track agents with Qwen3.5-VL.")
    parser.add_argument("--stage", choices=["intensity", "track"], default=stage)
    parser.add_argument("--model-path", default=os.getenv("TC_VL_MODEL_PATH", DEFAULT_MODEL_PATH))
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--output-dir", default=default_output_dir)
    parser.add_argument("--reasoning-labels", default=None)
    parser.add_argument("--require-reasoning-labels", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--eval-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-manifest", help="Reuse a split_manifest.json instead of sampling.")
    parser.add_argument("--split-mode", choices=["sequential", "shuffle"], default="sequential")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history-hours", type=int, choices=(24,), default=24)
    parser.add_argument("--forecast-hours", type=int, default=24)
    parser.add_argument("--max-images", type=int, default=15)
    parser.add_argument("--gph-level-hpa", type=int, default=500)
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--attn-implementation", default=os.getenv("TC_ATTN_IMPLEMENTATION", "flash_attention_2"))
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--target-modules", default="all-linear")
    parser.add_argument("--use-rslora", action="store_true")
    parser.add_argument("--finetune-vision-layers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--finetune-language-layers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--finetune-attention-modules", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--finetune-mlp-modules", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-on-responses-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--instruction-part", default="<|im_start|>user\n")
    parser.add_argument("--response-part", default="<|im_start|>assistant\n")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--eval-strategy", choices=["no", "steps", "epoch"], default="epoch")
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--optim", default="adamw_8bit")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    args = parser.parse_args()
    if args.stage is None:
        parser.error("--stage is required when using sft_forecast_unsloth.py directly")
    if args.output_dir is None:
        args.output_dir = str(Path(DEFAULT_OUTPUT_ROOT) / args.stage)
    if args.reasoning_labels is None:
        env_name = f"TC_{args.stage.upper()}_REASONING_LABELS"
        args.reasoning_labels = os.getenv(
            env_name,
            str(Path(DEFAULT_REASONING_LABEL_ROOT) / f"{args.stage}.jsonl"),
        )
    return args


class ForecastUnslothDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        agent: DataAgent,
        rows: list[CatalogRow],
        args: argparse.Namespace,
        reasoning_targets: dict[str, dict[str, Any]] | None = None,
    ):
        self.agent = agent
        self.args = args
        self.reasoning_targets = reasoning_targets or {}
        self.items: list[tuple[CatalogRow, int | None]] = []
        for row in rows:
            if args.stage == "intensity":
                case = load_case_with_history(agent, row)
                target_info = build_target_bundle(agent, row, case, args)
                for storm_index in range(len(target_info["target"].get("storms", []))):
                    key = row_key(args.stage, row, storm_index)
                    if not args.require_reasoning_labels or key in self.reasoning_targets:
                        self.items.append((row, storm_index))
            else:
                key = row_key(args.stage, row)
                if not args.require_reasoning_labels or key in self.reasoning_targets:
                    self.items.append((row, None))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row, storm_index = self.items[idx]
        case = load_case_with_history(self.agent, row)
        target_info = build_target_bundle(self.agent, row, case, self.args)
        if self.args.stage == "intensity":
            detection_item = target_info["detections"]["detections"][int(storm_index)]
            detection = {"basin": case["basin"], "tc_count": 1, "detections": [detection_item]}
            payload = build_intensity_case_package(
                case,
                detection,
                include_label=False,
                crop_radius_deg=10.0,
                gph_levels_hpa=[500],
            )
            image_inputs = payload.pop("_image_inputs", [])[: self.args.max_images]
            target = {
                "basin": case["basin"],
                "storms": [target_info["target"]["storms"][int(storm_index)]],
            }
            payload["detections"] = detection
            prompt = INTENSITY_PROMPT
        else:
            payload = build_llm_case_package(case, include_label=False, include_features=False, include_docs=False)
            image_inputs = select_temporal_image_inputs(payload.pop("_image_inputs", []), self.args)
            prune_payload_image_assets(payload, {item["id"] for item in image_inputs})
            target = target_info["target"]
            payload["intensity"] = target_info["track_input_intensity"]
            prompt = TRACK_PROMPT
        images = [item["_pil_image"] for item in image_inputs if isinstance(item.get("_pil_image"), Image.Image)]
        payload["image_selection"] = {
            "spatial_scope": "10-degree storm-local crops" if self.args.stage == "intensity" else "basin-scale fields",
            "temporal_window": "current time plus four preceding 6-hourly cases",
            "per_time_images": ["satellite_image", "sea_surface_temperature", f"GPH {self.args.gph_level_hpa} hPa"],
            "max_attached_images": self.args.max_images,
        }
        user_text = (
            prompt
            + "\nUse the attached images as primary multimodal inputs. "
            + f"For each available time, use satellite image, SST heatmap, and GPH {self.args.gph_level_hpa} hPa heatmap; the sequence includes current plus the observations at -24, -18, -12 and -6 hours. "
            + "The JSON payload lists attached image IDs, modalities, units, GPH levels, and relative historical observations. Absolute times and storm identities are withheld.\n\n"
            + json.dumps(sanitize_model_payload(payload), ensure_ascii=False)
        )
        content = [{"type": "text", "text": user_text}]
        content.extend({"type": "image", "image": image} for image in images)
        return {
            "messages": [
                {"role": "user", "content": content},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                wrap_reasoning_target(
                                    self.args.stage,
                                    target,
                                    self.reasoning_targets.get(row_key(self.args.stage, row, storm_index)),
                                ),
                                ensure_ascii=False,
                            ),
                        }
                    ],
                },
            ]
        }


def load_rows(catalog_path: str, max_samples: int, seed: int, split_mode: str) -> list[CatalogRow]:
    rows: list[CatalogRow] = []
    for line in Path(catalog_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        if not training_time(raw["time_key"], interval_hours=6):
            continue
        paths = {k: raw[k] for k in ["image", "gph", "sst", "label", "image_doc", "gph_doc", "sst_doc"]}
        rows.append(CatalogRow(time_key=raw["time_key"], basin=raw["basin"], paths=paths))
    if split_mode == "shuffle":
        rng = random.Random(seed)
        rng.shuffle(rows)
    return rows[:max_samples] if max_samples > 0 else rows


def select_temporal_image_inputs(image_inputs: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    selected = []
    for item in image_inputs:
        modality = item.get("modality")
        level = item.get("level_hpa")
        if modality in {"satellite_image", "sea_surface_temperature"}:
            selected.append(item)
        elif modality == "geopotential_height" and int(level or -999) == int(args.gph_level_hpa):
            selected.append(item)
    return selected[: args.max_images]


def prune_payload_image_assets(payload: Any, selected_ids: set[str]) -> None:
    if isinstance(payload, dict):
        if isinstance(payload.get("image_assets"), list):
            payload["image_assets"] = [
                item for item in payload["image_assets"] if isinstance(item, dict) and item.get("id") in selected_ids
            ]
        for value in payload.values():
            prune_payload_image_assets(value, selected_ids)
    elif isinstance(payload, list):
        for item in payload:
            prune_payload_image_assets(item, selected_ids)


def filter_rows_with_targets(agent: DataAgent, rows: list[CatalogRow], args: argparse.Namespace) -> list[CatalogRow]:
    kept = []
    for row in rows:
        if len(agent.get_history_rows(row)) != 4:
            continue
        case = load_light_case(row)
        bundle = build_target_bundle(agent, row, case, args)
        storms = bundle["target"].get("storms", [])
        if storms:
            kept.append(row)
    return kept


def load_case_with_history(agent: DataAgent, row: CatalogRow) -> dict[str, Any]:
    case = load_light_case(row)
    case["history"] = [load_light_case(r) for r in agent.get_history_rows(row)]
    return case


def load_light_case(row: CatalogRow) -> dict[str, Any]:
    return {
        "available": True,
        "time_key": row.time_key,
        "basin": row.basin,
        "paths": row.paths,
        "features": {},
        "docs": {},
        "label": read_label(row.paths["label"]),
        "history": [],
    }


def build_target_bundle(agent: DataAgent, row: CatalogRow, case: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    current = label_items(case)
    future = future_label_items(agent, row, args.forecast_hours)
    eligible = []
    for idx, item in enumerate(current):
        if sum(x["sid_hint"] == item["sid_hint"] for x in current) != 1:
            continue
        if item["vmax_kt"] is None:
            continue
        future_item = match_future_item(item, future)
        if future_item is None or future_item["vmax_kt"] is None:
            continue
        eligible.append((idx, item, future_item))
    detections = detection_input(case, eligible)
    intensity = intensity_target(case, eligible, detections)
    if args.stage == "intensity":
        return {"detections": {"basin": case["basin"], "tc_count": len(detections), "detections": detections}, "target": intensity}
    return {
        "intensity": intensity,
        "track_input_intensity": track_input_intensity(case, eligible, detections),
        "target": track_target(case, eligible, intensity),
    }


def label_items(case: dict[str, Any]) -> list[dict[str, Any]]:
    label = case.get("label", {})
    positions = label.get("tc_positions", [])
    sids = label.get("tc_sids", [])
    winds = label.get("tc_msw", [])
    items = []
    for idx, pos in enumerate(positions):
        items.append(
            {
                "idx": idx,
                "sid_hint": sids[idx] if idx < len(sids) else None,
                "lat": float(pos[0]),
                "lon": float(pos[1]),
                "vmax_kt": to_float(winds[idx]) if idx < len(winds) else None,
            }
        )
    return items


def future_label_items(agent: DataAgent, row: CatalogRow, forecast_hours: int) -> list[dict[str, Any]]:
    future_key = (row.dt + timedelta(hours=forecast_hours)).strftime("%Y%m%d_%H%M")
    if not training_time(future_key):
        return []
    future_row = agent.by_key.get((future_key, row.basin))
    if future_row is None:
        return []
    return label_items(load_light_case(future_row))


def match_future_item(current, future):
    sid = current.get("sid_hint")
    if not sid or str(sid).strip().lower() in {"", "nan", "none"}:
        return None
    matches = [item for item in future if item.get("sid_hint") == sid]
    return matches[0] if len(matches) == 1 else None


def detection_input(case: dict[str, Any], eligible: list[tuple[int, dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
    detections = []
    for out_idx, (_, item, _) in enumerate(eligible):
        detections.append(
            {
                "storm_id": make_storm_id(case, out_idx),
                "center_lat": item["lat"],
                "center_lon": item["lon"],
                "confidence": 0.95,
            }
        )
    return detections


def intensity_target(case: dict[str, Any], eligible: list[tuple[int, dict[str, Any], dict[str, Any]]], detections: list[dict[str, Any]]) -> dict[str, Any]:
    storms = []
    for out_idx, (_, item, future_item) in enumerate(eligible):
        vmax = float(item["vmax_kt"])
        future_vmax = float(future_item["vmax_kt"])
        storms.append(
            {
                "storm_id": detections[out_idx]["storm_id"],
                "center": {"lat": item["lat"], "lon": item["lon"]},
                "current_intensity": {
                    "vmax_kt": round(vmax, 1),
                    "confidence": 0.95,
                },
                "forecast_24h_intensity": {
                    "vmax_kt": round(future_vmax, 1),
                    "confidence": 0.9,
                },
            }
        )
    return {"basin": case["basin"], "storms": storms}


def track_input_intensity(case: dict[str, Any], eligible: list[tuple[int, dict[str, Any], dict[str, Any]]], detections: list[dict[str, Any]]) -> dict[str, Any]:
    storms = []
    for out_idx, (_, item, _) in enumerate(eligible):
        vmax = float(item["vmax_kt"])
        storms.append(
            {
                "storm_id": detections[out_idx]["storm_id"],
                "center": {"lat": item["lat"], "lon": item["lon"]},
                "current_intensity": {
                    "vmax_kt": round(vmax, 1),
                    "confidence": 0.95,
                },
            }
        )
    return {"basin": case["basin"], "storms": storms}


def track_target(case: dict[str, Any], eligible: list[tuple[int, dict[str, Any], dict[str, Any]]], intensity: dict[str, Any]) -> dict[str, Any]:
    storms = []
    for out_idx, (_, item, future_item) in enumerate(eligible):
        distance = haversine_km(item["lat"], item["lon"], future_item["lat"], future_item["lon"])
        direction = bearing_deg(item["lat"], item["lon"], future_item["lat"], future_item["lon"])
        storms.append(
            {
                "storm_id": intensity["storms"][out_idx]["storm_id"],
                "current_center": {"lat": item["lat"], "lon": item["lon"]},
                "forecast_24h_center": {"lat": round(future_item["lat"], 2), "lon": round(future_item["lon"], 2)},
                "motion": {"direction_deg": round(direction, 1), "speed_kt": round(distance / 24.0 / 1.852, 1)},
                "confidence": 0.9,
            }
        )
    return {"basin": case["basin"], "storms": storms}


def wrap_reasoning_target(stage: str, results: dict[str, Any], teacher_target: dict[str, Any] | None = None) -> dict[str, Any]:
    if teacher_target and teacher_target.get("results") != results:
        raise ValueError("Teacher targets differ from the current case. Regenerate the reasoning labels.")
    if teacher_target and isinstance(teacher_target.get("reasoning"), dict):
        return {"reasoning": teacher_target["reasoning"], "results": results}
    if stage == "intensity":
        reasoning = {
            "local_multimodal_history_analysis": "The local satellite, SST, selected GPH image sequence, and historical intensity observations are analyzed around each confirmed storm center.",
            "current_intensity_analysis": "The current intensity target is explained through visible storm organization, local thermal support, environmental consistency, and confidence.",
            "forecast_intensity_analysis": "The 24h intensity target is explained through current structure, SST/GPH context, and historical intensity tendency while avoiding unsupported rapid-change claims.",
        }
    else:
        reasoning = {
            "multimodal_history_analysis": "The basin-scale satellite, SST, selected GPH image sequence, and historical track observations are analyzed for all confirmed storms.",
            "motion_tendency_analysis": "The future motion tendency is explained from recent displacement persistence and broad GPH steering/environment context.",
            "forecast_track_analysis": "The 24h forecast center target is explained through physically plausible translation, basin constraints, and confidence.",
        }
    return {"reasoning": reasoning, "results": results}


def load_reasoning_targets(paths: str | None, stage: str) -> dict[str, dict[str, Any]]:
    targets: dict[str, dict[str, Any]] = {}
    if not paths:
        return targets
    for path_text in paths.split(","):
        path = Path(path_text).expanduser()
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("ok") is False or row.get("quality_warnings"):
                continue
            target = row.get("target")
            if not isinstance(target, dict) or not isinstance(target.get("reasoning"), dict):
                continue
            storm_index = row.get("storm_index")
            suffix = f":{int(storm_index):03d}" if storm_index is not None else ""
            key = f"{row.get('stage') or stage}:{row.get('basin')}:{row.get('time_key')}{suffix}"
            targets[key] = target
    return targets


def row_key(stage: str, row: CatalogRow, storm_index: int | None = None) -> str:
    suffix = f":{int(storm_index):03d}" if storm_index is not None else ""
    return f"{stage}:{row.basin}:{row.time_key}{suffix}"


def row_has_reasoning(stage: str, row: CatalogRow, targets: dict[str, dict[str, Any]]) -> bool:
    key = row_key(stage, row)
    if key in targets:
        return True
    prefix = key + ":"
    return any(candidate.startswith(prefix) for candidate in targets)


def make_storm_id(case: dict[str, Any], idx: int) -> str:
    return f"{case['basin']}-{idx + 1:03d}"


def to_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except Exception:
        return None


def read_label(path: str) -> dict[str, Any]:
    raw = np.load(path, allow_pickle=True).item()
    return {
        "tc_count": int(raw.get("tc_count", 0) or 0),
        "tc_positions": [list(x) for x in raw.get("tc_positions", [])],
        "tc_sids": list(raw.get("tc_sids", [])),
        "tc_msw": [to_float(x) for x in raw.get("tc_msw", [])],
    }


def write_training_manifest(
    args: argparse.Namespace,
    rows: list[CatalogRow],
    train_rows_raw: list[CatalogRow],
    eval_rows_raw: list[CatalogRow],
    train_rows: list[CatalogRow],
    eval_rows: list[CatalogRow],
) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lora_config = {
        "r": args.lora_r,
        "alpha": args.lora_alpha,
        "dropout": args.lora_dropout,
        "target_modules": args.target_modules,
        "load_in_4bit": args.load_in_4bit,
        "finetune_vision_layers": args.finetune_vision_layers,
        "finetune_language_layers": args.finetune_language_layers,
        "finetune_attention_modules": args.finetune_attention_modules,
        "finetune_mlp_modules": args.finetune_mlp_modules,
    }
    manifest = {
        "backend": "unsloth",
        "stage": args.stage,
        "model_path": args.model_path,
        "catalog": args.catalog,
        "output_dir": args.output_dir,
        "total_catalog_samples": len(rows),
        "raw_train_samples": len(train_rows_raw),
        "raw_eval_samples": len(eval_rows_raw),
        "train_samples_with_targets": len(train_rows),
        "eval_samples_with_targets": len(eval_rows),
        "eval_fraction": args.eval_fraction,
        "seed": args.seed,
        "data_seed": args.seed,
        "split_mode": args.split_mode,
        "history_hours": args.history_hours,
        "forecast_hours": args.forecast_hours,
        "max_images": args.max_images,
        "gph_level_hpa": args.gph_level_hpa,
        "image_selection_note": "Each available time contributes three attached images: satellite, SST, and one selected GPH level. Defaults to current plus four historical cases, using 500 hPa GPH, max 15 images.",
        "max_seq_length": args.max_seq_length,
        "target_definition": target_definition(args.stage),
        "lora": lora_config,
        "lora_config": lora_config,
        "train_first": row_id(train_rows[0]) if train_rows else None,
        "train_last": row_id(train_rows[-1]) if train_rows else None,
        "eval_first": row_id(eval_rows[0]) if eval_rows else None,
        "eval_last": row_id(eval_rows[-1]) if eval_rows else None,
    }
    (out / "training_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def target_definition(stage: str) -> str:
    if stage == "intensity":
        return "Current vmax_kt comes from current best-track tc_msw; forecast_24h_intensity.vmax_kt comes from same-SID +24h best-track tc_msw."
    return "forecast_24h_center comes from same-SID +24h best-track tc_positions; motion is derived from current-to-future haversine distance and bearing."


def row_id(row: CatalogRow) -> dict[str, str]:
    return {"time_key": row.time_key, "basin": row.basin}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
