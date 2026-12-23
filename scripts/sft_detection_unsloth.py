"""QLoRA supervised fine-tuning for detection and localization."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tc_agent.data_agent import split_training_rows, training_time
from tc_agent.data_agent import CatalogRow, DataAgent, build_llm_case_package
from tc_agent.llm_client import sanitize_model_payload
from tc_agent.prompts import DETECTION_PROMPT


DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "models" / "Qwen3.5-9B")
DEFAULT_CATALOG = str(PROJECT_ROOT / "data" / "data_catalog.jsonl")
DEFAULT_OUTPUT_DIR = str(PROJECT_ROOT / "outputs" / "sft" / "detection")
DEFAULT_REASONING_LABELS = str(PROJECT_ROOT / "outputs" / "teacher_reasoning" / "detection.jsonl")


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    try:
        from unsloth import FastVisionModel
        from unsloth.trainer import UnslothVisionDataCollator
        from trl import SFTConfig, SFTTrainer
    except Exception as exc:
        raise SystemExit(
            "Missing Unsloth training dependencies. Install Unsloth first, then rerun. "
            "See https://unsloth.ai/docs/get-started/installation.\n"
            "Typical local install starts with: curl -fsSL https://unsloth.ai/install.sh | sh\n"
            f"Original import error: {exc}"
        ) from exc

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

    reasoning_targets = load_reasoning_targets(args.reasoning_labels, "detection")
    rows = load_rows(args.catalog, args.positive_only, args.max_samples, args.split_seed, args.split_mode)
    if args.require_reasoning_labels:
        rows = [row for row in rows if row_key("detection", row) in reasoning_targets]
    train_rows, eval_rows = split_training_rows(rows, args)
    agent = DataAgent(catalog_path=args.catalog, history_hours=0, training=True)
    train_dataset = DetectionUnslothDataset(agent, train_rows, args.max_images, reasoning_targets)
    eval_dataset = DetectionUnslothDataset(agent, eval_rows, args.max_images, reasoning_targets) if eval_rows else None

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
    write_training_manifest(args, rows, train_rows, eval_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unsloth QLoRA SFT for TC detection/localization with Qwen3.5-VL.")
    parser.add_argument("--model-path", default=os.getenv("TC_VL_MODEL_PATH", DEFAULT_MODEL_PATH))
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--reasoning-labels", default=os.getenv("TC_DETECTION_REASONING_LABELS", DEFAULT_REASONING_LABELS))
    parser.add_argument("--require-reasoning-labels", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--positive-only", action="store_true")
    parser.add_argument("--eval-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-manifest", help="Reuse a split_manifest.json instead of sampling.")
    parser.add_argument("--split-mode", choices=["sequential", "shuffle"], default="sequential")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-images", type=int, default=8)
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
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--eval-strategy", choices=["no", "steps", "epoch"], default="epoch")
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--optim", default="adamw_8bit")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    return parser.parse_args()


class DetectionUnslothDataset(torch.utils.data.Dataset):
    def __init__(self, agent: DataAgent, rows: list[CatalogRow], max_images: int, reasoning_targets: dict[str, dict[str, Any]] | None = None):
        self.agent = agent
        self.rows = rows
        self.max_images = max_images
        self.reasoning_targets = reasoning_targets or {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        case = self.agent.load_case(row, include_arrays=False)
        case["history"] = []
        payload = build_llm_case_package(case, include_label=False, include_features=False, include_docs=False)
        image_inputs = payload.pop("_image_inputs", [])[: self.max_images]
        images = [item["_pil_image"] for item in image_inputs if isinstance(item.get("_pil_image"), Image.Image)]
        user_text = build_detection_user_text(payload)
        content = [{"type": "text", "text": user_text}]
        content.extend({"type": "image", "image": image} for image in images)
        target = wrap_reasoning_target("detection", label_to_detection_target(case), self.reasoning_targets.get(row_key("detection", row)))
        return {
            "messages": [
                {"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": json.dumps(target, ensure_ascii=False)}]},
            ]
        }


def load_rows(catalog_path: str, positive_only: bool, max_samples: int, seed: int, split_mode: str) -> list[CatalogRow]:
    rows: list[CatalogRow] = []
    for line in Path(catalog_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        if not training_time(raw["time_key"], interval_hours=12):
            continue
        paths = {k: raw[k] for k in ["image", "gph", "sst", "label", "image_doc", "gph_doc", "sst_doc"]}
        label = load_label(paths["label"])
        if positive_only and int(label.get("tc_count", 0)) <= 0:
            continue
        rows.append(CatalogRow(time_key=raw["time_key"], basin=raw["basin"], paths=paths))
    if split_mode == "shuffle":
        rng = random.Random(seed)
        rng.shuffle(rows)
    return rows[:max_samples] if max_samples > 0 else rows


def build_detection_user_text(payload: dict[str, Any]) -> str:
    return (
        DETECTION_PROMPT
        + "\nUse the attached images as primary multimodal inputs. "
        + "The JSON payload lists image IDs, modalities, units, and GPH levels; raw paths are provenance only and must not appear in the output.\n\n"
        + json.dumps(sanitize_model_payload(payload), ensure_ascii=False)
    )


def label_to_detection_target(case: dict[str, Any]) -> dict[str, Any]:
    label = case.get("label", {})
    detections = []
    for idx, pos in enumerate(label.get("tc_positions", [])):
        winds = label.get("tc_msw", [])
        vmax = to_float(winds[idx]) if idx < len(winds) else None
        detections.append(
            {
                "storm_id": f"{case['basin']}-{idx + 1:03d}",
                "center_lat": float(pos[0]),
                "center_lon": float(pos[1]),
                "confidence": 0.95,
            }
        )
    return {"basin": case["basin"], "tc_count": len(detections), "detections": detections}


def wrap_reasoning_target(stage: str, results: dict[str, Any], teacher_target: dict[str, Any] | None = None) -> dict[str, Any]:
    if teacher_target and isinstance(teacher_target.get("reasoning"), dict):
        return {"reasoning": teacher_target["reasoning"], "results": results}
    if stage == "detection":
        reasoning = {
            "input_analysis": "The satellite image, SST field, and multi-level GPH maps are analyzed together to identify organized convection, warm-water support, and disturbance-scale height structure.",
            "candidate_region_analysis": "Candidate regions are retained when cloud organization, local SST support, and GPH disturbance signals overlap, while false-alarm regions are rejected when those modalities are not physically consistent.",
            "physical_decision": "The final detection result follows the supervised numeric target while explaining whether the retained centers satisfy tropical-cyclone physical constraints and whether no-storm cases fail those constraints.",
        }
    else:
        reasoning = {}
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
            key = f"{row.get('stage') or stage}:{row.get('basin')}:{row.get('time_key')}"
            targets[key] = target
    return targets


def row_key(stage: str, row: CatalogRow) -> str:
    return f"{stage}:{row.basin}:{row.time_key}"


def load_label(path: str) -> dict[str, Any]:
    raw = np.load(path, allow_pickle=True).item()
    return {
        "tc_count": int(raw.get("tc_count", 0) or 0),
        "tc_positions": [list(x) for x in raw.get("tc_positions", [])],
        "tc_sids": list(raw.get("tc_sids", [])),
        "tc_msw": list(raw.get("tc_msw", [])),
    }


def to_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except Exception:
        return None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_training_manifest(args: argparse.Namespace, rows: list[CatalogRow], train_rows: list[CatalogRow], eval_rows: list[CatalogRow]) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "backend": "unsloth",
        "model_path": args.model_path,
        "catalog": args.catalog,
        "output_dir": args.output_dir,
        "total_samples": len(rows),
        "train_samples": len(train_rows),
        "eval_samples": len(eval_rows),
        "eval_fraction": args.eval_fraction,
        "seed": args.seed,
        "data_seed": args.seed,
        "split_mode": args.split_mode,
        "positive_only": args.positive_only,
        "max_images": args.max_images,
        "max_seq_length": args.max_seq_length,
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": args.target_modules,
            "load_in_4bit": args.load_in_4bit,
            "finetune_vision_layers": args.finetune_vision_layers,
            "finetune_language_layers": args.finetune_language_layers,
            "finetune_attention_modules": args.finetune_attention_modules,
            "finetune_mlp_modules": args.finetune_mlp_modules,
        },
        "train_first": row_id(train_rows[0]) if train_rows else None,
        "train_last": row_id(train_rows[-1]) if train_rows else None,
        "eval_first": row_id(eval_rows[0]) if eval_rows else None,
        "eval_last": row_id(eval_rows[-1]) if eval_rows else None,
    }
    (out / "training_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def row_id(row: CatalogRow) -> dict[str, str]:
    return {"time_key": row.time_key, "basin": row.basin}


if __name__ == "__main__":
    main()
