"""Local Qwen multimodal inference with deterministic JSON generation."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from .llm_client import parse_json_content


DEFAULT_MODEL_PATH = str(Path(__file__).resolve().parents[1] / "models" / "Qwen3.5-9B")


class LocalQwenVLClient:
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        self.model_path = model_path
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()

    def chat_json(self, system: str, payload: dict[str, Any], image_inputs: list[dict[str, Any]]) -> dict[str, Any]:
        text_payload = {k: v for k, v in payload.items() if k != "_image_inputs"}
        text = json.dumps(text_payload, ensure_ascii=False)
        images = [item["_pil_image"] for item in image_inputs if isinstance(item.get("_pil_image"), Image.Image)]
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Use the attached images as primary multimodal inputs. "
                    "The JSON payload lists image IDs, modalities, units, and GPH levels; raw paths are provenance only and must not appear in the output.\n\n"
                    + text
                ),
            }
        ]
        content.extend({"type": "image", "image": image} for image in images)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]
        try:
            prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=os.getenv("TC_VL_ENABLE_THINKING", "0") == "1",
            )
        except TypeError:
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=images, return_tensors="pt").to(self.model.device)
        max_tokens = int(os.getenv("TC_VL_MAX_NEW_TOKENS", "1024"))
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        generated = out[:, inputs["input_ids"].shape[-1] :]
        content_text = self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        return parse_json_content(content_text)


@lru_cache(maxsize=1)
def get_local_vl_client() -> LocalQwenVLClient:
    return LocalQwenVLClient(os.getenv("TC_VL_MODEL_PATH", DEFAULT_MODEL_PATH))
