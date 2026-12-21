"""OpenAI-compatible and local multimodal inference helpers."""

from __future__ import annotations

import base64
from copy import deepcopy
from io import BytesIO
import json
import mimetypes
import os
import re
from typing import Any
from urllib.parse import urlparse

import requests
from PIL import Image


class LLMClient:
    def __init__(self, task: str, mode: str | None = None):
        self.task = task
        self.mode = mode or os.getenv("TC_AGENT_LLM_MODE", "openai").lower()
        self.base_url = os.getenv(f"TC_{task.upper()}_BASE_URL") or os.getenv("TC_LLM_BASE_URL", "http://127.0.0.1:8000/v1")
        self.api_key = os.getenv("TC_LLM_API_KEY", "EMPTY")
        self.model = os.getenv("TC_LLM_MODEL", "qwen3.5-9b")
        self.timeout = float(os.getenv("TC_LLM_TIMEOUT", "120"))

    def chat_json(self, system: str, payload: dict[str, Any]) -> dict[str, Any]:
        text_payload, image_inputs = prepare_multimodal_payload(payload)
        if self.mode == "local_vl":
            from .vl_client import get_local_vl_client

            return get_local_vl_client().chat_json(system, text_payload, image_inputs)

        url = self.base_url.rstrip("/") + "/chat/completions"
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": build_user_content(text_payload, image_inputs)},
            ],
            "temperature": float(os.getenv(f"TC_{self.task.upper()}_TEMPERATURE", "0")),
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        with requests.Session() as session:
            if is_local_url(url):
                session.trust_env = False
            try:
                response = session.post(url, headers=headers, json=body, timeout=self.timeout)
                response.raise_for_status()
            except requests.RequestException as exc:
                raise RuntimeError(f"{self.task} model request failed: {exc}") from exc
        try:
            content = response.json()["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise TypeError("Expected text content")
            result = parse_json_content(content)
            if not isinstance(result, dict):
                raise TypeError("Expected a JSON object")
            return result
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {self.task} model response: {exc}") from exc


def parse_json_content(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        obj = extract_first_json_object(text)
        if obj is None:
            raise
        return obj


def is_local_url(url: str) -> bool:
    host = urlparse(url).hostname
    return host in {"127.0.0.1", "localhost", "::1"}


def extract_first_json_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def prepare_multimodal_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    text_payload = deepcopy(payload)
    image_inputs = text_payload.pop("_image_inputs", [])
    return sanitize_model_payload(strip_ground_truth_fields(text_payload)), sanitize_image_inputs(image_inputs)


MODEL_PRIVATE_KEYS = {
    "time",
    "time_key",
    "valid_time",
    "analysis_time",
    "date",
    "datetime",
    "timestamp",
    "sid_hint",
    "sid",
    "tc_sids",
    "original_sid",
    "raw_paths",
    "source_path",
    "source_paths",
    "data_time_key",
}


def sanitize_model_payload(value: Any) -> Any:
    """Remove temporal and storm-identity metadata before any LLM call."""
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            normalized_key = key.lower()
            if normalized_key in MODEL_PRIVATE_KEYS:
                continue
            if normalized_key == "storm_id":
                if isinstance(item, str) and re.fullmatch(r"[A-Za-z]{2}-\d{3}", item):
                    cleaned[key] = item
                continue
            cleaned[key] = sanitize_model_payload(item)
        return cleaned
    if isinstance(value, list):
        return [sanitize_model_payload(item) for item in value]
    return value


def sanitize_image_inputs(image_inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for index, item in enumerate(image_inputs, start=1):
        image = dict(item)
        image.pop("path", None)
        image["label"] = f"multimodal input {index}: {image.get('modality', 'image')}"
        cleaned.append(image)
    return cleaned


def strip_ground_truth_fields(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            if is_ground_truth_label(key, item):
                continue
            cleaned[key] = strip_ground_truth_fields(item)
        return cleaned
    if isinstance(value, list):
        return [strip_ground_truth_fields(item) for item in value]
    return value


def is_ground_truth_label(key: str, value: Any) -> bool:
    if key != "label" or not isinstance(value, dict):
        return False
    return any(field in value for field in ("tc_positions", "tc_msw", "tc_sids", "tc_count"))


def build_user_content(payload: dict[str, Any], image_inputs: list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    text = json.dumps(payload, ensure_ascii=False)
    if not image_inputs:
        return text
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Use the attached images as primary multimodal inputs. "
                "The JSON payload lists image IDs, modalities, units, GPH levels, and relative historical observations. "
                "Absolute valid times and storm identities are intentionally withheld.\n\n"
                + text
            ),
        }
    ]
    for item in image_inputs:
        content.append({"type": "image_url", "image_url": {"url": image_to_data_url(item)}})
    return content


def image_to_data_url(item: dict[str, Any]) -> str:
    image = item.get("_pil_image")
    if isinstance(image, Image.Image):
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    path = item["path"]
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{encoded}"
