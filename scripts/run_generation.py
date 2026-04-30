#!/usr/bin/env python3
import argparse
import csv
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import requests


DEFAULT_MODELS = ["gemini", "grok", "gpt", "doubao", "ernie", "kimi", "deepseek", "qwen"]


@dataclass
class ModelConfig:
    kind: str
    api_key_envs: List[str]
    model_env: str
    default_model: str
    base_url_env: Optional[str] = None
    default_base_url: Optional[str] = None


MODEL_CONFIGS: Dict[str, ModelConfig] = {
    "gemini": ModelConfig(
        kind="gemini",
        api_key_envs=["GEMINI_API_KEY"],
        model_env="GEMINI_MODEL",
        default_model="gemini-2.5-pro",
    ),
    "grok": ModelConfig(
        kind="openai",
        api_key_envs=["XAI_API_KEY", "GROK_API_KEY"],
        model_env="GROK_MODEL",
        default_model="grok-4",
        base_url_env="GROK_BASE_URL",
        default_base_url="https://api.x.ai/v1/chat/completions",
    ),
    "gpt": ModelConfig(
        kind="openai",
        api_key_envs=["OPENAI_API_KEY"],
        model_env="GPT_MODEL",
        default_model="gpt-5",
        base_url_env="OPENAI_BASE_URL",
        default_base_url="https://api.openai.com/v1/chat/completions",
    ),
    "doubao": ModelConfig(
        kind="openai",
        api_key_envs=["DOUBAO_API_KEY", "ARK_API_KEY", "VOLCENGINE_API_KEY"],
        model_env="DOUBAO_MODEL",
        default_model="",
        base_url_env="DOUBAO_BASE_URL",
        default_base_url="https://ark.cn-beijing.volces.com/api/v3/chat/completions",
    ),
    "ernie": ModelConfig(
        kind="openai",
        api_key_envs=["ERNIE_API_KEY", "BAIDU_API_KEY", "QIANFAN_API_KEY"],
        model_env="ERNIE_MODEL",
        default_model="",
        base_url_env="ERNIE_BASE_URL",
        default_base_url="",
    ),
    "kimi": ModelConfig(
        kind="openai",
        api_key_envs=["KIMI_API_KEY", "MOONSHOT_API_KEY"],
        model_env="KIMI_MODEL",
        default_model="kimi-k2",
        base_url_env="KIMI_BASE_URL",
        default_base_url="https://api.moonshot.cn/v1/chat/completions",
    ),
    "deepseek": ModelConfig(
        kind="openai",
        api_key_envs=["DEEPSEEK_API_KEY"],
        model_env="DEEPSEEK_MODEL",
        default_model="deepseek-chat",
        base_url_env="DEEPSEEK_BASE_URL",
        default_base_url="https://api.deepseek.com/v1/chat/completions",
    ),
    "qwen": ModelConfig(
        kind="openai",
        api_key_envs=["QWEN_API_KEY", "DASHSCOPE_API_KEY"],
        model_env="QWEN_MODEL",
        default_model="qwen-plus",
        base_url_env="QWEN_BASE_URL",
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
    ),
}


def get_first_env(names: List[str]) -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return ""


def read_prompts(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "Prompt" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a column named 'Prompt'.")
        prompts = []
        for row in reader:
            prompt = (row.get("Prompt") or "").strip()
            if prompt:
                prompts.append(prompt)
    if not prompts:
        raise ValueError(f"No prompts found in {path}.")
    return prompts


def read_existing_output(path: str, prompts: List[str], models: List[str], overwrite: bool) -> List[Dict[str, str]]:
    if overwrite or not os.path.exists(path):
        return [{model: "" for model in models} for _ in prompts]

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if len(rows) != len(prompts):
        raise ValueError(
            f"Existing output has {len(rows)} rows, but dataset has {len(prompts)} prompts. "
            "Use --overwrite or a new --out path."
        )

    normalized_rows = []
    for row in rows:
        normalized_rows.append({model: (row.get(model) or "") for model in models})
    return normalized_rows


def write_output(path: str, rows: List[Dict[str, str]], models: List[str]) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=models)
        writer.writeheader()
        for row in rows:
            writer.writerow({model: row.get(model, "") for model in models})
    os.replace(tmp_path, path)


def read_text_file(path: Optional[str]) -> str:
    if not path:
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def request_json(url: str, headers: Dict[str, str], payload: Dict, timeout: int, retries: int) -> Dict:
    last_error = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:800]}")
            if not resp.ok:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:1200]}")
            return resp.json()
        except Exception as exc:
            last_error = exc
            if attempt >= retries:
                break
            wait = min(60.0, (2 ** attempt) + random.random())
            print(f"[retry] {type(exc).__name__}: {exc}. sleep={wait:.1f}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(str(last_error))


def openai_token_field(model: str) -> str:
    lower = model.lower()
    if lower.startswith(("gpt-5", "o1", "o3", "o4")):
        return "max_completion_tokens"
    return "max_tokens"


def extract_openai_text(data: Dict) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(parts).strip()
    if isinstance(choice.get("text"), str):
        return choice["text"].strip()
    return ""


def call_openai_compatible(name: str, cfg: ModelConfig, prompt: str, args) -> str:
    api_key = get_first_env(cfg.api_key_envs)
    model = os.getenv(cfg.model_env, cfg.default_model)
    base_url = os.getenv(cfg.base_url_env or "", cfg.default_base_url or "")

    if not api_key:
        raise RuntimeError(f"Missing API key for {name}. Set one of: {', '.join(cfg.api_key_envs)}")
    if not model:
        raise RuntimeError(f"Missing model name for {name}. Set {cfg.model_env}.")
    if not base_url:
        raise RuntimeError(f"Missing base URL for {name}. Set {cfg.base_url_env}.")

    messages = []
    if args.system_prompt:
        messages.append({"role": "system", "content": args.system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
    }
    if args.temperature is not None:
        payload["temperature"] = args.temperature
    if args.max_tokens:
        payload[openai_token_field(model)] = args.max_tokens

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    data = request_json(base_url, headers, payload, args.timeout, args.retries)
    text = extract_openai_text(data)
    if not text:
        raise RuntimeError(f"{name} returned an empty response: {json.dumps(data, ensure_ascii=False)[:1200]}")
    return text


def extract_gemini_text(data: Dict) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    content = (candidates[0].get("content") or {}).get("parts") or []
    texts = []
    for part in content:
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            texts.append(part["text"])
    return "\n".join(texts).strip()


def call_gemini(name: str, cfg: ModelConfig, prompt: str, args) -> str:
    api_key = get_first_env(cfg.api_key_envs)
    model = os.getenv(cfg.model_env, cfg.default_model)
    if not api_key:
        raise RuntimeError(f"Missing API key for {name}. Set one of: {', '.join(cfg.api_key_envs)}")
    if not model:
        raise RuntimeError(f"Missing model name for {name}. Set {cfg.model_env}.")

    full_prompt = prompt if not args.system_prompt else f"{args.system_prompt}\n\n{prompt}"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": full_prompt}]}],
        "generationConfig": {},
    }
    if args.temperature is not None:
        payload["generationConfig"]["temperature"] = args.temperature
    if args.max_tokens:
        payload["generationConfig"]["maxOutputTokens"] = args.max_tokens

    headers = {"Content-Type": "application/json"}
    data = request_json(url, headers, payload, args.timeout, args.retries)
    text = extract_gemini_text(data)
    if not text:
        raise RuntimeError(f"{name} returned an empty response: {json.dumps(data, ensure_ascii=False)[:1200]}")
    return text


def call_model(name: str, prompt: str, args) -> str:
    cfg = MODEL_CONFIGS[name]
    if args.dry_run:
        return f"[DRY RUN] {name}: {prompt[:80]}"
    if cfg.kind == "gemini":
        return call_gemini(name, cfg, prompt, args)
    if cfg.kind == "openai":
        return call_openai_compatible(name, cfg, prompt, args)
    raise ValueError(f"Unsupported provider kind: {cfg.kind}")


def parse_models(value: str) -> List[str]:
    if value.strip().lower() == "all":
        return DEFAULT_MODELS[:]
    models = [x.strip().lower() for x in value.split(",") if x.strip()]
    unknown = [x for x in models if x not in MODEL_CONFIGS]
    if unknown:
        raise ValueError(f"Unknown model aliases: {unknown}. Available: {list(MODEL_CONFIGS)}")
    return models


def available_models(models: List[str], skip_missing_keys: bool) -> List[str]:
    if not skip_missing_keys:
        return models
    kept = []
    for name in models:
        cfg = MODEL_CONFIGS[name]
        api_key = get_first_env(cfg.api_key_envs)
        model = os.getenv(cfg.model_env, cfg.default_model)
        base_url = os.getenv(cfg.base_url_env or "", cfg.default_base_url or "")
        if not api_key:
            print(f"[skip] {name}: missing API key env {cfg.api_key_envs}", file=sys.stderr)
            continue
        if not model:
            print(f"[skip] {name}: missing model env {cfg.model_env}", file=sys.stderr)
            continue
        if cfg.kind == "openai" and not base_url:
            print(f"[skip] {name}: missing base url env {cfg.base_url_env}", file=sys.stderr)
            continue
        kept.append(name)
    return kept


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset.csv")
    parser.add_argument("--out", default="responses.csv")
    parser.add_argument("--models", default="all", help="Comma-separated aliases, e.g. gpt,gemini,deepseek; or all.")
    parser.add_argument("--system-prompt-file", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--start", type=int, default=0, help="Start row index, inclusive, 0-based.")
    parser.add_argument("--end", type=int, default=None, help="End row index, exclusive, 0-based.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-skip-missing-keys", action="store_true")
    parser.add_argument("--write-errors", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    args.system_prompt = read_text_file(args.system_prompt_file)
    models = parse_models(args.models)
    models = available_models(models, skip_missing_keys=not args.no_skip_missing_keys)
    if not models:
        raise RuntimeError("No runnable models left. Set API keys or use --no-skip-missing-keys to fail explicitly.")

    prompts = read_prompts(args.dataset)
    rows = read_existing_output(args.out, prompts, models, args.overwrite)

    end = args.end if args.end is not None else len(prompts)
    start = max(0, args.start)
    end = min(end, len(prompts))
    if start >= end:
        raise ValueError(f"Invalid range: start={start}, end={end}, dataset size={len(prompts)}")

    print(f"[info] dataset={args.dataset}, rows={len(prompts)}, out={args.out}")
    print(f"[info] models={models}, range=[{start}, {end})")

    write_output(args.out, rows, models)

    for i in range(start, end):
        prompt = prompts[i]
        for model in models:
            if rows[i].get(model, "").strip() and not args.overwrite:
                print(f"[skip] row={i} model={model} already exists")
                continue

            print(f"[run] row={i} model={model}")
            try:
                response = call_model(model, prompt, args)
                rows[i][model] = response
                write_output(args.out, rows, models)
                print(f"[ok] row={i} model={model} chars={len(response)}")
            except Exception as exc:
                print(f"[error] row={i} model={model}: {type(exc).__name__}: {exc}", file=sys.stderr)
                if args.write_errors:
                    rows[i][model] = f"[ERROR] {type(exc).__name__}: {exc}"
                    write_output(args.out, rows, models)

            if args.sleep > 0:
                time.sleep(args.sleep)

    print(f"[done] saved to {args.out}")


if __name__ == "__main__":
    main()
