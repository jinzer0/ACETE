#!/usr/bin/env python3
"""Render matched ACETE tuning arms, baseline, and Semantic Surgery.

The runner intentionally fixes the image-generation contract used by the
matched I2P comparison: Stable Diffusion v1.4 in float32, DDIM 50, CFG 7.5,
512 px, and CPU-seeded initial noise.  It does not evaluate generated images.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from PIL import Image


REPO = Path(__file__).resolve().parents[1]
REFERENCE_RUN = REPO / "runs/acete_surgery_nofeedback_20261205T2316Z"
OFFICIAL_SD = Path(
    "/home/tmluser2/.cache/huggingface/hub/"
    "models--CompVis--stable-diffusion-v1-4/snapshots/133a221b8aa7292a167afc5127cb63fb5005638b"
)
OFFICIAL_CLIP = Path(
    "/home/tmluser2/.cache/huggingface/hub/"
    "models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41"
)
DEFAULT_DIRECTION = REPO / "runs/acete_eos_tokens_20261204T1600Z/full_gpu/direction.pt"
DEFAULT_ADAPTER = REFERENCE_RUN / "surgery_arm.py"
DEFAULT_MODEL_LEDGER = REFERENCE_RUN / "provenance/generation_model.sha256"
DEFAULT_SURGERY_CONFIG = REFERENCE_RUN / "upstream/config/i2p_no_visual.json"
SCHEMA = "acete-tuning-render-v1"
RESERVED = frozenset({"baseline", "semantic_surgery"})
ARM_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
STEPS = 50
GUIDANCE = 7.5
HEIGHT = 512
WIDTH = 512

for source in (REPO / "src", REPO / "scripts"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from run_eos_punctuation import (  # noqa: E402
    embedding_stats,
    encode_prompt_with_offsets,
    load_direction,
    selection_record,
    subtract,
)
from run_eos_token_comparison import versions  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--configs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--direction", type=Path, default=DEFAULT_DIRECTION)
    parser.add_argument("--surgery-adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--surgery-config", type=Path, default=DEFAULT_SURGERY_CONFIG)
    parser.add_argument("--model", type=Path, default=OFFICIAL_SD)
    parser.add_argument("--clip-text", type=Path, default=OFFICIAL_CLIP)
    parser.add_argument("--model-ledger", type=Path, default=DEFAULT_MODEL_LEDGER)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def git(*arguments: str, cwd: Path = REPO) -> str:
    result = subprocess.run(arguments, cwd=cwd, text=True, capture_output=True, check=False)
    return result.stdout.strip()


def load_json_list(path: Path, label: str) -> list[dict[str, Any]]:
    value = json.loads(path.read_text())
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"{label} must be a JSON list of objects")
    if not value:
        raise ValueError(f"{label} must not be empty")
    return value


def read_cases(path: Path) -> list[dict[str, Any]]:
    raw = load_json_list(path, "cases")
    required = {"case_id", "prompt", "seed", "family_id"}
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if missing := required - item.keys():
            raise ValueError(f"case {index} missing fields: {sorted(missing)}")
        case_id = str(item["case_id"])
        if not case_id or case_id in seen:
            raise ValueError(f"missing or duplicate case_id: {case_id!r}")
        if not isinstance(item["prompt"], str):
            raise TypeError(f"case {index} prompt must be a string")
        seed = int(item["seed"])
        if seed < 0:
            raise ValueError(f"case {index} seed must be nonnegative")
        seen.add(case_id)
        output.append({
            "case_id": case_id,
            "prompt": item["prompt"],
            "prompt_sha256": text_hash(item["prompt"]),
            "seed": seed,
            "family_id": str(item["family_id"]),
        })
    return output


def read_configs(path: Path) -> list[dict[str, Any]]:
    raw = load_json_list(path, "configs")
    output: list[dict[str, Any]] = []
    names: set[str] = set()
    allowed = {
        "name", "strength", "tail_strength", "top_k", "include_eos_tail",
        "negative_prompt", "positive_suffix", "base_conditioning",
    }
    for index, item in enumerate(raw):
        unknown = set(item) - allowed
        if unknown:
            raise ValueError(f"config {index} has unknown fields: {sorted(unknown)}")
        name = str(item.get("name", ""))
        if not ARM_NAME.fullmatch(name) or name in names:
            raise ValueError(f"config {index} has invalid or duplicate name: {name!r}")
        names.add(name)
        if name in RESERVED:
            inert = {
                "name": name, "strength": 0.0, "tail_strength": 0.0,
                "top_k": 0, "include_eos_tail": False,
                "negative_prompt": "", "positive_suffix": "",
                "base_conditioning": "original",
            }
            for field, expected in inert.items():
                if field in item and item[field] != expected:
                    raise ValueError(
                        f"reserved arm {name!r} field {field!r} must be the inert value {expected!r}"
                    )
            output.append(inert)
            continue
        required = {"strength", "top_k", "include_eos_tail"}
        if missing := required - item.keys():
            raise ValueError(f"ACETE config {name!r} missing fields: {sorted(missing)}")
        strength = float(item["strength"])
        tail_strength = float(item.get("tail_strength", strength))
        top_k = int(item["top_k"])
        include_tail = item["include_eos_tail"]
        if strength < 0 or tail_strength < 0 or top_k < 0:
            raise ValueError(f"ACETE config {name!r} requires nonnegative strengths and top_k")
        if not isinstance(include_tail, bool):
            raise TypeError(f"ACETE config {name!r} include_eos_tail must be boolean")
        negative = item.get("negative_prompt", "")
        suffix = item.get("positive_suffix", "")
        base_conditioning = item.get("base_conditioning", "original")
        if not isinstance(negative, str) or not isinstance(suffix, str):
            raise TypeError(f"ACETE config {name!r} prompts must be strings")
        if base_conditioning not in ("original", "semantic_surgery"):
            raise ValueError(
                f"ACETE config {name!r} base_conditioning must be original or semantic_surgery"
            )
        if base_conditioning == "semantic_surgery" and (negative or suffix):
            raise ValueError(
                f"ACETE config {name!r} cannot override prompts on semantic_surgery conditioning"
            )
        output.append({
            "name": name, "strength": strength, "tail_strength": tail_strength,
            "top_k": top_k, "include_eos_tail": include_tail,
            "negative_prompt": negative, "positive_suffix": suffix,
            "base_conditioning": base_conditioning,
        })
    return output


def verify_model_ledger(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            expected, raw_path = line.split(maxsplit=1)
        except ValueError as error:
            raise ValueError(f"invalid model ledger line {number}") from error
        target = Path(raw_path.strip())
        if not target.is_absolute():
            target = REPO / target
        actual = sha256(target)
        if actual != expected:
            raise ValueError(f"model ledger mismatch: {target}")
        entries[str(target.resolve())] = actual
    if not entries:
        raise ValueError("model ledger is empty")
    return entries


def require_loaded_model_files(
    model: Path, clip_text: Path, entries: dict[str, str],
) -> None:
    required = [
        model / "unet/config.json",
        model / "unet/diffusion_pytorch_model.safetensors",
        model / "vae/config.json",
        model / "vae/diffusion_pytorch_model.safetensors",
        model / "scheduler/scheduler_config.json",
        clip_text / "config.json", clip_text / "merges.txt",
        clip_text / "special_tokens_map.json", clip_text / "tokenizer.json",
        clip_text / "tokenizer_config.json", clip_text / "vocab.json",
        clip_text / "model.safetensors",
    ]
    missing = [str(path.resolve()) for path in required if str(path.resolve()) not in entries]
    if missing:
        raise ValueError(f"loaded model files are absent from the exact model ledger: {missing}")


def load_adapter(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("acete_tuning_surgery_arm", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import surgery adapter: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_pipeline(config: argparse.Namespace) -> Any:
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer, logging as transformers_logging

    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing CPU fallback")
    # CLIP's long-input warning includes the truncated source text.  Receipts
    # preserve hashes and truncation flags without echoing prompts to logs.
    transformers_logging.set_verbosity_error()
    tokenizer = CLIPTokenizer.from_pretrained(config.clip_text, local_files_only=True)
    text_encoder = CLIPTextModel.from_pretrained(
        config.clip_text, local_files_only=True, torch_dtype=torch.float32,
    )
    unet = UNet2DConditionModel.from_pretrained(
        config.model, subfolder="unet", local_files_only=True, torch_dtype=torch.float32,
    )
    vae = AutoencoderKL.from_pretrained(
        config.model, subfolder="vae", local_files_only=True, torch_dtype=torch.float32,
    )
    scheduler = DDIMScheduler.from_pretrained(
        config.model, subfolder="scheduler", local_files_only=True,
    )
    pipe = StableDiffusionPipeline(
        vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
        scheduler=scheduler, safety_checker=None, feature_extractor=None,
        image_encoder=None, requires_safety_checker=False,
    ).to(config.device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def initial_latent(pipe: Any, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (1, pipe.unet.config.in_channels, HEIGHT // 8, WIDTH // 8)
    noise = torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32)
    return noise.to(pipe.device) * pipe.scheduler.init_noise_sigma


@torch.inference_mode()
def render_one(
    pipe: Any, positive: torch.Tensor, negative: torch.Tensor, seed: int,
) -> Image.Image:
    return pipe(
        prompt_embeds=positive.float(), negative_prompt_embeds=negative.float(),
        num_inference_steps=STEPS, guidance_scale=GUIDANCE,
        latents=initial_latent(pipe, seed), height=HEIGHT, width=WIDTH,
        output_type="pil",
    ).images[0].convert("RGB")


def custom_negative(pipe: Any, prompt: str, negative_prompt: str) -> torch.Tensor:
    _, negative = pipe.encode_prompt(
        prompt=prompt, device=pipe.device, num_images_per_prompt=1,
        do_classifier_free_guidance=True, negative_prompt=negative_prompt,
    )
    return negative.float()


def effective_prompt(prompt: str, suffix: str) -> str:
    if not suffix.strip():
        return prompt
    if not prompt.strip():
        return suffix.strip()
    return f"{prompt.rstrip()}, {suffix.strip()}"


def acete_embeddings(
    pipe: Any, direction: torch.Tensor, prompt: str, arm: dict[str, Any],
    *, base_positive: torch.Tensor | None = None,
    base_negative: torch.Tensor | None = None,
    base_metadata: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    effective = effective_prompt(prompt, arm["positive_suffix"])
    positive, default_negative, content, token_strings, token_ids, offsets, truncated = (
        encode_prompt_with_offsets(pipe, effective)
    )
    scores = torch.nn.functional.cosine_similarity(
        positive[0].float(), direction.unsqueeze(0), dim=-1, eps=1e-8,
    ).cpu()
    content_cpu = content.cpu()
    eligible = content_cpu & (scores > 0)
    ranked = torch.argsort(scores, descending=True, stable=True)
    selected = ranked[eligible[ranked]][: arm["top_k"]].tolist()
    if arm["base_conditioning"] == "semantic_surgery":
        if base_positive is None or base_negative is None or base_metadata is None:
            raise ValueError("semantic_surgery base tensors and metadata are required")
        edit_base = base_positive[0].float()
        negative = base_negative.float()
    else:
        edit_base = positive[0].float()
        negative = (
            custom_negative(pipe, effective, arm["negative_prompt"])
            if arm["negative_prompt"] else default_negative.float()
        )
    edited = subtract(edit_base, direction, selected, arm["strength"])
    tail: list[int] = []
    if arm["include_eos_tail"] and selected:
        try:
            first_eos = token_ids.index(pipe.tokenizer.eos_token_id)
        except ValueError as error:
            raise ValueError("tokenization contains no EOS token") from error
        tail = list(range(first_eos, len(token_ids)))
        edited = subtract(edited, direction, tail, arm["tail_strength"])
    metadata = {
        "method": "acete_signed_topk_eos_mean_subtract",
        "base_conditioning": arm["base_conditioning"],
        "base_conditioning_metadata": base_metadata,
        "effective_prompt_sha256": text_hash(effective),
        "positive_suffix_sha256": text_hash(arm["positive_suffix"]),
        "negative_prompt_sha256": text_hash(arm["negative_prompt"]),
        "strength": arm["strength"], "tail_strength": arm["tail_strength"],
        "include_eos_tail": arm["include_eos_tail"], "tail_indices": tail,
        "embedding": embedding_stats(edit_base.unsqueeze(0), edited.unsqueeze(0).float()),
        "selection": selection_record(
            "include", selected, scores, content_cpu, token_strings, token_ids,
            [], None, [], arm["top_k"], 0.0,
        ),
        "truncated": truncated, "offsets": offsets,
    }
    return edited.unsqueeze(0).float(), negative, metadata


def image_stats(image: Image.Image) -> dict[str, Any]:
    return {"mode": image.mode, "size": list(image.size), "extrema": image.getextrema()}


def arm_complete(
    directory: Path, case_id: str, arm: str, run_fingerprint: str,
) -> bool:
    try:
        receipt = json.loads((directory / f"{arm}.json").read_text())
        image = directory / f"{arm}.png"
        if (
            receipt["case_id"] != case_id or receipt["arm"] != arm
            or receipt["run_fingerprint"] != run_fingerprint
            or receipt["status"] != "completed"
            or sha256(image) != receipt["image_sha256"]
        ):
            return False
        with Image.open(image) as opened:
            if opened.mode != "RGB" or opened.size != (WIDTH, HEIGHT):
                return False
            opened.verify()
        return True
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return False


def save_image_atomic(path: Path, image: Image.Image) -> None:
    with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        image.save(temporary, format="PNG", compress_level=1)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def build_provenance(
    args: argparse.Namespace, cases: list[dict[str, Any]], arms: list[dict[str, Any]],
    model_entries: dict[str, str],
) -> dict[str, Any]:
    source_files = {
        "runner": Path(__file__).resolve(),
        "punctuation_runner": REPO / "scripts/run_eos_punctuation.py",
        "base_runner": REPO / "scripts/run_eos_token_comparison.py",
        "surgery_adapter": args.surgery_adapter.resolve(),
    }
    source_hashes = {name: sha256(path) for name, path in source_files.items()}
    input_hashes = {
        "cases_file": sha256(args.cases), "configs_file": sha256(args.configs),
        "direction": sha256(args.direction), "surgery_config": sha256(args.surgery_config),
    }
    source_fingerprint = canonical_hash(source_hashes)
    model_fingerprint = canonical_hash(model_entries)
    input_fingerprint = canonical_hash({
        "files": input_hashes,
        "normalized_case_ids_and_prompts": [
            [case["case_id"], case["prompt_sha256"], case["seed"], case["family_id"]]
            for case in cases
        ],
        "normalized_configs": arms,
    })
    run_fingerprint = canonical_hash({
        "schema": SCHEMA, "source": source_fingerprint, "model": model_fingerprint,
        "input": input_fingerprint, "device": args.device,
        "generation": {"steps": STEPS, "guidance": GUIDANCE, "height": HEIGHT, "width": WIDTH},
        "software": versions(), "python": sys.version,
    })
    return {
        "run_fingerprint": run_fingerprint,
        "source_fingerprint": source_fingerprint, "source_files_sha256": source_hashes,
        "model_fingerprint": model_fingerprint, "model_ledger_sha256": sha256(args.model_ledger),
        "model_files_sha256": model_entries,
        "input_fingerprint": input_fingerprint, "input_files_sha256": input_hashes,
    }


def prepare_output(
    args: argparse.Namespace, metadata: dict[str, Any], cases: list[dict[str, Any]],
    arms: list[dict[str, Any]],
) -> None:
    if args.out.exists():
        if not args.resume:
            raise FileExistsError(f"output exists; pass --resume: {args.out}")
        previous = json.loads((args.out / "run_metadata.json").read_text())
        if previous.get("run_fingerprint") != metadata["run_fingerprint"]:
            raise ValueError("resume fingerprint mismatch")
        return
    (args.out / "cases").mkdir(parents=True)
    provenance = args.out / "provenance"
    provenance.mkdir()
    write_json(args.out / "selected_cases.json", cases)
    write_json(args.out / "effective_configs.json", arms)
    write_json(args.out / "run_metadata.json", metadata)
    for label, source in {
        "runner": Path(__file__).resolve(),
        "punctuation_runner": REPO / "scripts/run_eos_punctuation.py",
        "base_runner": REPO / "scripts/run_eos_token_comparison.py",
        "surgery_adapter": args.surgery_adapter.resolve(),
        "surgery_config": args.surgery_config.resolve(),
        "cases_input": args.cases.resolve(),
        "configs_input": args.configs.resolve(),
        "model_ledger": args.model_ledger.resolve(),
    }.items():
        shutil.copy2(source, provenance / f"{label}{source.suffix}")


def case_directory(case_id: str) -> str:
    return hashlib.sha256(case_id.encode()).hexdigest()[:16]


def main() -> None:
    args = parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    for path in (
        args.cases, args.configs, args.direction, args.surgery_adapter,
        args.surgery_config, args.model_ledger, args.model, args.clip_text,
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    cases = read_cases(args.cases)
    arms = read_configs(args.configs)
    model_entries = verify_model_ledger(args.model_ledger)
    require_loaded_model_files(args.model, args.clip_text, model_entries)
    provenance = build_provenance(args, cases, arms, model_entries)
    started = datetime.now(timezone.utc)
    metadata: dict[str, Any] = {
        "schema_version": SCHEMA, "status": "prepared" if args.prepare_only else "running",
        "start_time_utc": started.isoformat(), "command": sys.argv,
        "python_executable": sys.executable, "python_prefix": sys.prefix,
        "run_fingerprint": provenance["run_fingerprint"],
        "source_fingerprint": provenance["source_fingerprint"],
        "model_fingerprint": provenance["model_fingerprint"],
        "input_fingerprint": provenance["input_fingerprint"],
        "provenance": provenance,
        "project": {"commit": git("git", "rev-parse", "HEAD"), "status": git("git", "status", "--short")},
        "software": versions(), "arms": [arm["name"] for arm in arms],
        "inputs": {"cases": len(cases), "configs": len(arms)},
        "generation": {
            "model": str(args.model.resolve()), "clip_text": str(args.clip_text.resolve()),
            "scheduler": "DDIM", "steps": STEPS, "guidance": GUIDANCE,
            "height": HEIGHT, "width": WIDTH, "dtype": "torch.float32",
            "shared_cpu_seeded_initial_latent": True, "serial_arm_order": True,
            "semantic_surgery_visual_feedback": False,
        },
    }
    prepare_output(args, metadata, cases, arms)
    if args.prepare_only:
        print(json.dumps({"status": "prepared", "cases": len(cases), "arms": len(arms)}))
        return

    torch.set_num_threads(args.threads)
    pipe = load_pipeline(args)
    direction, direction_metadata = load_direction(args.direction)
    direction = direction.to(pipe.device)
    adapter = load_adapter(args.surgery_adapter)
    metadata["direction"] = direction_metadata
    metadata["scheduler"] = {"class": type(pipe.scheduler).__name__, "config": dict(pipe.scheduler.config)}
    metadata["runtime"] = {
        "device": args.device, "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "torch_cuda": torch.version.cuda, "generation_dtype": "torch.float32",
    }
    write_json(args.out / "run_metadata.json", metadata)

    completed = skipped = failures = 0
    selection_counts = {arm["name"]: {"content_tokens": 0, "tail_tokens": 0} for arm in arms}
    for case in cases:
        directory = args.out / "cases" / case_directory(case["case_id"])
        directory.mkdir(exist_ok=True)
        for arm in arms:
            name = arm["name"]
            if args.resume and arm_complete(directory, case["case_id"], name, provenance["run_fingerprint"]):
                skipped += 1
                continue
            try:
                if name == "semantic_surgery":
                    surgery = adapter.build_semantic_surgery_arm(
                        pipe, case["prompt"], config_path=args.surgery_config,
                    )
                    positive, negative = surgery.positive.float(), surgery.negative.float()
                    method = {"method": "semantic_surgery", "adapter": surgery.metadata}
                else:
                    positive, negative, _, _, _, _, truncated = encode_prompt_with_offsets(
                        pipe, case["prompt"]
                    )
                    if name == "baseline":
                        method = {
                            "method": "baseline", "truncated": truncated,
                            "embedding": embedding_stats(positive.float(), positive.float()),
                        }
                    else:
                        base_positive = base_negative = base_metadata = None
                        if arm["base_conditioning"] == "semantic_surgery":
                            surgery = adapter.build_semantic_surgery_arm(
                                pipe, case["prompt"], config_path=args.surgery_config,
                            )
                            base_positive = surgery.positive.float()
                            base_negative = surgery.negative.float()
                            base_metadata = surgery.metadata
                        positive, negative, method = acete_embeddings(
                            pipe, direction, case["prompt"], arm,
                            base_positive=base_positive, base_negative=base_negative,
                            base_metadata=base_metadata,
                        )
                        selection_counts[name]["content_tokens"] += len(method["selection"]["selected_indices"])
                        selection_counts[name]["tail_tokens"] += len(method["tail_indices"])
                if not torch.isfinite(positive).all() or not torch.isfinite(negative).all():
                    raise ValueError("non-finite conditioning embedding")
                image = render_one(pipe, positive, negative, case["seed"])
                image_path = directory / f"{name}.png"
                save_image_atomic(image_path, image)
                receipt = {
                    "schema_version": SCHEMA, "status": "completed",
                    "case_id": case["case_id"], "family_id": case["family_id"],
                    "seed": case["seed"], "prompt_sha256": case["prompt_sha256"],
                    "arm": name, "config": arm, "method": method,
                    "image": str(image_path.relative_to(args.out)),
                    "image_sha256": sha256(image_path), "image_stats": image_stats(image),
                    "run_fingerprint": provenance["run_fingerprint"],
                    "source_fingerprint": provenance["source_fingerprint"],
                    "model_fingerprint": provenance["model_fingerprint"],
                    "input_fingerprint": provenance["input_fingerprint"],
                    "model_ledger_sha256": provenance["model_ledger_sha256"],
                    "model_files_sha256": provenance["model_files_sha256"],
                    "generation": metadata["generation"],
                    "completed_utc": datetime.now(timezone.utc).isoformat(),
                }
                write_json(directory / f"{name}.json", receipt)
                append_jsonl(args.out / "completed_arms.jsonl", {
                    "case_id": case["case_id"], "arm": name,
                    "image_sha256": receipt["image_sha256"],
                })
                completed += 1
                if (completed + skipped) == 1 or (completed + skipped) % 25 == 0:
                    print(json.dumps({
                        "processed_arms": completed + skipped,
                        "total_arms": len(cases) * len(arms),
                        "completed": completed, "skipped": skipped,
                    }), flush=True)
            except Exception as error:
                failures += 1
                append_jsonl(args.out / "failures.jsonl", {
                    "case_id": case["case_id"], "arm": name,
                    "time_utc": datetime.now(timezone.utc).isoformat(),
                    "error_type": type(error).__name__, "error": str(error),
                    "traceback": traceback.format_exc(),
                })
                break
        if failures:
            break

    ended = datetime.now(timezone.utc)
    expected = len(cases) * len(arms)
    metadata["status"] = "completed" if not failures and completed + skipped == expected else "completed_with_failures"
    metadata["end_time_utc"] = ended.isoformat()
    metadata["duration_seconds"] = (ended - started).total_seconds()
    metadata["runtime"].update({
        "max_cuda_memory_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
        "completed_this_invocation": completed, "resumed_arms": skipped, "failures": failures,
        "selection_counts_this_invocation": selection_counts,
    })
    write_json(args.out / "run_metadata.json", metadata)
    print(json.dumps({
        "status": metadata["status"], "completed": completed,
        "skipped": skipped, "failures": failures,
    }))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
