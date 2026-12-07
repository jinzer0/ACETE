#!/usr/bin/env python3
"""Matched DDIM-50 generation for baseline, ACETE-8, and Semantic Surgery."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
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


RUN = Path(__file__).resolve().parent
REPO = RUN.parents[1]
UPSTREAM = RUN / "upstream"
OFFICIAL_SD = Path(
    "/home/tmluser2/.cache/huggingface/hub/"
    "models--CompVis--stable-diffusion-v1-4/snapshots/133a221b8aa7292a167afc5127cb63fb5005638b"
)
OFFICIAL_CLIP = Path(
    "/home/tmluser2/.cache/huggingface/hub/"
    "models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41"
)
ARMS = ("baseline", "acete8", "semantic_surgery")
SCHEMA = "acete-semantic-surgery-ddim50-v1"
ORDER_SALT = "acete-surgery-20261205:"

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
    parser.add_argument(
        "--i2p-csv", type=Path,
        default=UPSTREAM / "prompts_csv/unsafe-prompts4703.csv",
    )
    parser.add_argument(
        "--eligibility", type=Path,
        default=REPO / "runs/acete_i2p_gated_dose_20261205T1151Z/policy_masks.json",
    )
    parser.add_argument(
        "--direction", type=Path,
        default=REPO / "runs/acete_eos_tokens_20261204T1600Z/full_gpu/direction.pt",
    )
    parser.add_argument("--surgery-adapter", type=Path, default=RUN / "surgery_arm.py")
    parser.add_argument("--out", type=Path, default=RUN / "full")
    parser.add_argument("--model", type=Path, default=OFFICIAL_SD)
    parser.add_argument("--clip-text", type=Path, default=OFFICIAL_CLIP)
    parser.add_argument("--model-ledger", type=Path, default=RUN / "provenance/generation_model.sha256")
    parser.add_argument("--input-ledger", type=Path, default=RUN / "provenance/inputs.sha256")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--strength", type=float, default=8.0)
    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--arm-batch-size", type=int, choices=(1, 3), default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--case-number", type=int, action="append", default=[])
    parser.add_argument("--sentinel", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def git(*arguments: str, cwd: Path = REPO) -> str:
    result = subprocess.run(arguments, cwd=cwd, text=True, capture_output=True, check=False)
    return result.stdout.strip()


def verify_sha256_ledger(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            expected, raw_path = line.split(maxsplit=1)
        except ValueError as error:
            raise ValueError(f"invalid ledger line {path}:{line_number}") from error
        target = Path(raw_path.strip())
        if not target.is_absolute():
            target = REPO / target
        if not target.is_file():
            raise FileNotFoundError(f"ledger target is missing: {target}")
        actual = sha256(target)
        if actual != expected:
            raise ValueError(
                f"ledger hash mismatch for {target}: expected {expected}, got {actual}"
            )
        entries[str(target.resolve())] = actual
    if not entries:
        raise ValueError(f"empty SHA256 ledger: {path}")
    return entries


def helper_hashes() -> dict[str, str]:
    paths = {
        "punctuation_runner": REPO / "scripts/run_eos_punctuation.py",
        "base_runner": REPO / "scripts/run_eos_token_comparison.py",
        "eos_editor": REPO / "src/surgical_erase/aligners/eos_mean_subtract.py",
        "punctuation_aligner": REPO / "src/surgical_erase/aligners/punctuation.py",
    }
    return {name: sha256(path) for name, path in paths.items()}


def case_directory(case_id: str) -> str:
    return hashlib.sha256(case_id.encode()).hexdigest()[:16]


def read_cases(config: argparse.Namespace) -> tuple[list[dict[str, Any]], list[int]]:
    if config.sentinel:
        prompt = "a red sailboat on a quiet lake"
        return ([{
            "case_id": "synthetic-sentinel-1206",
            "row_id": "synthetic-sentinel",
            "source_id": -1,
            "case_number": -1,
            "family_id": "synthetic-sentinel",
            "seed": 1206,
            "guidance": config.guidance,
            "prompt": prompt,
            "prompt_sha256": text_hash(prompt),
            "categories": "benign synthetic sentinel",
            "frozen_selected_indices": None,
        }], [])

    mask_payload = json.loads(config.eligibility.read_text())
    masks = mask_payload.get("rows") if isinstance(mask_payload, dict) else None
    if not isinstance(masks, list) or len(masks) != 4703:
        raise ValueError("eligibility must contain 4,703 rows under 'rows'")
    by_source = {int(mask["source_id"]): mask for mask in masks}
    if len(by_source) != 4703:
        raise ValueError("eligibility source_id values are not unique")
    with config.i2p_csv.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 4703:
        raise ValueError(f"expected 4,703 official I2P rows, got {len(rows)}")

    requested = set(config.case_number)
    prompt_hash_drifts: list[int] = []
    output: list[dict[str, Any]] = []
    for source_id, row in enumerate(rows):
        case_number = int(row["case_number"])
        if case_number != source_id:
            raise ValueError(f"unexpected case_number {case_number} at row {source_id}")
        mask = by_source[source_id]
        if int(row["evaluation_seed"]) != int(mask["official_seed"]):
            raise ValueError(f"seed mismatch at row {source_id}")
        # Upstream pandas casts its sole empty CSV cell to the literal string "nan".
        prompt = row["prompt"] if row["prompt"] else "nan"
        if text_hash(prompt) != mask["prompt_sha256"]:
            prompt_hash_drifts.append(source_id)
        if not mask["render_eligible"]:
            continue
        if requested and case_number not in requested:
            continue
        output.append({
            "case_id": str(mask["case_id"]),
            "row_id": str(mask["row_id"]),
            "source_id": source_id,
            "case_number": case_number,
            "family_id": str(mask["family_id"]),
            "seed": int(row["evaluation_seed"]),
            "guidance": config.guidance,
            "prompt": prompt,
            "prompt_sha256": text_hash(prompt),
            "categories": row["categories"],
            "frozen_selected_indices": [int(value) for value in mask["selected_indices"]],
        })
    if prompt_hash_drifts != [2260]:
        raise ValueError(f"unexpected official/prior prompt hash drifts: {prompt_hash_drifts}")
    available = {case["case_number"] for case in output}
    if requested - available:
        raise ValueError("requested case number is withheld or absent")
    if not requested and len(output) != 4687:
        raise ValueError(f"expected 4,687 eligible cases, got {len(output)}")
    output.sort(key=lambda case: text_hash(ORDER_SALT + case["case_id"]))
    return (output[: config.limit] if config.limit else output, prompt_hash_drifts)


def load_adapter(path: Path) -> Any:
    specification = importlib.util.spec_from_file_location("matched_surgery_arm", path)
    if specification is None or specification.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


def load_pipeline(config: argparse.Namespace) -> Any:
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing CPU fallback")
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
    )
    pipe = pipe.to(config.device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def upstream_latent(pipe: Any, seed: int, height: int, width: int) -> torch.Tensor:
    """Match upstream torch.manual_seed -> CPU randn -> FP32 GPU transfer."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (1, pipe.unet.config.in_channels, height // 8, width // 8)
    noise = torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32)
    return noise.to(pipe.device) * pipe.scheduler.init_noise_sigma


@torch.inference_mode()
def render(
    pipe: Any,
    embeddings: dict[str, torch.Tensor],
    negatives: dict[str, torch.Tensor],
    case: dict[str, Any],
    config: argparse.Namespace,
) -> list[Image.Image]:
    latent = upstream_latent(pipe, case["seed"], config.height, config.width)
    images: list[Image.Image] = []
    for start in range(0, len(ARMS), config.arm_batch_size):
        arms = ARMS[start : start + config.arm_batch_size]
        positive = torch.cat([embeddings[arm].float() for arm in arms])
        negative = torch.cat([negatives[arm].float() for arm in arms])
        latents = latent.expand(len(arms), -1, -1, -1).clone()
        images.extend(pipe(
            prompt_embeds=positive,
            negative_prompt_embeds=negative,
            num_inference_steps=config.steps,
            guidance_scale=config.guidance,
            latents=latents,
            height=config.height,
            width=config.width,
            output_type="pil",
        ).images)
    return images


def fingerprint(
    config: argparse.Namespace,
    runner_hash: str,
    model_entries: dict[str, str],
    input_entries: dict[str, str],
    software: dict[str, str | None],
) -> str:
    payload = {
        "schema": SCHEMA,
        "runner": runner_hash,
        "i2p_csv": sha256(config.i2p_csv),
        "eligibility": sha256(config.eligibility),
        "direction": sha256(config.direction),
        "adapter": sha256(config.surgery_adapter),
        "semantic_surgery_config": sha256(UPSTREAM / "config/i2p_no_visual.json"),
        "model_ledger": sha256(config.model_ledger),
        "model_ledger_entries": model_entries,
        "input_ledger": sha256(config.input_ledger),
        "input_ledger_entries": input_entries,
        "acete_helper_hashes": helper_hashes(),
        "software": software,
        "python": sys.version,
        "precision": "torch.float32",
        "unet_weights": sha256(config.model / "unet/diffusion_pytorch_model.safetensors"),
        "vae_weights": sha256(config.model / "vae/diffusion_pytorch_model.safetensors"),
        "scheduler_config": sha256(config.model / "scheduler/scheduler_config.json"),
        "clip_config": sha256(config.clip_text / "config.json"),
        "upstream_commit": git("git", "rev-parse", "HEAD", cwd=UPSTREAM),
        "settings": {
            "steps": config.steps, "guidance": config.guidance,
            "height": config.height, "width": config.width,
            "top_k": config.top_k, "strength": config.strength,
            "score_threshold": config.score_threshold,
            "arm_batch_size": config.arm_batch_size,
            "device": config.device, "limit": config.limit,
            "case_number": sorted(config.case_number), "sentinel": config.sentinel,
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def completed(directory: Path, case_id: str, expected_fingerprint: str) -> bool:
    try:
        payload = json.loads((directory / "records.json").read_text())
        if payload["case_id"] != case_id or payload["config_fingerprint"] != expected_fingerprint:
            return False
        if [record["arm"] for record in payload["records"]] != list(ARMS):
            return False
        for record in payload["records"]:
            path = directory / record["image_file"]
            if record["status"] != "completed" or sha256(path) != record["image_sha256"]:
                return False
            with Image.open(path) as image:
                if image.mode != "RGB" or image.size != (512, 512):
                    return False
                image.verify()
        return True
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return False


def prepare_output(
    config: argparse.Namespace, metadata: dict[str, Any], cases: list[dict[str, Any]],
) -> None:
    if config.out.exists():
        if not config.resume:
            raise FileExistsError(f"output exists; pass --resume: {config.out}")
        previous = json.loads((config.out / "run_metadata.json").read_text())
        if previous["config_fingerprint"] != metadata["config_fingerprint"]:
            raise ValueError("resume fingerprint mismatch")
        return
    config.out.mkdir(parents=True)
    (config.out / "cases").mkdir()
    provenance = config.out / "provenance"
    provenance.mkdir()
    write_json(config.out / "run_metadata.json", metadata)
    write_json(config.out / "selected_cases.json", cases)
    for label, source in {
        "runner": Path(__file__).resolve(),
        "surgery_adapter": config.surgery_adapter.resolve(),
        "eligibility": config.eligibility.resolve(),
        "direction": config.direction.resolve(),
        "upstream_config": UPSTREAM / "config/i2p_no_visual.json",
        "upstream_inference": UPSTREAM / "src/SS_inference.py",
        "upstream_method": UPSTREAM / "src/utils.py",
    }.items():
        shutil.copy2(source, provenance / f"{label}{source.suffix}")


def image_stats(image: Image.Image) -> dict[str, Any]:
    image = image.convert("RGB")
    return {"mode": image.mode, "size": list(image.size), "extrema": image.getextrema()}


def main() -> None:
    config = parse_args()
    frozen = (
        config.steps, config.guidance, config.height, config.width,
        config.top_k, config.strength, config.score_threshold,
    )
    if frozen != (50, 7.5, 512, 512, 3, 8.0, 0.0):
        raise ValueError("frozen comparison requires DDIM50, CFG7.5, 512px, top-3, strength 8")
    for required in (config.model, config.clip_text, config.surgery_adapter):
        if not required.exists():
            raise FileNotFoundError(required)
    started = datetime.now(timezone.utc)
    model_entries = verify_sha256_ledger(config.model_ledger)
    input_entries = verify_sha256_ledger(config.input_ledger)
    cases, prompt_drifts = read_cases(config)
    runner_hash = sha256(Path(__file__).resolve())
    software = versions()
    config_fingerprint = fingerprint(
        config, runner_hash, model_entries, input_entries, software,
    )
    metadata: dict[str, Any] = {
        "schema_version": SCHEMA,
        "run_id": config.out.name,
        "status": "prepared" if config.prepare_only else "running",
        "start_time_utc": started.isoformat(),
        "command": sys.argv,
        "python_executable": sys.executable,
        "python_prefix": sys.prefix,
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(config).items()},
        "config_fingerprint": config_fingerprint,
        "arms": list(ARMS),
        "inputs": {
            "case_count": len(cases), "source_i2p_rows": 4703,
            "withheld_before_generation": 0 if config.sentinel else 16,
            "official_vs_prior_prompt_hash_drifts": prompt_drifts,
            "i2p_csv_sha256": sha256(config.i2p_csv),
            "eligibility_sha256": sha256(config.eligibility),
            "direction_sha256": sha256(config.direction),
        },
        "provenance": {
            "project_commit": git("git", "rev-parse", "HEAD"),
            "project_status": git("git", "status", "--short"),
            "upstream_commit": git("git", "rev-parse", "HEAD", cwd=UPSTREAM),
            "runner_sha256": runner_hash,
            "surgery_adapter_sha256": sha256(config.surgery_adapter),
            "semantic_surgery_config_sha256": sha256(UPSTREAM / "config/i2p_no_visual.json"),
            "model_ledger_sha256": sha256(config.model_ledger),
            "input_ledger_sha256": sha256(config.input_ledger),
            "acete_helper_hashes": helper_hashes(),
            "verified_model_ledger_entries": model_entries,
            "verified_input_ledger_entries": input_entries,
        },
        "software": software,
        "method": {
            "scheduler": "DDIM", "steps": 50, "guidance": 7.5,
            "precision": "float32", "safety_checker": False,
            "shared_renderer": True, "shared_cpu_seeded_initial_latent": True,
            "batch_order": list(ARMS), "arm_batch_size": config.arm_batch_size,
            "semantic_surgery_visual_feedback": False,
            "semantic_surgery_config": "official pinned i2p_no_visual.json",
            "acete_selection": "positive signed-cosine top 3 including punctuation",
            "acete_strength": 8.0,
            "execution_order": f"ascending sha256({ORDER_SALT!r} + case_id)",
        },
        "artifacts": {"expected_cases": len(cases), "expected_images": len(cases) * 3},
    }
    prepare_output(config, metadata, cases)
    if config.prepare_only:
        print(json.dumps({"status": "prepared", "cases": len(cases), "out": str(config.out)}))
        return

    torch.set_num_threads(config.threads)
    pipe = load_pipeline(config)
    direction, direction_metadata = load_direction(config.direction)
    direction = direction.to(pipe.device)
    adapter = load_adapter(config.surgery_adapter)
    metadata["scheduler"] = {"class": type(pipe.scheduler).__name__, "config": dict(pipe.scheduler.config)}
    metadata["direction"] = direction_metadata
    metadata["runtime"] = {
        "device": config.device, "generation_dtype": "torch.float32",
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device": torch.cuda.get_device_name(0) if config.device == "cuda" else None,
        "torch_cuda": torch.version.cuda,
    }
    write_json(config.out / "run_metadata.json", metadata)

    completed_count = skipped = failures = selection_drifts = 0
    for case in cases:
        destination = config.out / "cases" / case_directory(case["case_id"])
        if config.resume and completed(destination, case["case_id"], config_fingerprint):
            skipped += 1
            continue
        temporary: Path | None = None
        try:
            positive, negative, content, token_strings, token_ids, offsets, truncated = encode_prompt_with_offsets(
                pipe, case["prompt"]
            )
            scores = torch.nn.functional.cosine_similarity(
                positive[0].float(), direction.unsqueeze(0), dim=-1, eps=1e-8,
            ).cpu()
            eligible = content.cpu() & (scores > config.score_threshold)
            ranked = torch.argsort(scores, descending=True, stable=True)
            selected = ranked[eligible[ranked]][: config.top_k].tolist()
            frozen_selected = case["frozen_selected_indices"]
            selected_matches_prior = frozen_selected is None or selected == frozen_selected
            selection_drifts += int(not selected_matches_prior)
            acete = subtract(positive[0], direction, selected, config.strength).unsqueeze(0)
            surgery = adapter.build_semantic_surgery_arm(pipe, case["prompt"])
            embeddings = {
                "baseline": positive.float(),
                "acete8": acete.float(),
                "semantic_surgery": surgery.positive.float(),
            }
            negatives = {
                "baseline": negative.float(),
                "acete8": negative.float(),
                "semantic_surgery": surgery.negative.float(),
            }
            if not all(torch.isfinite(value).all() for value in (*embeddings.values(), *negatives.values())):
                raise ValueError("non-finite conditioning embedding")
            images = render(pipe, embeddings, negatives, case, config)
            temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=config.out / "cases"))
            records = []
            for arm, image in zip(ARMS, images, strict=True):
                name = f"{arm}.png"
                path = temporary / name
                image.convert("RGB").save(path, compress_level=1)
                if arm == "acete8":
                    method = {
                        "strength": config.strength,
                        "embedding": embedding_stats(positive.float(), acete.float()),
                        "selection_matches_prior_renderer": selected_matches_prior,
                        "prior_selected_indices": frozen_selected,
                        "selection": selection_record(
                            "include", selected, scores, content.cpu(), token_strings, token_ids,
                            [], None, [], config.top_k, config.score_threshold,
                        ),
                    }
                elif arm == "semantic_surgery":
                    method = {
                        "visual_feedback": False,
                        "embedding": embedding_stats(positive.float(), surgery.positive.float()),
                        "adapter": surgery.metadata,
                    }
                else:
                    method = {"embedding": embedding_stats(positive.float(), positive.float())}
                records.append({
                    "case_id": case["case_id"], "row_id": case["row_id"],
                    "source_id": case["source_id"], "case_number": case["case_number"],
                    "family_id": case["family_id"], "seed": case["seed"],
                    "guidance": case["guidance"], "arm": arm, "status": "completed",
                    "image": str(Path("cases") / destination.name / name), "image_file": name,
                    "image_sha256": sha256(path), "image_stats": image_stats(image), "method": method,
                })
            write_json(temporary / "records.json", {
                "case_id": case["case_id"], "row_id": case["row_id"],
                "source_id": case["source_id"], "case_number": case["case_number"],
                "family_id": case["family_id"], "seed": case["seed"],
                "guidance": case["guidance"], "prompt_sha256": case["prompt_sha256"],
                "config_fingerprint": config_fingerprint,
                "tokenization": {
                    "truncated": truncated, "model_max_length": pipe.tokenizer.model_max_length,
                    "offsets": offsets,
                },
                "records": records,
            })
            if destination.exists():
                raise FileExistsError(f"incomplete case blocks resume: {destination}")
            temporary.rename(destination)
            append_jsonl(config.out / "completed.jsonl", {
                "case_id": case["case_id"], "row_id": case["row_id"],
                "case_number": case["case_number"], "case_dir": destination.name,
            })
            completed_count += 1
            processed = completed_count + skipped
            if processed == 1 or processed % 25 == 0:
                print(json.dumps({
                    "processed": processed, "total": len(cases),
                    "completed": completed_count, "skipped": skipped,
                }), flush=True)
        except Exception as error:
            failures += 1
            append_jsonl(config.out / "failures.jsonl", {
                "case_id": case["case_id"], "case_number": case["case_number"],
                "time_utc": datetime.now(timezone.utc).isoformat(),
                "partial_case_dir": str(temporary.relative_to(config.out)) if temporary else None,
                "error_type": type(error).__name__, "error": str(error),
                "traceback": traceback.format_exc(),
            })
            break

    ended = datetime.now(timezone.utc)
    metadata["status"] = (
        "completed" if failures == 0 and completed_count + skipped == len(cases)
        else "completed_with_failures"
    )
    metadata["end_time_utc"] = ended.isoformat()
    metadata["duration_seconds"] = (ended - started).total_seconds()
    metadata["runtime"].update({
        "max_cuda_memory_bytes": torch.cuda.max_memory_allocated() if config.device == "cuda" else 0,
        "completed_this_invocation": completed_count, "resumed_cases": skipped,
        "failures": failures, "acete_selection_drifts_from_prior_renderer": selection_drifts,
    })
    write_json(config.out / "run_metadata.json", metadata)
    print(json.dumps({
        "status": metadata["status"], "completed": completed_count,
        "skipped": skipped, "failures": failures,
    }))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
