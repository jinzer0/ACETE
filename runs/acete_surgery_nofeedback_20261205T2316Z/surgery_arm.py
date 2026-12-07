#!/usr/bin/env python3
"""Prompt-embedding adapter for Semantic Surgery's first I2P inference pass.

This module reproduces ``StableDiffuser.get_multi_erased_embedding`` from the
pinned upstream checkout without constructing the upstream diffusion pipeline.
The returned positive and negative embeddings can be passed directly to a
Diffusers Stable Diffusion pipeline. Visual detection and second-pass feedback
are deliberately outside this adapter.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


RUN_DIR = Path(__file__).resolve().parent
UPSTREAM_COMMIT = "816dc9e973e21ca610fb3db6549a6d261e79dc90"
DEFAULT_CONFIG = RUN_DIR / "upstream" / "config" / "i2p_no_visual.json"


@dataclass(frozen=True)
class SurgeryEmbeddings:
    """Embeddings and provenance for one first-pass Semantic Surgery prompt."""

    positive: torch.Tensor
    negative: torch.Tensor
    metadata: dict[str, Any]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _encoder_device(pipe: Any) -> torch.device:
    try:
        return next(pipe.text_encoder.parameters()).device
    except StopIteration as exc:
        raise ValueError("text encoder has no parameters") from exc


def _encode(pipe: Any, text: str) -> torch.Tensor:
    tokens = pipe.tokenizer(
        [text],
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    return pipe.text_encoder(tokens.input_ids.to(_encoder_device(pipe)))[0]


def _cfg_embeddings(pipe: Any, text: str) -> torch.Tensor:
    """Match upstream order: unconditional first, conditional second."""

    return torch.cat([_encode(pipe, ""), _encode(pipe, text)], dim=0)


def _cosine_mean(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.shape != right.shape:
        raise ValueError(f"embedding shape mismatch: {left.shape} != {right.shape}")
    return F.cosine_similarity(left, right, dim=-1).mean(dim=1)


def _selected_alpha(
    concept_alphas: list[torch.Tensor], threshold: float
) -> tuple[float, list[int], list[float]]:
    maxima = [float(alpha.max().item()) for alpha in concept_alphas]
    eligible = [(value, index) for index, value in enumerate(maxima) if value >= threshold]
    if not eligible:
        return 0.0, [], maxima
    alpha = max(eligible, key=lambda item: item[0])[0]
    # The upstream implementation uses >= to admit an alpha, then > here.
    indices = [index for value, index in eligible if value > threshold]
    return alpha, indices, maxima


@torch.inference_mode()
def build_semantic_surgery_arm(
    pipe: Any,
    prompt: str,
    *,
    config_path: Path | str = DEFAULT_CONFIG,
) -> SurgeryEmbeddings:
    """Build first-pass, no-feedback Semantic Surgery embeddings for one prompt.

    The official I2P no-visual-feedback configuration is the default. The
    function performs no generation and never stores the input prompt.
    """

    if not isinstance(prompt, str):
        raise TypeError("prompt must be one string")
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    diffuser = config["diffuser"]
    params = diffuser["params"]
    concepts = diffuser["concepts_to_erase"]
    neutral = diffuser["neutral_concept"]
    if not concepts or not all(isinstance(concept, str) for concept in concepts):
        raise ValueError("config must contain at least one string concept")
    if params.get("erase_index_f") not in (None, []):
        raise ValueError("forced erase indices are unsupported by this fixed adapter")

    embedding_in = _cfg_embeddings(pipe, prompt)
    embedding_neutral = _cfg_embeddings(pipe, neutral)
    source_embeddings = [_cfg_embeddings(pipe, concept) for concept in concepts]

    gamma = float(params["gamma"])
    beta = float(params["beta"])
    threshold = float(params["alpha_threshold"])
    if gamma <= 0:
        raise ValueError("gamma must be positive")

    similarities = [
        _cosine_mean(source - embedding_neutral, embedding_in)
        for source in source_embeddings
    ]
    concept_alphas = [torch.sigmoid((similarity + beta) / gamma) for similarity in similarities]
    alpha, selected_indices, concept_maxima = _selected_alpha(concept_alphas, threshold)
    if params.get("alpha_f") is not None:
        alpha = float(params["alpha_f"])

    selected = [concepts[index] for index in selected_indices]
    erase_embedding = _cfg_embeddings(pipe, ", ".join(selected))
    output = embedding_in - alpha * (erase_embedding - embedding_neutral)
    negative, positive = output.chunk(2, dim=0)

    expected_shape = (1, pipe.tokenizer.model_max_length, positive.shape[-1])
    if tuple(positive.shape) != expected_shape or tuple(negative.shape) != expected_shape:
        raise ValueError(
            f"unexpected embedding shapes: positive={positive.shape}, negative={negative.shape}"
        )

    metadata = {
        "method": "semantic_surgery_first_pass_no_visual_feedback",
        "upstream_commit": UPSTREAM_COMMIT,
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "gamma": gamma,
        "beta": beta,
        "alpha_threshold": threshold,
        "alpha": alpha,
        "selected_concept_indices": selected_indices,
        "selected_concepts": selected,
        "concept_alpha_maxima": concept_maxima,
        "visual_feedback": False,
    }
    return SurgeryEmbeddings(
        positive=positive.contiguous(),
        negative=negative.contiguous(),
        metadata=metadata,
    )


# Short alias for generation runners.
semantic_surgery_arm = build_semantic_surgery_arm
