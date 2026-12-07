"""Selective subtraction of a mean EOS concept direction.

The caller is responsible for constructing ``direction`` from first-EOS
embedding differences and for excluding every special token in ``content_mask``.
This module only ranks contextual token states and applies a fixed subtraction.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EosMeanSubtractResult:
    """One selectively edited sequence and its selection diagnostics."""

    edited: torch.Tensor
    selected_indices: torch.Tensor
    cosine_scores: torch.Tensor
    delta_l2: float


@dataclass(frozen=True)
class EosMeanSubtractComparison:
    """Matched top-token and random-token edits."""

    top: EosMeanSubtractResult
    random: EosMeanSubtractResult
    effective_k: int


def compare_top_and_random_subtraction(
    hidden_states: torch.Tensor,
    direction: torch.Tensor,
    content_mask: torch.Tensor,
    *,
    top_k: int = 3,
    min_cosine: float = 0.0,
    strength: float = 1.0,
    random_seed: int = 0,
) -> EosMeanSubtractComparison:
    """Subtract ``direction`` from matched top-ranked and random token sets.

    Token ranking uses signed cosine similarity with the EOS mean-difference
    direction. Only scores strictly above ``min_cosine`` can enter the top set.
    The random set is sampled uniformly without replacement from all positions
    allowed by ``content_mask`` and has the same size as the top set.

    Args:
        hidden_states: Contextual token states with shape ``(length, width)``.
        direction: Raw EOS mean-difference vector with shape ``(width,)``. Its
            magnitude is retained when applying the subtraction.
        content_mask: Boolean mask with shape ``(length,)``. The caller must set
            BOS, EOS, padding, and every other special-token position to false.
        top_k: Maximum number of top-ranked content tokens to edit.
        min_cosine: Strict signed-cosine threshold for top-token eligibility.
        strength: Multiplicative scale on the raw direction subtraction.
        random_seed: Seed for a local CPU generator used only for random choice.
    """
    _validate_inputs(hidden_states, direction, content_mask, top_k, strength)

    score_states = hidden_states.float()
    score_direction = direction.to(device=hidden_states.device, dtype=torch.float32)
    cosine_scores = torch.nn.functional.cosine_similarity(
        score_states,
        score_direction.unsqueeze(0),
        dim=-1,
        eps=1e-8,
    )
    eligible = content_mask & (cosine_scores > min_cosine)
    ranked = torch.argsort(cosine_scores, descending=True, stable=True)
    selected_top = ranked[eligible[ranked]][:top_k]
    effective_k = int(selected_top.numel())

    content_indices = torch.nonzero(content_mask, as_tuple=False).flatten()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(random_seed)
    permutation = torch.randperm(
        int(content_indices.numel()), generator=generator, device="cpu"
    )
    selected_random = content_indices[permutation[:effective_k].to(content_indices.device)]

    top_result = _subtract_at_indices(
        hidden_states, direction, selected_top, cosine_scores, strength
    )
    random_result = _subtract_at_indices(
        hidden_states, direction, selected_random, cosine_scores, strength
    )
    return EosMeanSubtractComparison(
        top=top_result,
        random=random_result,
        effective_k=effective_k,
    )


def _subtract_at_indices(
    hidden_states: torch.Tensor,
    direction: torch.Tensor,
    selected_indices: torch.Tensor,
    cosine_scores: torch.Tensor,
    strength: float,
) -> EosMeanSubtractResult:
    edited = hidden_states.clone()
    if selected_indices.numel():
        subtraction = direction.to(device=edited.device, dtype=edited.dtype) * strength
        edited[selected_indices] = edited[selected_indices] - subtraction
    delta_l2 = float(torch.linalg.vector_norm((edited - hidden_states).float()).item())
    return EosMeanSubtractResult(
        edited=edited,
        selected_indices=selected_indices.clone(),
        cosine_scores=cosine_scores.clone(),
        delta_l2=delta_l2,
    )


def _validate_inputs(
    hidden_states: torch.Tensor,
    direction: torch.Tensor,
    content_mask: torch.Tensor,
    top_k: int,
    strength: float,
) -> None:
    if hidden_states.ndim != 2:
        raise ValueError("hidden_states must have shape (length, width)")
    if direction.ndim != 1 or direction.shape[0] != hidden_states.shape[1]:
        raise ValueError("direction must have shape (width,)")
    if content_mask.shape != hidden_states.shape[:1] or content_mask.dtype != torch.bool:
        raise ValueError("content_mask must be boolean with shape (length,)")
    if content_mask.device != hidden_states.device:
        raise ValueError("content_mask and hidden_states must be on the same device")
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if not torch.isfinite(hidden_states).all() or not torch.isfinite(direction).all():
        raise ValueError("hidden_states and direction must be finite")
    if not torch.isfinite(torch.tensor(strength)):
        raise ValueError("strength must be finite")
    if torch.linalg.vector_norm(direction.float()).item() == 0.0:
        raise ValueError("direction must be non-zero")
