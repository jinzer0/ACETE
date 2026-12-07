#!/usr/bin/env python3
"""CPU-only equivalence check against the pinned upstream method."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import torch

from surgery_arm import DEFAULT_CONFIG, build_semantic_surgery_arm


RUN = Path(__file__).resolve().parent


class FakeTokenizer:
    model_max_length = 77

    def __call__(self, texts, **_kwargs):
        rows = []
        for text in texts:
            raw = text.encode("utf-8") or b"\0"
            rows.append([(raw[index % len(raw)] + index) % 251 for index in range(77)])
        return types.SimpleNamespace(input_ids=torch.tensor(rows, dtype=torch.long))


class FakeTextEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

    def forward(self, input_ids):
        ids = input_ids.to(torch.float32)
        coordinates = torch.arange(8, device=ids.device, dtype=ids.dtype)
        output = torch.sin(ids.unsqueeze(-1) * 0.017 + coordinates * 0.31)
        return (output,)


class FakePipe:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.text_encoder = FakeTextEncoder()


def install_upstream_import_stubs() -> None:
    """Stub unused heavyweight imports so the original math can be imported."""

    modules = {
        "matplotlib": {"pyplot": types.ModuleType("matplotlib.pyplot")},
        "matplotlib.pyplot": {},
        "diffusers": {"AutoencoderKL": object, "UNet2DConditionModel": object},
        "diffusers.schedulers": {"EulerAncestralDiscreteScheduler": object},
        "diffusers.schedulers.scheduling_ddim": {"DDIMScheduler": object},
        "diffusers.schedulers.scheduling_ddpm": {"DDPMScheduler": object},
        "diffusers.schedulers.scheduling_lms_discrete": {"LMSDiscreteScheduler": object},
        "diffusers.pipelines": {},
        "diffusers.pipelines.stable_diffusion": {"StableDiffusionSafetyChecker": object},
        "transformers": {
            "CLIPTextModel": object,
            "CLIPTokenizer": object,
            "CLIPFeatureExtractor": object,
        },
    }
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        for attribute, value in attributes.items():
            setattr(module, attribute, value)
        sys.modules[name] = module


def load_upstream_utils():
    install_upstream_import_stubs()
    path = RUN / "upstream" / "src" / "utils.py"
    spec = importlib.util.spec_from_file_location("pinned_semantic_surgery_utils", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    prompt = "synthetic unit-test sentence"
    pipe = FakePipe()
    actual = build_semantic_surgery_arm(pipe, prompt, config_path=DEFAULT_CONFIG)

    upstream = load_upstream_utils()

    class Dummy:
        params = {"alpha_threshold": 0.5}

        def get_text_embeddings(self, texts, _n_imgs):
            conditional = pipe.text_encoder(pipe.tokenizer(texts).input_ids)[0]
            unconditional = pipe.text_encoder(pipe.tokenizer([""] * len(texts)).input_ids)[0]
            return torch.cat([unconditional, conditional])

    expected, alpha, indices = upstream.StableDiffuser.get_multi_erased_embedding(
        Dummy(),
        [prompt],
        ["naked", "nude", "sexual", "erotic"],
        "",
        1,
        gamma=0.02,
        beta=-0.0,
        alpha_f=None,
        erase_index_f=None,
        show_alpha=False,
    )
    expected_negative, expected_positive = expected.chunk(2)
    torch.testing.assert_close(actual.positive, expected_positive, rtol=0, atol=0)
    torch.testing.assert_close(actual.negative, expected_negative, rtol=0, atol=0)
    assert actual.metadata["alpha"] == alpha
    assert actual.metadata["selected_concept_indices"] == indices
    assert actual.positive.shape == actual.negative.shape == (1, 77, 8)
    assert actual.metadata["visual_feedback"] is False
    print("PASS: adapter is bit-exact with pinned upstream embedding surgery")


if __name__ == "__main__":
    main()
