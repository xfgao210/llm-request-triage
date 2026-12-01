"""Realistic BurstGPT-modeled prompt samples for inference-time ranker testing."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

from llm_triage.simulation import Request


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SAMPLE_PROMPTS_PATH = ROOT / "configs" / "burstgpt_sample_prompts.json"


@dataclass(frozen=True)
class PromptSample:
    """One realistic prompt modeled on the BurstGPT API length distribution."""

    prompt_id: str
    archetype: str
    category: str
    approx_input_tokens: int
    expected_output_tokens: int
    prompt: str


def load_sample_prompts(
    path: Union[str, Path] = DEFAULT_SAMPLE_PROMPTS_PATH,
) -> Tuple[PromptSample, ...]:
    """Load the curated BurstGPT-modeled prompt dataset from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    samples = []
    for item in payload["prompts"]:
        samples.append(
            PromptSample(
                prompt_id=str(item["prompt_id"]),
                archetype=str(item["archetype"]),
                category=str(item["category"]),
                approx_input_tokens=int(item["approx_input_tokens"]),
                expected_output_tokens=int(item["expected_output_tokens"]),
                prompt=str(item["prompt"]),
            )
        )
    return tuple(samples)


def build_prompt_workload(
    samples: Optional[Sequence[PromptSample]] = None,
    *,
    target_rps: float = 4.0,
    slo_s: float = 5.0,
    repeats: int = 1,
    burst_simultaneous: bool = False,
) -> Tuple[List[Request], float]:
    """Convert :class:`PromptSample` items into canonical :class:`Request` objects.

    Each resulting :class:`Request` carries its real ``prompt`` text so an
    inference-time ranker such as :class:`~llm_triage.rl.Opt125mLTRRanker` can
    score and rank incoming requests directly without reading ``output_tokens``.
    """
    items = tuple(load_sample_prompts() if samples is None else samples)
    if not items:
        return [], 1.0
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if target_rps <= 0:
        raise ValueError("target_rps must be positive")

    requests: List[Request] = []
    idx = 0
    for rep in range(repeats):
        for sample in items:
            arrival = 0.0 if burst_simultaneous else idx / float(target_rps)
            rid = sample.prompt_id if repeats == 1 else f"{sample.prompt_id}-r{rep}"
            requests.append(
                Request(
                    request_id=rid,
                    arrival_time=arrival,
                    input_tokens=sample.approx_input_tokens,
                    output_tokens=sample.expected_output_tokens,
                    slo_deadline=arrival + float(slo_s),
                    prompt=sample.prompt,
                )
            )
            idx += 1

    horizon_s = max(float(slo_s), len(requests) / float(target_rps))
    return requests, horizon_s


__all__ = [
    "DEFAULT_SAMPLE_PROMPTS_PATH",
    "PromptSample",
    "build_prompt_workload",
    "load_sample_prompts",
]
