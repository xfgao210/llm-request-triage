"""Inference-time output-length rankers for RL request triage.

Provides a pluggable :class:`OutputLengthRanker` contract and a ready-to-use
adapter for the pre-trained ``nvmmonkey/opt125m-ltr-ranker`` Learning-to-Rank
model (OPT-125M backbone + masked-mean pooling + linear scoring head, trained
with ListMLE on ``LMSYS-Chat-1M`` following Fu et al., NeurIPS 2024).

All rankers map incoming requests to normalized ordinal ranks in ``[0.0, 1.0]``
where ``0.0`` denotes the shortest expected output and ``1.0`` denotes the
longest expected output — matching the ``candidate_output_length_rank`` feature
expected by ``dqn_ranked`` policies without predicting raw token counts.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
import importlib.util
import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

from llm_triage.simulation import Request, compute_output_length_ranks


DEFAULT_LTR_REPO_ID = "nvmmonkey/opt125m-ltr-ranker"
DEFAULT_LTR_BASE_MODEL = "facebook/opt-125m"


@runtime_checkable
class OutputLengthRanker(Protocol):
    """Protocol for assigning normalized output-length ranks in ``[0.0, 1.0]``."""

    def rank_requests(
        self, requests: Sequence[Request]
    ) -> Dict[Union[int, str], float]:
        """Return ``{request_id: rank}`` with ``0.0 = shortest`` and ``1.0 = longest``."""
        ...


def scores_to_normalized_ranks(
    scores_by_id: Mapping[Union[int, str], float],
    *,
    higher_means_shorter: bool = True,
) -> Dict[Union[int, str], float]:
    """Convert scalar ranker scores into normalized mid-ranks in ``[0.0, 1.0]``.

    Parameters
    ----------
    scores_by_id:
        Mapping from request identifier to scalar model score.
    higher_means_shorter:
        When ``True`` (the convention of ``nvmmonkey/opt125m-ltr-ranker``),
        higher scores map closer to ``0.0`` (shortest expected output) and
        lower scores map closer to ``1.0`` (longest expected output).
    """
    n = len(scores_by_id)
    if n == 0:
        return {}
    if n == 1:
        only_id = next(iter(scores_by_id))
        return {only_id: 0.5}

    oriented = {
        rid: (-float(score) if higher_means_shorter else float(score))
        for rid, score in scores_by_id.items()
    }
    sorted_vals = sorted(oriented.values())
    ranks: Dict[Union[int, str], float] = {}
    for rid, val in oriented.items():
        lo = bisect_left(sorted_vals, val)
        hi = bisect_right(sorted_vals, val)
        mid_rank = lo + 0.5 * (hi - lo - 1)
        ranks[rid] = float(mid_rank / (n - 1))
    return ranks


def kendall_tau(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Kendall's tau-b rank correlation between two equal-length sequences."""
    n = len(xs)
    if n != len(ys) or n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return float((concordant - discordant) / denom) if denom > 0 else 0.0


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman rank correlation between two equal-length sequences."""
    n = len(xs)
    if n != len(ys) or n < 2:
        return 0.0

    def _mid_ranks(vals: Sequence[float]) -> List[float]:
        ordered = sorted(vals)
        return [
            bisect_left(ordered, v) + 0.5 * (bisect_right(ordered, v) - bisect_left(ordered, v) - 1)
            for v in vals
        ]

    rx = _mid_ranks(xs)
    ry = _mid_ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return float(num / den) if den > 0 else 0.0


class OracleOutputLengthRanker:
    """Training-time / upper-bound ranker using ground-truth ``output_tokens``."""

    def rank_requests(
        self, requests: Sequence[Request]
    ) -> Dict[Union[int, str], float]:
        return compute_output_length_ranks(requests)


class Opt125mLTRRanker:
    """Inference-time output-length ranker backed by ``nvmmonkey/opt125m-ltr-ranker``.

    The underlying checkpoint uses ``facebook/opt-125m`` with masked-mean
    pooling and a ``Linear(768 -> 1)`` scoring head trained with ListMLE on
    ``LMSYS-Chat-1M``. Its raw scalar scores satisfy:
    **higher score => shorter expected output**.

    This wrapper negates those scores when converting to normalized ranks in
    ``[0.0, 1.0]`` so that ``0.0`` represents the shortest expected output and
    ``1.0`` represents the longest expected output, matching ``TriageKernel``
    and ``dqn_ranked``.
    """

    def __init__(
        self,
        repo_id: str = DEFAULT_LTR_REPO_ID,
        *,
        base_model_id: str = DEFAULT_LTR_BASE_MODEL,
        max_length: int = 512,
        batch_size: int = 16,
        device: Optional[str] = None,
        local_dir: Optional[Union[str, Path]] = None,
        rolling_window: int = 256,
    ) -> None:
        self.repo_id = repo_id
        self.base_model_id = base_model_id
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self._requested_device = device
        self._local_dir = None if local_dir is None else Path(local_dir)
        self._rolling_scores: deque[float] = deque(maxlen=max(2, int(rolling_window)))
        self._model = None
        self._tokenizer = None
        self._device: Optional[str] = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            import torch
            from huggingface_hub import snapshot_download
            from safetensors.torch import load_file
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional heavy deps
            raise ImportError(
                "Opt125mLTRRanker requires torch, transformers, huggingface_hub, and "
                "safetensors. Install them with: pip install -e '.[ranker]'"
            ) from exc

        repo_dir = (
            self._local_dir
            if self._local_dir is not None
            else Path(snapshot_download(self.repo_id))
        )
        modeling_path = repo_dir / "modeling_opt_ranker.py"
        weights_path = repo_dir / "model.safetensors"
        if not modeling_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(
                f"Expected modeling_opt_ranker.py and model.safetensors in {repo_dir}"
            )

        spec = importlib.util.spec_from_file_location("modeling_opt_ranker", str(modeling_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load module spec from {modeling_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        if self._requested_device is None:
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = self._requested_device

        model = module.build_ranker(self.base_model_id)
        model.load_state_dict(load_file(str(weights_path)))
        model.to(resolved_device)
        model.eval()

        tokenizer = AutoTokenizer.from_pretrained(str(repo_dir))
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        self._model = model
        self._tokenizer = tokenizer
        self._device = resolved_device

    def load(self) -> "Opt125mLTRRanker":
        """Eagerly download/load the ranker weights and tokenizer."""
        self._ensure_loaded()
        return self

    @property
    def device(self) -> str:
        self._ensure_loaded()
        assert self._device is not None
        return self._device

    def score_prompts(self, prompts: Sequence[str]) -> List[float]:
        """Return raw LTR scalar scores for *prompts* (higher => shorter output)."""
        if not prompts:
            return []
        self._ensure_loaded()
        import torch

        assert self._model is not None and self._tokenizer is not None and self._device is not None
        scores: List[float] = []
        for start in range(0, len(prompts), self.batch_size):
            batch = list(prompts[start : start + self.batch_size])
            encoded = self._tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            input_ids = encoded["input_ids"].to(self._device)
            attention_mask = encoded["attention_mask"].to(self._device)
            with torch.no_grad():
                out = self._model(input_ids, attention_mask)
            flat = out.detach().cpu().reshape(-1).tolist()
            scores.extend(float(v) for v in flat)
        return scores

    def rank_prompts(self, prompts: Sequence[str]) -> List[float]:
        """Return normalized output-length ranks in ``[0.0, 1.0]`` (0=shortest, 1=longest)."""
        scores = self.score_prompts(prompts)
        ranks_map = scores_to_normalized_ranks(
            {idx: score for idx, score in enumerate(scores)},
            higher_means_shorter=True,
        )
        return [ranks_map[idx] for idx in range(len(prompts))]

    def score_and_rank_online(self, prompt: str) -> Tuple[float, float]:
        """Score one arriving prompt and return ``(raw_score, normalized_rank)``
        against the rolling buffer of previously seen scores."""
        score = self.score_prompts([prompt])[0]
        self._rolling_scores.append(score)
        n = len(self._rolling_scores)
        if n <= 1:
            return score, 0.5
        oriented = sorted(-s for s in self._rolling_scores)
        val = -score
        lo = bisect_left(oriented, val)
        hi = bisect_right(oriented, val)
        mid_rank = lo + 0.5 * (hi - lo - 1)
        return score, float(mid_rank / (n - 1))

    def score_requests(
        self, requests: Sequence[Request]
    ) -> Dict[Union[int, str], float]:
        """Return raw LTR scalar scores keyed by ``request_id`` (higher => shorter output)."""
        if not requests:
            return {}
        missing = [r.request_id for r in requests if not r.prompt]
        if missing:
            raise ValueError(
                f"Opt125mLTRRanker requires non-empty Request.prompt text; "
                f"missing prompts for request_ids: {missing[:5]}"
            )
        prompts = [str(r.prompt) for r in requests]
        scores = self.score_prompts(prompts)
        return {r.request_id: score for r, score in zip(requests, scores)}

    def rank_requests(
        self, requests: Sequence[Request]
    ) -> Dict[Union[int, str], float]:
        """Score all *requests* by their ``.prompt`` text and map to ``[0.0, 1.0]`` ranks."""
        if not requests:
            return {}
        scores_by_id = self.score_requests(requests)
        return scores_to_normalized_ranks(scores_by_id, higher_means_shorter=True)


__all__ = [
    "DEFAULT_LTR_BASE_MODEL",
    "DEFAULT_LTR_REPO_ID",
    "Opt125mLTRRanker",
    "OracleOutputLengthRanker",
    "OutputLengthRanker",
    "kendall_tau",
    "scores_to_normalized_ranks",
    "spearman_rho",
]
