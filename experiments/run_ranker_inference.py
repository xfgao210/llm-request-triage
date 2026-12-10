"""Run inference-time output-length ranking with nvmmonkey/opt125m-ltr-ranker on BurstGPT-modeled prompts."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Union

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from llm_triage.evaluation import EvaluationConfig, evaluate_policy_matrix
from llm_triage.rl import (
    ActionMaskConfig,
    ObservationConfig,
    Opt125mLTRRanker,
    OracleOutputLengthRanker,
    RLPolicyCallback,
    kendall_tau,
    spearman_rho,
)
from llm_triage.rl.dqn import DQN
from llm_triage.scheduling import baseline_schedulers
from llm_triage.simulation import HardwareConfig, ServiceProfile, SimulatorExecutor
from llm_triage.workload.burstgpt_prompts import (
    DEFAULT_SAMPLE_PROMPTS_PATH,
    build_prompt_workload,
    load_sample_prompts,
)


def run_ranker_inference(
    *,
    prompts_path: Union[str, Path] = DEFAULT_SAMPLE_PROMPTS_PATH,
    repo_id: str = "nvmmonkey/opt125m-ltr-ranker",
    device: Optional[str] = None,
    ranked_checkpoint: Optional[Union[str, Path]] = None,
    baseline_checkpoint: Optional[Union[str, Path]] = None,
    target_rps: float = 4.0,
    slo_s: float = 5.0,
    repeats: int = 4,
    burst_simultaneous: bool = False,
) -> Dict[str, object]:
    """Score BurstGPT-modeled prompts with ``Opt125mLTRRanker`` and optionally run triage simulation.

    Returns a dictionary containing:
    - ``ranking_rows``: per-prompt raw ranker score, predicted normalized rank
      in ``[0.0, 1.0]`` (``0.0`` = shortest, ``1.0`` = longest), oracle rank,
      and prompt metadata.
    - ``metrics``: Kendall's tau and Spearman's rho for both ``Opt125mLTRRanker``
      and naive ``input_tokens`` ranking, plus wall-clock scoring latency.
    - ``simulation_rows``: paired policy comparison on the prompt burst when a
      trained checkpoint is provided (or auto-discovered).
    """
    samples = load_sample_prompts(prompts_path)
    ranker = Opt125mLTRRanker(repo_id=repo_id, device=device).load()

    prompts = [s.prompt for s in samples]
    t0 = time.perf_counter()
    raw_scores = ranker.score_prompts(prompts)
    scoring_s = time.perf_counter() - t0

    requests_single, _ = build_prompt_workload(samples, target_rps=target_rps, slo_s=slo_s, repeats=1)
    pred_ranks = ranker.rank_requests(requests_single)
    oracle_ranks = OracleOutputLengthRanker().rank_requests(requests_single)

    expected_outs = [float(s.expected_output_tokens) for s in samples]
    approx_ins = [float(s.approx_input_tokens) for s in samples]
    pred_rank_list = [pred_ranks[s.prompt_id] for s in samples]
    oracle_rank_list = [oracle_ranks[s.prompt_id] for s in samples]

    ranking_rows: List[Dict[str, object]] = []
    for sample, raw_score, pred_rank, oracle_rank in zip(
        samples, raw_scores, pred_rank_list, oracle_rank_list
    ):
        ranking_rows.append(
            dict(
                prompt_id=sample.prompt_id,
                archetype=sample.archetype,
                category=sample.category,
                approx_input_tokens=sample.approx_input_tokens,
                expected_output_tokens=sample.expected_output_tokens,
                opt125m_raw_score=raw_score,
                predicted_output_rank=pred_rank,
                oracle_output_rank=oracle_rank,
            )
        )
    ranking_rows.sort(key=lambda r: float(r["predicted_output_rank"]))

    metrics = dict(
        num_prompts=len(samples),
        ranker_repo_id=repo_id,
        device=ranker.device,
        scoring_time_s=scoring_s,
        ms_per_prompt=1000.0 * scoring_s / max(1, len(samples)),
        opt125m_kendall_tau=kendall_tau(pred_rank_list, expected_outs),
        opt125m_spearman_rho=spearman_rho(pred_rank_list, expected_outs),
        input_length_kendall_tau=kendall_tau(approx_ins, expected_outs),
        input_length_spearman_rho=spearman_rho(approx_ins, expected_outs),
    )

    simulation_rows: List[Dict[str, object]] = []
    ranked_ckpt_path = None if ranked_checkpoint is None else Path(ranked_checkpoint)
    base_ckpt_path = None if baseline_checkpoint is None else Path(baseline_checkpoint)
    if ranked_ckpt_path is not None and ranked_ckpt_path.is_file():
        requests_sim, horizon_s = build_prompt_workload(
            samples,
            target_rps=target_rps,
            slo_s=slo_s,
            repeats=repeats,
            burst_simultaneous=burst_simultaneous,
        )
        hardware = HardwareConfig(
            gpu_name="inference-kv-stress-4096-tokens",
            max_batch_size=4,
            kv_block_size=16,
            kv_total_blocks=256,
        )
        profile = ServiceProfile()
        decisions = dict(defer_retry_s=0.25, max_defers=5)
        ranked_model, _ = DQN.load(ranked_ckpt_path)

        # Precompute prompt->rank mapping once to avoid rescoring duplicate repeats
        base_prompt_scores = dict(zip(prompts, raw_scores))

        class _CachedOpt125mRanker:
            def rank_requests(self, reqs):
                from llm_triage.rl.ranker import scores_to_normalized_ranks
                return scores_to_normalized_ranks(
                    {r.request_id: base_prompt_scores[str(r.prompt)] for r in reqs},
                    higher_means_shorter=True,
                )

        policies = baseline_schedulers()
        if base_ckpt_path is not None and base_ckpt_path.is_file():
            base_model, _ = DQN.load(base_ckpt_path)
            policies["dqn"] = RLPolicyCallback(
                base_model,
                observation_config=ObservationConfig(
                    preset="full", horizon_s=horizon_s, max_defers=decisions["max_defers"]
                ),
                mask_config=ActionMaskConfig(
                    max_defers=decisions["max_defers"] - 1, defer_retry_s=decisions["defer_retry_s"]
                ),
                invalid_action_mode="raise",
            )

        ranked_obs = ObservationConfig(
            preset="full_ranked",
            horizon_s=horizon_s,
            max_defers=decisions["max_defers"],
            include_output_length_rank=True,
        )
        ranked_mask = ActionMaskConfig(
            max_defers=decisions["max_defers"] - 1,
            defer_retry_s=decisions["defer_retry_s"],
        )
        policies["dqn_ranked_opt125m"] = RLPolicyCallback(
            ranked_model,
            observation_config=ranked_obs,
            mask_config=ranked_mask,
            candidate_selector="output_length_rank",
            output_length_ranker=_CachedOpt125mRanker(),
            invalid_action_mode="raise",
        )
        policies["dqn_ranked_oracle"] = RLPolicyCallback(
            ranked_model,
            observation_config=ranked_obs,
            mask_config=ranked_mask,
            candidate_selector="output_length_rank",
            rank_by_output_length=True,
            invalid_action_mode="raise",
        )

        executor = SimulatorExecutor(
            requests_sim,
            hardware,
            profile,
            estimated_output_tokens=109.607,
            **decisions,
        )
        eval_results = evaluate_policy_matrix(
            policies, executor, EvaluationConfig(measurement_window_s=horizon_s)
        )
        for name, res in eval_results.items():
            simulation_rows.append(
                dict(
                    policy=name,
                    arrivals=res.summary["arrivals"],
                    slo_met=res.summary["slo_met"],
                    slo_attainment=res.summary["slo_attainment"],
                    drop_rate=res.summary["drop_rate"],
                    window_goodput_rps=res.summary["window_goodput_rps"],
                    p95_ttft_s=res.summary["p95_ttft_s"],
                )
            )

    return dict(
        ranking_rows=ranking_rows,
        metrics=metrics,
        simulation_rows=simulation_rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_SAMPLE_PROMPTS_PATH)
    parser.add_argument("--repo-id", default="nvmmonkey/opt125m-ltr-ranker")
    parser.add_argument("--device", default=None)
    parser.add_argument("--ranked-checkpoint", type=Path, default=None)
    parser.add_argument("--baseline-checkpoint", type=Path, default=None)
    parser.add_argument("--target-rps", type=float, default=4.0)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()

    out = run_ranker_inference(
        prompts_path=args.prompts,
        repo_id=args.repo_id,
        device=args.device,
        ranked_checkpoint=args.ranked_checkpoint,
        baseline_checkpoint=args.baseline_checkpoint,
        target_rps=args.target_rps,
        repeats=args.repeats,
    )
    m = out["metrics"]
    print(f"Loaded {m['ranker_repo_id']} on {m['device']} ({m['scoring_time_s']:.3f}s, {m['ms_per_prompt']:.1f} ms/prompt)")
    print(f"OPT-125M LTR Ranker -> Kendall tau = {m['opt125m_kendall_tau']:.3f}, Spearman rho = {m['opt125m_spearman_rho']:.3f}")
    print(f"Naive input_tokens  -> Kendall tau = {m['input_length_kendall_tau']:.3f}, Spearman rho = {m['input_length_spearman_rho']:.3f}")
    print("\nRanked prompts (shortest predicted output -> longest predicted output):")
    for row in out["ranking_rows"]:
        print(
            f"  {row['prompt_id']} [{row['archetype']:17s}] "
            f"in~{row['approx_input_tokens']:3d} exp_out~{row['expected_output_tokens']:3d} | "
            f"score={row['opt125m_raw_score']:+.3f} pred_rank={row['predicted_output_rank']:.3f} "
            f"oracle_rank={row['oracle_output_rank']:.3f}"
        )
    if out["simulation_rows"]:
        print("\nEnd-to-end inference triage comparison:")
        for row in out["simulation_rows"]:
            print(
                f"  {row['policy']:20s} attainment={row['slo_attainment']:.2%} "
                f"drop={row['drop_rate']:.2%} goodput={row['window_goodput_rps']:.3f} rps "
                f"p95_ttft={row['p95_ttft_s']:.3f}s"
            )


if __name__ == "__main__":
    main()
