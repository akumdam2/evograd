#!/usr/bin/env python3
"""evograd on an adbench-tools task: a seed frontend, then OpenEvolve.

    python candidates/evograd/run.py --task TASK --run-dir RUN --budget 30 [--frontend d]

1. The seed, at the task's exact configuration (``--frontend``):
   - ``d`` (default), ``a``, ``b``: ``evograd seed d|a|b --pack`` with the task's
     grant (``_common.pipeline_seed``). D is the compiler-derived seed: Inductor's
     forward and backward kernels, its library calls through the granted
     primitives, and the partitioner's saved tensors, merged into one editable
     pair. Only A calls a model. With ``--fallback-unified``, a case that gets no
     accepted seed this way is seeded by ``unified`` in the same run, and from
     then on runs as ``--frontend unified`` would; ``<run>/seed_a|b|d`` keeps the
     failed frontend's output.
   - ``unified``: ``evograd seed unified`` -- the same ``select_workload`` call the
     task pack made, so the seed's scoped declaration is the task's. Its library
     calls are fixed outside the evolve block by the unified contract.
2. ``evograd evolve`` -- ``evograd.evolve.run.run_evolve`` -- on that seed with the
   task's model/endpoint, every evaluated program archived, and the code outside
   the seed's evolve block held fixed (a unified seed's contract, which also pins
   its library call sites; for A, B and D that code alone). For A, B and D the
   system message documents the task's grant, which is also the run's ceiling.
3. The final measurement shared by every agent, with that contract.

The shared proxy caps actual model requests at ``budget``, including retries and
A's seed synthesis. Evolution's native iteration limit is what synthesis left.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

AGENT = "evograd"
FRONTENDS = _common.FRONTENDS


def main(argv: list[str] | None = None) -> int:
    p = _common.parser(__doc__)
    p.add_argument("--frontend", choices=FRONTENDS, default=_common.DEFAULT_FRONTEND)
    p.add_argument("--fallback-unified", action="store_true",
                   help="if --frontend a|b|d gives no accepted seed, seed with unified in the "
                        "same run; the requests it spent stay counted")
    p.add_argument("--scoring", default=None, help="default: the task's scoring policy")
    p.add_argument("--eval-timeout", type=int, default=180,
                   help="unified seed acceptance timeout, as `evograd seed unified`")
    args = p.parse_args(argv)
    task, ledger = _common.start(args, AGENT, {
        "frontend": args.frontend, "fallback_unified": args.fallback_unified,
        "backend": "openevolve", "iterations": args.budget,
    })

    from evograd.evolve.run import run_evolve
    from evograd.pipelines.unified.contract import CONTRACT_FILE

    spec = task.spec
    frontend, extra = args.frontend, {}
    if frontend != "unified":
        seed = _common.pipeline_seed(task, ledger, args)
        failure = ledger.root / "seed.log"
        if seed is None and args.fallback_unified:
            # unified_seed writes <run>/seed.
            if (ledger.root / "seed").exists():
                (ledger.root / "seed").rename(ledger.root / f"seed_{frontend}")
            frontend, extra["seed_fallback_reason"] = "unified", str(failure)
    if frontend == "unified":
        seed = _common.unified_seed(task, ledger, eval_timeout=args.eval_timeout)
        failure = ledger.root / "seed" / "failure.json"
    extra["seed_frontend"] = frontend
    if seed is None:
        return _common.finish(args, task, ledger, None, status="seed_failed", failure=str(failure),
                              **extra)

    granted = task.allowed_primitives if frontend != "unified" else ()
    seed_requests = args._budget_proxy.calls_used
    iterations = args.budget - seed_requests
    extra.update({"seed": str(seed), "seed_requests": seed_requests, "iterations": iterations})
    if iterations < 1:
        return _common.finish(args, task, ledger, seed, contract=seed.parent / CONTRACT_FILE,
                              **extra)
    evolve_dir = ledger.root / "evolve"
    best = evolve_dir / "evolved_best_program.py"
    contract = evolve_dir / CONTRACT_FILE
    rc = 1
    try:
        rc = run_evolve(
            task, seed_path=seed, output_dir=evolve_dir,
            scoring=args.scoring or spec["scoring"], iterations=iterations,
            save_best_to=best, primary_model=args.model, secondary_model=args.model,
            api_base=args.api_base, performance_baseline=spec["performance_baseline"],
            save_programs=True, allowed_primitives=granted, pin_fixed_code=True,
        )
    except Exception:
        if not _common.budget_exhausted(args):
            raise
    finally:
        _common.import_evaluations_from_archive(ledger, evolve_dir / "programs", "openevolve")
    contract = contract if contract.is_file() else None  # absent if evolve failed early
    if _common.budget_exhausted(args):
        return _common.finish(args, task, ledger, _common.best_evaluated(ledger, seed),
                              contract=contract, **extra)
    if rc != 0 or not best.is_file():
        return _common.finish(args, task, ledger, None, status="evolve_failed", **extra)
    return _common.finish(args, task, ledger, best, contract=contract, **extra)


if __name__ == "__main__":
    raise SystemExit(main())
