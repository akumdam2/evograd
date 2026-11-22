#!/usr/bin/env python3
"""evograd's seed synthesizer alone: the seed, with no evolution and no LLM.

    python candidates/seed/run.py --task TASK --run-dir RUN [--frontend d]

The program a search starts from, submitted as it is: ``<run>/seed/`` holds the
seed artifact and the contract that pins the code outside its evolve block, which
is what ``--initial-program`` of the evolver drivers takes. It is also the no-LLM
check of the pipeline (task pack -> run directory -> ``evograd evaluate``) and the
"seed only" reference point beside the evolvers. ``--frontend`` is ``d`` (the
compiler-derived seed, default), ``b`` or ``unified``; A calls a model and is
run by ``candidates/evograd/run.py``. ``--budget``, ``--model`` and ``--api-base``
are accepted and ignored.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

AGENT = "seed"


def main(argv: list[str] | None = None) -> int:
    p = _common.parser(__doc__)
    p.add_argument("--frontend", choices=[f for f in _common.FRONTENDS if f != "a"],
                   default=_common.DEFAULT_FRONTEND)
    p.add_argument("--eval-timeout", type=int, default=180,
                   help="unified seed acceptance timeout, as `evograd seed unified`")
    args = p.parse_args(argv)
    task, ledger = _common.start(args, AGENT, {"frontend": args.frontend, "backend": None,
                                               "llm_calls": 0})
    if args.frontend == "unified":
        seed = _common.unified_seed(task, ledger, eval_timeout=args.eval_timeout)
        failure = ledger.root / "seed" / "failure.json"
    else:
        seed = _common.pipeline_seed(task, ledger, args)
        failure = ledger.root / "seed.log"
    if seed is None:
        return _common.finish(args, task, ledger, None, status="seed_failed", failure=str(failure),
                              seed_frontend=args.frontend)
    from evograd.pipelines.unified.contract import CONTRACT_FILE

    return _common.finish(args, task, ledger, seed, seed_frontend=args.frontend,
                          contract=seed.parent / CONTRACT_FILE)


if __name__ == "__main__":
    raise SystemExit(main())
