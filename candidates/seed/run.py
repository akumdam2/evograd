#!/usr/bin/env python3
"""evograd's frontend alone: the unified seed, with no evolution and no LLM.

    python candidates/seed/run.py --task TASK --run-dir RUN

The program evograd's search starts from, submitted as it is. It is the
no-LLM check of the benchmark pipeline (task pack -> run directory ->
``evograd evaluate``) and the "frontend only" reference point beside the
agents. ``--budget``, ``--model`` and ``--api-base`` are accepted and ignored.
``--grant`` submits the seed ``openevolve/run.py --initial unified`` starts
from: the library calls run through the task's grant inside the evolve block,
with no unified contract. ``--frontend d`` submits pipeline D's seed instead
(the one ``openevolve/run.py --initial d`` starts from), and ``--program``
submits a given program unchanged -- for example the seed an
``--initial a`` run started from, which a model wrote and so cannot be redrawn.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

AGENT = "seed"


def main(argv: list[str] | None = None) -> int:
    p = _common.parser(__doc__)
    p.add_argument("--eval-timeout", type=int, default=180,
                   help="seed acceptance timeout, as `evograd seed unified`")
    p.add_argument("--grant", action="store_true",
                   help="run the library calls through the task's grant inside the evolve block")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--frontend", choices=("unified", "d"), default="unified",
                        help="d: pipeline D's seed, with the task's grant")
    source.add_argument("--program", type=Path, default=None,
                        help="submit this program unchanged instead of synthesizing a seed")
    args = p.parse_args(argv)
    if args.program is not None:
        program = args.program.resolve()
        if not program.is_file():
            raise SystemExit(f"{program} is not a file")
        task, ledger = _common.start(args, AGENT, {"frontend": None, "backend": None,
                                                   "llm_calls": 0, "program": str(program)})
        copy = ledger.root / "program.py"
        copy.write_bytes(program.read_bytes())
        return _common.finish(args, task, ledger, copy, contract=None,
                              program_sha256=hashlib.sha256(copy.read_bytes()).hexdigest())
    task, ledger = _common.start(args, AGENT, {"frontend": args.frontend, "backend": None,
                                               "llm_calls": 0, "grant": args.grant})
    if args.frontend == "d":
        seed = _common.pipeline_seed(task, ledger, "d")
        if seed is None:
            return _common.finish(args, task, ledger, None, status="seed_failed",
                                  failure=str(ledger.root / "seed.log"))
        return _common.finish(args, task, ledger, seed, contract=None)
    seed = _common.unified_seed(task, ledger, eval_timeout=args.eval_timeout,
                                allowed_primitives=task.allowed_primitives if args.grant else None)
    if seed is None:
        return _common.finish(args, task, ledger, None, status="seed_failed",
                              failure=str(ledger.root / "seed" / "failure.json"))
    return _common.finish(args, task, ledger, seed, contract=None if args.grant else
                          ledger.root / "seed" / "unified_contract.json")


if __name__ == "__main__":
    raise SystemExit(main())
