"""The deployment manifest ``evograd evaluate`` writes: a pure reading of an evaluation."""

from __future__ import annotations

from evograd.evaluation.protocol import DEPLOYMENT, deployment


def _row(speedup, low, **extra):
    return {"ok": True, "step_ms": 100.0 / speedup, "speedup": speedup,
            "ci95": {"low": low, "high": speedup + 0.01}, "peak_memory_ratio": 0.9, **extra}


def _case(level=2, accepted=True, single=None, **extra):
    case = {"task": "mlp", "level": level, "frequency": 28, "searched": True, "reason": None,
            "submitted": True, "program": "/p.py", "program_sha256": "abc",
            "gate1_payloads": "passed", "gate2_operator": "passed", "gate2_model": "passed",
            "gate3": "passed", "accepted": accepted, "executable": True,
            "tier2": {"eager": {"speedup": 1.5}}}
    if single is not None:
        case["tier3_single_site"] = {**single, "cuda_graph": _row(0.9, 0.89)}
    return {**case, **extra}


def _evaluation(cases, combination):
    return {"protocol": "p", "model": "m", "workload": {}, "corpus": {}, "environment": {},
            "settings": {"combination_rule": "rule"}, "cases": cases,
            "tier3": {"baselines": {"eager": {"ok": True, "cuda_graph": {"ok": True}}},
                      "combination": combination}}


def test_the_manifest_lists_the_combination_and_why_the_other_sites_stay_native():
    cases = {
        "mlp/a": _case(single=_row(1.2, 1.15), site="mlp"),
        "norm/a": _case(single=_row(1.0, 0.98)),
        "attn/a": _case(accepted=False, gate2_operator="failed", single=_row(1.3, 1.2)),
        "loss/a": {"task": "loss", "level": 2, "searched": True, "reason": None, "submitted": False},
        "act/a": _case(level=1),
        "old/a": _case(single=_row(1.4, 1.3), searched=False, reason="not_time_max_config"),
    }
    combination = {"cases": ["mlp/a"], "accepted": True, "patch_set": ["mlp"],
                   "gate2_model": "passed", "gate3": "passed",
                   "tier3": {**_row(1.2, 1.15), "cuda_graph": _row(0.9, 0.89)},
                   "speedup_vs_torch_compile": 0.8, "cuda_graph_speedup_vs_torch_compile": 0.5}
    manifest = deployment(_evaluation(cases, combination))
    assert manifest["schema"] == DEPLOYMENT and manifest["status"] == "deployable"
    (kernel,) = manifest["kernels"]
    assert kernel["case_id"] == "mlp/a" and kernel["site"] == "mlp"
    assert kernel["program_sha256"] == "abc" and kernel["calls_per_step"] == 28
    assert kernel["gates"]["gate3"] == "passed" and kernel["tier2_speedup"] == 1.5
    # The eagerly launched step is what the manifest reports, not the CUDA-graph replay.
    assert kernel["tier3_single_site"]["speedup"] == 1.2
    assert "execution" not in manifest["combination"]
    assert manifest["combination"]["speedup"] == 1.2
    assert manifest["combination"]["speedup_vs_torch_compile"] == 0.8
    assert manifest["combination"]["patch_set"] == ["mlp"]
    # Level-2 benchmark rows only; each with the reason its site keeps the model's computation.
    assert set(manifest["native"]) == {"norm/a", "attn/a", "loss/a"}
    assert manifest["native"]["norm/a"].startswith("no supported training speedup")
    assert manifest["native"]["attn/a"] == "rejected by gate2_operator"
    assert manifest["native"]["loss/a"] == "no submission"


def test_an_incomplete_gate_is_not_reported_as_a_rejection():
    cases = {"mlp/a": _case(accepted=False, gate2_model="incomplete", gate3="skipped"),
             "attn/a": _case(accepted=False, gate2_model="incomplete", gate3="failed")}
    manifest = deployment(_evaluation(cases, {"cases": [], "accepted": False,
                                              "empty": "no Level-2 candidate was selected"}))
    assert manifest["native"]["mlp/a"] == "gate2_model incomplete"
    # A failure outranks incompleteness.
    assert manifest["native"]["attn/a"] == "rejected by gate3"


def test_the_manifests_status_follows_the_combination():
    cases = {"mlp/a": _case(single=_row(1.2, 1.15))}
    selected = {"cases": ["mlp/a"], "tier3": {**_row(1.2, 1.15), "cuda_graph": _row(0.9, 0.89)}}
    assert deployment(_evaluation(cases, {**selected, "accepted": False,
                                          "gate3": "failed"}))["status"] == "rejected"
    empty = deployment(_evaluation(cases, {"cases": [], "accepted": False,
                                           "empty": "no Level-2 candidate was selected"}))
    assert empty["status"] == "empty" and empty["kernels"] == [] and "mlp/a" in empty["native"]
    assert deployment(_evaluation(cases, {"cases": ["mlp/a"], "accepted": False,
                                          "not_applicable": "no gates"}))["status"] == "not_applicable"
    # An operator-level or suspended evaluation never reached the combination.
    unfinished = deployment({"model": "m", "cases": cases, "tier3": {"not_run": "operator level"}})
    assert unfinished["status"] == "not_evaluated" and unfinished["combination"] is None
