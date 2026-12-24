"""CPU pytest suite for Dory2.0 offline depth-cascade router (F2)."""

from __future__ import annotations

import ast
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from lib import dory2_router as router

ROOT = Path(__file__).resolve().parent.parent


def _make_record(
    *,
    task_id: str,
    loops: int,
    passed: bool,
    content: str,
    seed: int = 0,
    benchmark: str = "humaneval_plus",
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
    reasoning_tokens: int | None = 20,
    elapsed_s: float = 1.0,
    truncated: bool = False,
    empty: bool = False,
    kv_mode: str = "per_loop",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "task_id": task_id,
        "benchmark": benchmark,
        "arm": f"dory2_k{loops}_{kv_mode}",
        "seed": seed,
        "passed": passed,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "elapsed_s": elapsed_s,
        "truncated": truncated,
        "empty": empty,
        "model": router.DORY2_MODEL_ID,
        "loops": loops,
        "kv_mode": kv_mode,
        "content": content,
    }
    if extra:
        rec.update(extra)
    return rec


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


class TestDory2LayerMath:
    def test_effective_layers_from_official_config(self) -> None:
        # 14 input + 24*K recurrent + 14 output (config sha d6a003a079...)
        assert router.effective_layers(1) == 52
        assert router.effective_layers(2) == 76
        assert router.effective_layers(3) == 100
        assert router.effective_layers(4) == 124
        assert router.layer_multiplier(1) == pytest.approx(1.0)
        assert router.layer_multiplier(2) == pytest.approx(76.0 / 52.0)
        assert router.layer_multiplier(4) == pytest.approx(124.0 / 52.0)

    def test_invalid_loop_count_rejected(self) -> None:
        with pytest.raises(ValueError):
            router.effective_layers(0)
        with pytest.raises(ValueError):
            router.effective_layers(5)


class TestObservableSignals:
    def test_ignores_broken_draft_inside_think_block(self) -> None:
        content = (
            "<think>\nDraft:\n```python\ndef broken(\n```\nFix it.\n</think>\n"
            "```python\ndef add(a, b):\n    return a + b\n```\n"
        )
        obs = router.to_observable(_make_record(task_id="t1", loops=1, passed=True, content=content))
        sig = router.extract_signals(obs)
        assert not sig.empty
        assert not sig.truncated
        assert not sig.has_unclosed_think
        assert not sig.has_unclosed_fence
        assert sig.has_code_block
        assert sig.python_syntax_valid
        assert sig.has_python_def
        assert sig.reasoning_ratio == pytest.approx(20 / 50)

    def test_detects_unclosed_think_and_fence(self) -> None:
        obs_think = router.to_observable(
            _make_record(task_id="t1", loops=1, passed=False, content="<think>still thinking...")
        )
        sig_think = router.extract_signals(obs_think)
        assert sig_think.has_unclosed_think
        assert sig_think.truncated
        assert sig_think.empty

        obs_fence = router.to_observable(
            _make_record(
                task_id="t2",
                loops=1,
                passed=False,
                content="<think>ok</think>\n```python\ndef foo():\n    return 1",
            )
        )
        sig_fence = router.extract_signals(obs_fence)
        assert sig_fence.has_unclosed_fence
        assert sig_fence.truncated
        assert not sig_fence.has_code_block

    def test_bare_prose_word_not_treated_as_valid_python(self) -> None:
        obs = router.to_observable(
            _make_record(task_id="t1", loops=1, passed=False, content="<think>hmm</think>\nSorry")
        )
        sig = router.extract_signals(obs)
        assert not sig.has_code_block
        assert not sig.python_syntax_valid

    def test_raw_unfenced_python_function_accepted_when_code_block_not_required(self) -> None:
        obs = router.to_observable(
            _make_record(
                task_id="t1",
                loops=1,
                passed=True,
                content="<think>done</think>\ndef square(x):\n    return x * x\n",
            )
        )
        dec_default = router.should_escalate(obs, router.POLICY_PRESETS["syntax_guard"])
        assert not dec_default.escalate

        dec_strict = router.should_escalate(obs, router.POLICY_PRESETS["strict_code"])
        assert dec_strict.escalate
        assert "missing_code_block" in dec_strict.reasons

    def test_never_executes_model_code(self) -> None:
        # Must parse via ast.parse only without running SystemExit or side effects.
        dangerous = "```python\nimport os\nraise SystemExit(99)\n```"
        obs = router.to_observable(
            _make_record(task_id="danger", loops=1, passed=False, content=dangerous)
        )
        sig = router.extract_signals(obs)
        assert sig.python_syntax_valid
        assert not sig.has_python_def

    def test_cost_and_ratio_thresholds(self) -> None:
        obs = router.to_observable(
            _make_record(
                task_id="long",
                loops=1,
                passed=True,
                content="```python\ndef f():\n    return 1\n```",
                completion_tokens=600,
                reasoning_tokens=570,
                elapsed_s=4.5,
            )
        )
        policy = router.CascadePolicy(
            name="budget_watch",
            max_completion_tokens=500,
            max_reasoning_ratio=0.90,
            max_elapsed_s=4.0,
        )
        dec = router.should_escalate(obs, policy)
        assert dec.escalate
        assert set(dec.reasons) == {
            "high_completion_tokens",
            "high_reasoning_ratio",
            "high_elapsed_s",
        }


class TestCascadeSimulationAndCosts:
    def _build_paired_k1_k2_k4(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        good_code = "<think>ok</think>\n```python\ndef solve(x):\n    return x + 1\n```"
        bad_syntax = "<think>ok</think>\n```python\ndef solve(x)\n    return x +\n```"
        trunc_out = "<think>still reasoning..."

        k1 = [
            # t1@s0: clean syntax at K1 -> early exit at K1 (passed=True)
            _make_record(
                task_id="t1", seed=0, loops=1, passed=True, content=good_code,
                prompt_tokens=100, completion_tokens=40, elapsed_s=0.8,
            ),
            # t2@s0: syntax error at K1 -> escalate to K2 (good syntax, passed=True)
            _make_record(
                task_id="t2", seed=0, loops=1, passed=False, content=bad_syntax,
                prompt_tokens=100, completion_tokens=60, elapsed_s=1.2,
            ),
            # t3@s1: truncated at K1 -> escalate to K2 (also truncated) -> escalate to K4 (passed=True)
            _make_record(
                task_id="t3", seed=1, loops=1, passed=False, content=trunc_out,
                prompt_tokens=100, completion_tokens=80, elapsed_s=1.5, truncated=True,
            ),
            # t4@s1: clean syntax at K1 -> early exit at K1 even though passed=False (no oracle!)
            _make_record(
                task_id="t4", seed=1, loops=1, passed=False, content=good_code,
                prompt_tokens=100, completion_tokens=50, elapsed_s=1.0,
            ),
        ]
        k2 = [
            _make_record(
                task_id="t1", seed=0, loops=2, passed=True, content=good_code,
                prompt_tokens=100, completion_tokens=30, elapsed_s=1.1,
            ),
            _make_record(
                task_id="t2", seed=0, loops=2, passed=True, content=good_code,
                prompt_tokens=100, completion_tokens=35, elapsed_s=1.3,
            ),
            _make_record(
                task_id="t3", seed=1, loops=2, passed=False, content=trunc_out,
                prompt_tokens=100, completion_tokens=70, elapsed_s=2.0, truncated=True,
            ),
            _make_record(
                task_id="t4", seed=1, loops=2, passed=True, content=good_code,
                prompt_tokens=100, completion_tokens=40, elapsed_s=1.4,
            ),
        ]
        k4 = [
            _make_record(
                task_id="t1", seed=0, loops=4, passed=True, content=good_code,
                prompt_tokens=100, completion_tokens=25, elapsed_s=2.0,
            ),
            _make_record(
                task_id="t2", seed=0, loops=4, passed=True, content=good_code,
                prompt_tokens=100, completion_tokens=25, elapsed_s=2.0,
            ),
            _make_record(
                task_id="t3", seed=1, loops=4, passed=True, content=good_code,
                prompt_tokens=100, completion_tokens=45, elapsed_s=2.5,
            ),
            _make_record(
                task_id="t4", seed=1, loops=4, passed=True, content=good_code,
                prompt_tokens=100, completion_tokens=30, elapsed_s=2.2,
            ),
        ]
        return k1, k2, k4

    def test_three_stage_cascade_accounting_includes_discarded_and_routing(self) -> None:
        k1, k2, k4 = self._build_paired_k1_k2_k4()
        report = router.simulate_cascade([k1, k2, k4], router.POLICY_PRESETS["syntax_guard"])

        cas = report["cascade"]
        assert report["stages"] == [1, 2, 4]
        assert cas["n_pairs"] == 4
        # Solved: t1 (K1), t2 (K2), t3 (K4); t4 exits at K1 with passed=False -> 3/4
        assert cas["n_solved"] == 3
        assert cas["pass_at_1"] == pytest.approx(0.75)
        assert cas["stage_exit_counts"] == {"K1": 2, "K2": 1, "K4": 1}
        assert cas["early_exit_rate"] == pytest.approx(0.5)
        assert cas["escalation_rate"] == pytest.approx(0.5)

        # Calls: t1=1, t2=2, t3=3, t4=1 => total=7, discarded=3
        assert cas["total_calls"] == 7
        assert cas["total_discarded_calls"] == 3

        # Completion tokens incl. discarded:
        # t1: 40; t2: 60+35=95; t3: 80+70+45=195; t4: 50 => sum=380 => mean=95.0
        assert cas["mean_completion_tokens"] == pytest.approx(95.0)
        # Discarded completion tokens: t2(60) + t3(80+70) = 210 => mean=52.5
        assert cas["mean_discarded_completion_tokens"] == pytest.approx(52.5)
        assert cas["discarded_completion_token_share"] == pytest.approx(210.0 / 380.0)

        # Layer-weighted completion tokens incl. discarded:
        expected_lw_total = (
            router.layer_weighted_tokens(40, 1)
            + router.layer_weighted_tokens(60, 1)
            + router.layer_weighted_tokens(35, 2)
            + router.layer_weighted_tokens(80, 1)
            + router.layer_weighted_tokens(70, 2)
            + router.layer_weighted_tokens(45, 4)
            + router.layer_weighted_tokens(50, 1)
        )
        assert cas["mean_layer_weighted_completion_tokens"] == pytest.approx(expected_lw_total / 4.0)

        # Elapsed time must include model time (incl. discarded) + routing time
        expected_model_elapsed = 0.8 + (1.2 + 1.3) + (1.5 + 2.0 + 2.5) + 1.0
        assert cas["mean_model_elapsed_s"] == pytest.approx(expected_model_elapsed / 4.0)
        assert cas["mean_routing_elapsed_s"] >= 0.0
        assert cas["mean_elapsed_s"] == pytest.approx(
            cas["mean_model_elapsed_s"] + cas["mean_routing_elapsed_s"]
        )

        # Per-seed breakdown: seed 0 has 2/2=1.0, seed 1 has 1/2=0.5
        assert report["per_seed"]["0"]["pass_at_1"] == pytest.approx(1.0)
        assert report["per_seed"]["1"]["pass_at_1"] == pytest.approx(0.5)
        assert cas["pass_at_1_seed_mean"] == pytest.approx(0.75)
        assert cas["pass_at_1_seed_std"] is not None

    def test_unpaired_records_dropped_or_strict_error(self) -> None:
        k1, k2, _ = self._build_paired_k1_k2_k4()
        k1_extra = k1 + [
            _make_record(task_id="orphan", seed=0, loops=1, passed=True, content="def f(): return 1")
        ]
        rep = router.simulate_cascade([k1_extra, k2], router.POLICY_PRESETS["syntax_guard"])
        assert rep["pairing"]["paired_count"] == 4
        assert rep["pairing"]["unpaired_dropped_count"] == 1

        with pytest.raises(ValueError, match="strict_pairing"):
            router.simulate_cascade(
                [k1_extra, k2], router.POLICY_PRESETS["syntax_guard"], strict_pairing=True
            )

    def test_duplicate_key_in_stage_raises(self) -> None:
        k1, k2, _ = self._build_paired_k1_k2_k4()
        with pytest.raises(ValueError, match="Duplicate"):
            router.simulate_cascade([k1 + [k1[0]], k2], router.POLICY_PRESETS["syntax_guard"])


class TestNoLeakage:
    def test_label_flip_invariance(self) -> None:
        good = "<think>ok</think>\n```python\ndef f(x):\n    return x\n```"
        bad = "<think>oops</think>\n```python\ndef f(x\n```"
        k1 = [
            _make_record(task_id="a", seed=0, loops=1, passed=True, content=good),
            _make_record(task_id="b", seed=0, loops=1, passed=False, content=good),
            _make_record(task_id="c", seed=1, loops=1, passed=True, content=bad),
            _make_record(task_id="d", seed=1, loops=1, passed=False, content="", empty=True),
        ]
        k4 = [
            _make_record(task_id="a", seed=0, loops=4, passed=False, content=good),
            _make_record(task_id="b", seed=0, loops=4, passed=True, content=good),
            _make_record(task_id="c", seed=1, loops=4, passed=True, content=good),
            _make_record(task_id="d", seed=1, loops=4, passed=True, content=good),
        ]
        for policy in router.POLICY_PRESETS.values():
            audit = router.audit_no_leakage([k1, k4], policy)
            assert audit["passed"], f"Leakage detected for {policy.name}: {audit['mismatches']}"
            assert audit["n_checked"] == 4

    def test_hidden_fields_stripped_from_observable(self) -> None:
        raw_a = _make_record(
            task_id="t1",
            loops=1,
            passed=True,
            content="```python\ndef f(): return 1\n```",
            extra={"hidden_tests": "assert False", "ground_truth": "FAIL", "eval_score": 0.0},
        )
        raw_b = _make_record(
            task_id="t1",
            loops=1,
            passed=False,
            content="```python\ndef f(): return 1\n```",
            extra={"hidden_tests": "assert True", "ground_truth": "PASS", "eval_score": 1.0},
        )
        obs_a = router.to_observable(raw_a)
        obs_b = router.to_observable(raw_b)
        assert obs_a == obs_b
        assert not hasattr(obs_a, "passed")
        assert not hasattr(obs_a, "hidden_tests")
        dec_a = router.should_escalate(obs_a, router.POLICY_PRESETS["strict_code"])
        dec_b = router.should_escalate(obs_b, router.POLICY_PRESETS["strict_code"])
        assert dec_a.escalate == dec_b.escalate
        assert dec_a.reasons == dec_b.reasons

    def test_batch_and_order_independence(self) -> None:
        good = "```python\ndef f(x):\n    return x\n```"
        bad = "```python\ndef f(:\n```"
        k1 = [
            _make_record(task_id="t1", seed=0, loops=1, passed=True, content=good),
            _make_record(task_id="t2", seed=0, loops=1, passed=False, content=bad),
            _make_record(task_id="t3", seed=1, loops=1, passed=True, content=good),
        ]
        k2 = [
            _make_record(task_id="t1", seed=0, loops=2, passed=True, content=good),
            _make_record(task_id="t2", seed=0, loops=2, passed=True, content=good),
            _make_record(task_id="t3", seed=1, loops=2, passed=False, content=good),
        ]
        policy = router.POLICY_PRESETS["syntax_guard"]
        rep_full = router.simulate_cascade([k1, k2], policy)
        rep_rev = router.simulate_cascade([list(reversed(k1)), list(reversed(k2))], policy)
        rep_single = router.simulate_cascade([[k1[1]], [k2[1]]], policy)

        by_key_full = {(d["seed"], d["task_id"]): d for d in rep_full["decisions"]}
        by_key_rev = {(d["seed"], d["task_id"]): d for d in rep_rev["decisions"]}
        for key in by_key_full:
            assert by_key_full[key]["loops"] == by_key_rev[key]["loops"]
            assert by_key_full[key]["escalated"] == by_key_rev[key]["escalated"]
        assert rep_single["decisions"][0]["loops"] == by_key_full[(0, "t2")]["loops"]
        assert rep_single["decisions"][0]["escalated"] == by_key_full[(0, "t2")]["escalated"]

    def test_static_ast_routing_functions_never_reference_passed(self) -> None:
        for fn in (router.extract_signals, router.should_escalate):
            tree = ast.parse(inspect.getsource(fn))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    assert node.attr != "passed", f"{fn.__name__} references .passed"
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    assert node.value != "passed", f"{fn.__name__} references 'passed'"


class TestCliEndToEnd:
    def test_cli_separate_stage_files_and_outputs(self, tmp_path: Path) -> None:
        good = "<think>ok</think>\n```python\ndef f(x):\n    return x\n```"
        bad = "<think>broken</think>\n```python\ndef f(:\n```"
        k1_path = tmp_path / "k1.jsonl"
        k4_path = tmp_path / "k4.jsonl"
        out_json = tmp_path / "report.json"
        out_dec = tmp_path / "decisions.jsonl"

        _write_jsonl(
            k1_path,
            [
                _make_record(task_id="t1", seed=0, loops=1, passed=True, content=good),
                _make_record(task_id="t2", seed=0, loops=1, passed=False, content=bad),
            ],
        )
        _write_jsonl(
            k4_path,
            [
                _make_record(task_id="t1", seed=0, loops=4, passed=True, content=good),
                _make_record(task_id="t2", seed=0, loops=4, passed=True, content=good),
            ],
        )

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.dory2_router",
                "--stage",
                str(k1_path),
                "--stage",
                str(k4_path),
                "--policy",
                "syntax_guard",
                "--strict-pairing",
                "--audit-leakage",
                "--output-json",
                str(out_json),
                "--output-decisions",
                str(out_dec),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "Leakage audit: PASSED" in proc.stdout

        summary = json.loads(out_json.read_text(encoding="utf-8"))
        assert summary["stages"] == [1, 4]
        assert summary["cascade"]["pass_at_1"] == pytest.approx(1.0)
        assert summary["cascade"]["total_discarded_calls"] == 1
        assert summary["leakage_audit"]["passed"] is True

        decisions = router.load_jsonl(out_dec)
        assert len(decisions) == 2
        assert decisions[0]["loops"] == 1
        assert decisions[1]["loops"] == 4
        assert decisions[1]["discarded_calls"] == 1

    def test_cli_combined_input_json_stdout(self, tmp_path: Path) -> None:
        good = "```python\ndef f():\n    return 1\n```"
        combined = tmp_path / "all.jsonl"
        _write_jsonl(
            combined,
            [
                _make_record(task_id="t1", seed=7, loops=1, passed=True, content=good),
                _make_record(task_id="t1", seed=7, loops=2, passed=True, content=good),
                _make_record(task_id="t1", seed=7, loops=4, passed=True, content=good),
            ],
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.dory2_router",
                "--input",
                str(combined),
                "--stages",
                "1,2,4",
                "--policy",
                "strict_code",
                "--json",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["stages"] == [1, 2, 4]
        assert payload["cascade"]["early_exit_rate"] == pytest.approx(1.0)

    def test_cascade_decisions_compatible_with_dory2_report(self, tmp_path: Path) -> None:
        from lib.dory2_report import build_report_from_files

        good = "<think>ok</think>\n```python\ndef f():\n    return 1\n```"
        bad = "<think>broken</think>\n```python\ndef f(:\n    pass\n```"
        meta = {
            "max_tokens": 2048,
            "temperature": 1.0,
            "top_p": 0.95,
            "thinking": True,
            "task_sha256": "abc123",
        }
        k1 = [
            _make_record(task_id="t1", seed=42, loops=1, passed=True, content=good, extra=meta),
            _make_record(task_id="t2", seed=42, loops=1, passed=False, content=bad, extra=meta),
        ]
        k2 = [
            _make_record(task_id="t1", seed=42, loops=2, passed=True, content=good, extra=meta),
            _make_record(task_id="t2", seed=42, loops=2, passed=True, content=good, extra=meta),
        ]
        rep = router.simulate_cascade([k1, k2], router.POLICY_PRESETS["syntax_guard"])
        fixed_path = tmp_path / "k2.jsonl"
        casc_path = tmp_path / "cascade.jsonl"
        _write_jsonl(fixed_path, k2)
        _write_jsonl(casc_path, rep["decisions"])

        cand_arm = rep["decisions"][0]["arm"]
        report = build_report_from_files(
            [fixed_path, casc_path], baseline=k2[0]["arm"], candidate=cand_arm, n_boot=100
        )
        sec = report["by_benchmark"][k2[0]["benchmark"]]
        assert sec["paired"]["n_pairs"] == 2
        assert sec["candidate_summary"]["loops_observed"] == [1, 2]
