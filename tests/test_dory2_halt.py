"""CPU pytest suite for Dory2.0 trainable post-output halting head (F2)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lib import dory2_halt as halt

ROOT = Path(__file__).resolve().parent.parent


class TestLayerCost28Plus24K:
    def test_effective_layers_and_cost_models(self) -> None:
        assert [halt.effective_layers(k) for k in (1, 2, 3, 4)] == [52, 76, 100, 124]
        # K1->K2: loop_delta adds 24L; probe_wasted adds 24+14=38L
        assert halt.expected_effective_layers(1.0, 1, 2, "loop_delta") == pytest.approx(52.0)
        assert halt.expected_effective_layers(0.0, 1, 2, "loop_delta") == pytest.approx(76.0)
        assert halt.expected_effective_layers(0.0, 1, 2, "probe_wasted") == pytest.approx(90.0)
        assert halt.layer_savings_vs_high(0.0, 1, 2, "probe_wasted") < 0.0
        # K1->K4: 52L -> 124L
        assert halt.expected_effective_layers(0.5, 1, 4, "loop_delta") == pytest.approx(88.0)

    def test_invalid_inputs_rejected(self) -> None:
        with pytest.raises(ValueError):
            halt.effective_layers(5)
        with pytest.raises(ValueError):
            halt.expected_effective_layers(0.5, k_low=2, k_high=2)
        with pytest.raises(ValueError):
            halt.expected_effective_layers(1.2, k_low=1, k_high=2)


class TestTaskSplitNoLeakage:
    def test_disjoint_tasks_across_train_val_test(self) -> None:
        traces = halt.make_synthetic_traces(n_tasks=25, tokens_per_task=10, seed=7)
        splits = halt.split_by_task(traces, val_frac=0.2, test_frac=0.2, seed=7)
        t_tr = {r["task_id"] for r in splits["train"]}
        t_va = {r["task_id"] for r in splits["val"]}
        t_te = {r["task_id"] for r in splits["test"]}
        assert t_tr and t_va and t_te
        assert t_tr.isdisjoint(t_va)
        assert t_tr.isdisjoint(t_te)
        assert t_va.isdisjoint(t_te)
        assert len(t_tr | t_va | t_te) == 25

    def test_train_only_normalization_no_test_leakage(self) -> None:
        traces = halt.make_synthetic_traces(n_tasks=18, tokens_per_task=8, seed=3)
        splits = halt.split_by_task(traces, val_frac=0.2, test_frac=0.2, seed=3)
        head_a = halt.fit_halt_head(splits["train"], epochs=120)
        # Perturb test features wildly; refitting on train must be bit-for-bit identical.
        for r in splits["test"]:
            r["features"] = [v * 1e6 + 999.0 for v in r["features"]]
        head_b = halt.fit_halt_head(splits["train"], epochs=120)
        assert head_a.weights == head_b.weights
        assert head_a.mean == head_b.mean
        assert head_a.std == head_b.std


class TestFitEvalAndMetrics:
    def test_trained_head_beats_prior_control_and_roundtrips(self, tmp_path: Path) -> None:
        traces = halt.make_synthetic_traces(n_tasks=40, tokens_per_task=20, dim=6, seed=11)
        splits = halt.split_by_task(traces, val_frac=0.2, test_frac=0.2, seed=11)
        head = halt.fit_halt_head(splits["train"], k_low=1, k_high=2, epochs=250)
        head.threshold = halt.select_threshold(splits["val"], head, min_agreement=0.92)

        ckpt = tmp_path / "halt_head.json"
        head.save(ckpt)
        reloaded = halt.HaltHead.load(ckpt)

        ev = halt.evaluate_head(splits["test"], reloaded, cost_model="loop_delta")
        assert ev["auroc"] is not None and ev["auroc"] > 0.80
        assert ev["brier"] < ev["control_prior_brier"]
        assert ev["log_loss"] < ev["control_prior_log_loss"]
        assert 0.0 <= ev["ece"] <= 1.0
        assert np.allclose(
            head.predict_proba(np.asarray([r["features"] for r in splits["test"]])),
            reloaded.predict_proba(np.asarray([r["features"] for r in splits["test"]])),
        )


class TestCliDemoFitEval:
    def test_cli_demo_and_fit_eval_pipeline(self, tmp_path: Path) -> None:
        # 1) Synthetic demo mode
        demo = subprocess.run(
            [sys.executable, "-m", "scripts.dory2_halt", "--mode", "demo", "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert demo.returncode == 0, demo.stderr
        demo_data = json.loads(demo.stdout)
        assert demo_data["mode"] == "demo"
        assert demo_data["synthetic"] is True
        assert demo_data["pilot_only"] is True
        assert demo_data["calibration_split"] == "val"
        assert demo_data["eval_split"] == "test"
        assert demo_data["eval"]["auroc"] > 0.75

        demo_uncalibrated = subprocess.run(
            [sys.executable, "-m", "scripts.dory2_halt", "--mode", "demo", "--val-frac", "0", "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert demo_uncalibrated.returncode == 0, demo_uncalibrated.stderr
        demo_uncalibrated_data = json.loads(demo_uncalibrated.stdout)
        assert demo_uncalibrated_data["calibration_split"] is None
        assert demo_uncalibrated_data["eval_split"] == "test"

        # 2) Fit + Eval on JSONL traces
        traces_path = tmp_path / "traces.jsonl"
        ckpt_path = tmp_path / "head.json"
        fit_report_path = tmp_path / "fit.json"
        report_path = tmp_path / "eval.json"
        with traces_path.open("w", encoding="utf-8") as fh:
            for row in halt.make_synthetic_traces(n_tasks=30, tokens_per_task=12, seed=5):
                fh.write(json.dumps(row) + "\n")

        fit_proc = subprocess.run(
            [
                sys.executable, "-m", "scripts.dory2_halt",
                "--mode", "fit",
                "--input", str(traces_path),
                "--checkpoint", str(ckpt_path),
                "--output-json", str(fit_report_path),
                "--k-low", "1", "--k-high", "4",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert fit_proc.returncode == 0, fit_proc.stderr
        assert "NOT real GPU wall-clock savings" in fit_proc.stdout
        assert "Calibration split: `val` | Eval split: `test`" in fit_proc.stdout
        assert ckpt_path.exists()
        fit_data = json.loads(fit_report_path.read_text(encoding="utf-8"))
        assert fit_data["calibration_split"] == "val"
        assert fit_data["eval_split"] == "test"

        eval_proc = subprocess.run(
            [
                sys.executable, "-m", "scripts.dory2_halt",
                "--mode", "eval",
                "--input", str(traces_path),
                "--checkpoint", str(ckpt_path),
                "--output-json", str(report_path),
                "--json",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert eval_proc.returncode == 0, eval_proc.stderr
        ev_data = json.loads(report_path.read_text(encoding="utf-8"))
        assert ev_data["calibration_split"] is None
        assert ev_data["eval_split"] == "input"
        assert ev_data["eval"]["k_low"] == 1
        assert ev_data["eval"]["k_high"] == 4
        assert ev_data["eval"]["n_tokens"] == 360


def _realistic_oracle_traces() -> list[dict]:
    """Deterministic multi-task/token trace fixture with oracle fields outside features."""
    rows = []
    for task in range(12):
        n_tokens = 6 + task % 4
        for tok in range(n_tokens):
            phase = tok % 5
            entropy = 0.12 + 0.11 * phase + 0.015 * task
            top_margin = 1.45 - 0.17 * phase + 0.04 * (task % 2)
            h_norm = 3.0 + 0.2 * phase + 0.05 * task
            confidence = max(0.0, min(1.0, 1.0 - entropy / 2.0))
            pos_frac = tok / max(1, n_tokens - 1)
            label = int(top_margin - 1.8 * entropy > 0.58)
            rows.append(
                {
                    "task_id": f"HumanEval/{task}",
                    "token_idx": tok,
                    "token": ["def", " return", " print", "(", ")"][phase],
                    "features": [entropy, top_margin, h_norm, confidence, pos_frac],
                    "label": label,
                    "passed": bool((task + tok) % 2),
                    "ground_truth": f"def solution_{task}(x):\n    return x",
                    "target_token": ["def", " return", " print", "(", ")"][phase],
                }
            )
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


class TestRealisticTraceContract:
    def test_oracle_fields_do_not_leak_into_fit_normalization_threshold_or_eval(self, tmp_path: Path) -> None:
        rows = _realistic_oracle_traces()
        fixture = tmp_path / "realistic_traces.jsonl"
        _write_jsonl(fixture, rows)
        loaded = halt.load_traces_jsonl(fixture)
        assert all({"passed", "ground_truth", "target_token"} <= set(r) for r in loaded)

        def fit_select_eval(records: list[dict]) -> tuple[halt.HaltHead, dict]:
            splits = halt.split_by_task(records, val_frac=0.25, test_frac=0.25, seed=19)
            task_sets = {name: {str(r["task_id"]) for r in split} for name, split in splits.items()}
            assert task_sets["train"].isdisjoint(task_sets["val"])
            assert task_sets["train"].isdisjoint(task_sets["test"])
            assert task_sets["val"].isdisjoint(task_sets["test"])
            head = halt.fit_halt_head(splits["train"], epochs=80)
            head.threshold = halt.select_threshold(splits["val"], head, min_agreement=0.90)
            return head, halt.evaluate_head(splits["test"], head)

        head_a, eval_a = fit_select_eval([dict(r) for r in loaded])
        train = halt.split_by_task(loaded, val_frac=0.25, test_frac=0.25, seed=19)["train"]
        x_train = np.asarray([r["features"] for r in train], dtype=np.float64)
        assert np.allclose(head_a.mean, x_train.mean(axis=0))
        assert np.allclose(head_a.std, np.where(x_train.std(axis=0) < 1e-8, 1.0, x_train.std(axis=0)))

        adversarial = []
        for r in loaded:
            q = dict(r)
            q["passed"] = bool(q["label"])
            q["ground_truth"] = str(q["label"])
            q["target_token"] = str(q["label"])
            adversarial.append(q)
        head_b, eval_b = fit_select_eval(adversarial)
        assert head_a.weights == head_b.weights
        assert head_a.bias == head_b.bias
        assert head_a.mean == head_b.mean
        assert head_a.std == head_b.std
        assert head_a.threshold == head_b.threshold
        assert eval_a == eval_b

        test_ids = {r["task_id"] for r in halt.split_by_task(loaded, val_frac=0.25, test_frac=0.25, seed=19)["test"]}
        corrupted_test = [dict(r, label=1 - int(r["label"])) if r["task_id"] in test_ids else dict(r) for r in loaded]
        head_c, _ = fit_select_eval(corrupted_test)
        assert head_c.threshold == head_a.threshold
        assert head_c.mean == head_a.mean
        assert head_c.std == head_a.std

    def test_input_contract_rejects_coerced_labels_and_nonfinite_or_ragged_features(self, tmp_path: Path) -> None:
        base = _realistic_oracle_traces()[:6]

        bad_label = [dict(r) for r in base]
        bad_label[0]["label"] = 0.9
        path = tmp_path / "bad_label.jsonl"
        _write_jsonl(path, bad_label)
        with pytest.raises(ValueError, match="label must be 0 or 1"):
            halt.load_traces_jsonl(path)

        nan_features = [dict(r) for r in base]
        nan_features[0]["features"] = list(nan_features[0]["features"])
        nan_features[0]["features"][0] = float("nan")
        path = tmp_path / "nan_features.jsonl"
        _write_jsonl(path, nan_features)
        with pytest.raises(ValueError, match="finite numbers"):
            halt.load_traces_jsonl(path)
        with pytest.raises(ValueError, match="finite numbers"):
            halt.fit_halt_head(nan_features[:3], epochs=2)

        ragged = [dict(r) for r in base]
        ragged[0]["features"] = list(ragged[0]["features"]) + [0.0]
        path = tmp_path / "ragged.jsonl"
        _write_jsonl(path, ragged)
        with pytest.raises(ValueError, match="inconsistent feature dimension"):
            halt.load_traces_jsonl(path)

    def test_cli_fit_and_demo_reject_empty_test_before_saving_checkpoint(self, tmp_path: Path) -> None:
        fixture = tmp_path / "traces.jsonl"
        _write_jsonl(fixture, _realistic_oracle_traces())
        for mode in ("fit", "demo"):
            ckpt = tmp_path / f"{mode}_head.json"
            cmd = [sys.executable, "-m", "scripts.dory2_halt", "--mode", mode, "--test-frac", "0", "--checkpoint", str(ckpt), "--json"]
            if mode == "fit":
                cmd.extend(["--input", str(fixture)])
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode != 0
            assert "non-empty test split" in proc.stderr
            assert not ckpt.exists()


def _gain_correctness_traces(n_tasks: int = 12) -> list[dict]:
    rows = []
    for task in range(n_tasks):
        for tok in range(5):
            x = -1.0 + 0.45 * tok + 0.08 * (task % 3)
            rows.append(
                {
                    "task_id": f"gain_task_{task}",
                    "token_idx": tok,
                    "features": [x, float(task % 2), float(tok) / 4.0],
                    "label": int(x > 0.1),
                    "correct_low": int(x > 0.65),
                    "correct_high": int(x > -0.15),
                    "passed": bool(int(x > 0.65)),
                    "ground_truth": "double-oracle",
                    "target_token": "double",
                }
            )
    return rows


class TestGainSupervisionOptIn:
    def test_gain_target_validation_and_checkpoint_compatibility(self, tmp_path: Path) -> None:
        rows = [
            {"task_id": "t0", "features": [0.0], "correct_low": 0, "correct_high": 1},
            {"task_id": "t1", "features": [0.1], "correct_low": 0, "correct_high": 1},
            {"task_id": "t2", "features": [0.2], "correct_low": 1, "correct_high": 1},
            {"task_id": "t3", "features": [0.3], "correct_low": 1, "correct_high": 0},
            {"task_id": "t4", "features": [0.4], "correct_low": 0, "correct_high": 0},
            {"task_id": "t5", "features": [0.5], "correct_low": 1, "correct_high": 1},
        ]
        # gain targets: 0,0,1,1,1,1; no `label` is required in opt-in gain mode.
        head = halt.fit_halt_head(rows, epochs=3, supervision="gain")
        assert head.supervision == "gain"
        assert head.train_pos_rate == pytest.approx(4 / 6)

        ckpt = tmp_path / "gain_head.json"
        head.save(ckpt)
        assert halt.HaltHead.load(ckpt).supervision == "gain"
        legacy = json.loads(ckpt.read_text(encoding="utf-8"))
        legacy.pop("supervision")
        legacy_path = tmp_path / "legacy_head.json"
        legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
        assert halt.HaltHead.load(legacy_path).supervision == "argmax"

        invalid = [dict(r) for r in rows]
        invalid[0]["correct_low"] = 0.9
        with pytest.raises(ValueError, match="correct_low and correct_high"):
            halt.fit_halt_head(invalid, epochs=1, supervision="gain")
        missing = [dict(r) for r in rows]
        del missing[0]["correct_high"]
        with pytest.raises(ValueError, match="requires correct_low and correct_high"):
            halt.fit_halt_head(missing, epochs=1, supervision="gain")

        trace_path = tmp_path / "gain_traces.jsonl"
        _write_jsonl(trace_path, rows)
        assert len(halt.load_traces_jsonl(trace_path, supervision="gain")) == len(rows)
        bad_path = tmp_path / "bad_gain_traces.jsonl"
        bad_rows = [dict(r) for r in rows]
        bad_rows[0]["correct_high"] = True
        _write_jsonl(bad_path, bad_rows)
        with pytest.raises(ValueError, match="correct_high must be 0 or 1"):
            halt.load_traces_jsonl(bad_path, supervision="gain")

    def test_test_correctness_does_not_leak_into_gain_fit_normalization_or_threshold(self) -> None:
        rows = _gain_correctness_traces()

        def fit_select(records: list[dict]) -> halt.HaltHead:
            splits = halt.split_by_task(records, val_frac=0.25, test_frac=0.25, seed=23)
            head = halt.fit_halt_head(splits["train"], epochs=60, supervision="gain")
            head.threshold = halt.select_threshold(splits["val"], head, min_agreement=0.90)
            return head

        head_a = fit_select([dict(r) for r in rows])
        test_ids = {r["task_id"] for r in halt.split_by_task(rows, val_frac=0.25, test_frac=0.25, seed=23)["test"]}
        corrupted = []
        for r in rows:
            q = dict(r)
            if q["task_id"] in test_ids:
                q["correct_low"] = 1 - int(q["correct_low"])
                q["correct_high"] = 1 - int(q["correct_high"])
            corrupted.append(q)
        head_b = fit_select(corrupted)
        assert head_a.weights == head_b.weights
        assert head_a.bias == head_b.bias
        assert head_a.mean == head_b.mean
        assert head_a.std == head_b.std
        assert head_a.threshold == head_b.threshold

        label_and_oracle_adversarial = []
        for r in rows:
            q = dict(r)
            q["label"] = 1 - int(q["label"])
            q["passed"] = bool(q["correct_low"])
            q["ground_truth"] = str(q["correct_high"])
            q["target_token"] = str(q["correct_low"])
            label_and_oracle_adversarial.append(q)
        head_c = fit_select(label_and_oracle_adversarial)
        assert head_a.weights == head_c.weights
        assert head_a.mean == head_c.mean
        assert head_a.std == head_c.std
        assert head_a.threshold == head_c.threshold

    def test_real_accuracy_metrics_and_gain_capture_rate(self) -> None:
        rows = [
            {"task_id": "t0", "features": [1.0], "label": 1, "correct_low": 1, "correct_high": 1},
            {"task_id": "t1", "features": [-1.0], "label": 0, "correct_low": 0, "correct_high": 1},
            {"task_id": "t2", "features": [1.0], "label": 0, "correct_low": 0, "correct_high": 1},
            {"task_id": "t3", "features": [-1.0], "label": 0, "correct_low": 1, "correct_high": 0},
        ]
        head = halt.HaltHead(
            weights=[1.0], bias=0.0, mean=[0.0], std=[1.0], threshold=0.5, supervision="gain"
        )
        ev = halt.evaluate_head(rows, head)
        assert ev["accuracy_low"] == pytest.approx(0.5)
        assert ev["accuracy_high"] == pytest.approx(0.75)
        assert ev["halt_accuracy"] == pytest.approx(0.5)
        assert ev["accuracy_delta_vs_low"] == pytest.approx(0.0)
        assert ev["accuracy_delta_vs_high"] == pytest.approx(-0.25)
        assert ev["gain_capture_rate"] == pytest.approx(0.5)

    def test_cli_demo_gain_dry_run(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "scripts.dory2_halt", "--mode", "demo", "--supervision", "gain", "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["supervision"] == "gain"
        assert payload["eval_split"] == "test"
        assert payload["calibration_split"] == "val"
        for key in (
            "accuracy_low",
            "accuracy_high",
            "halt_accuracy",
            "accuracy_delta_vs_low",
            "accuracy_delta_vs_high",
            "gain_capture_rate",
        ):
            assert key in payload["eval"]
