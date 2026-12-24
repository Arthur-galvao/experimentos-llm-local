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
        assert demo_data["eval"]["auroc"] > 0.75

        # 2) Fit + Eval on JSONL traces
        traces_path = tmp_path / "traces.jsonl"
        ckpt_path = tmp_path / "head.json"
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
                "--k-low", "1", "--k-high", "4",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert fit_proc.returncode == 0, fit_proc.stderr
        assert "NOT real GPU wall-clock savings" in fit_proc.stdout
        assert ckpt_path.exists()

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
        assert ev_data["eval"]["k_low"] == 1
        assert ev_data["eval"]["k_high"] == 4
        assert ev_data["eval"]["n_tokens"] == 360
