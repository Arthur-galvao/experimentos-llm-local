"""CLI for Dory2.0 post-output trainable halting head (F2, CPU offline).

Usage:
  python -m scripts.dory2_halt --mode demo
  python -m scripts.dory2_halt --mode fit --input traces.jsonl --checkpoint head.json
  python -m scripts.dory2_halt --mode eval --input traces.jsonl --checkpoint head.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from lib.dory2_halt import (
    VALID_COST_MODELS,
    VALID_SUPERVISIONS,
    HaltHead,
    effective_layers,
    evaluate_head,
    fit_halt_head,
    load_traces_jsonl,
    make_synthetic_traces,
    select_threshold,
    split_by_task,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m scripts.dory2_halt",
        description="Train and evaluate Dory2.0 post-output halting head offline on CPU.",
    )
    p.add_argument("--mode", choices=("demo", "fit", "eval"), default="demo")
    p.add_argument("--input", type=Path, default=None, help="Per-token traces JSONL (fit/eval).")
    p.add_argument("--checkpoint", type=Path, default=None, help="HaltHead JSON checkpoint path.")
    p.add_argument("--output-json", type=Path, default=None, help="Save JSON report to path.")
    p.add_argument("--k-low", type=int, default=1, help="Shallow loop depth (default: 1).")
    p.add_argument("--k-high", type=int, default=2, help="Target deeper loop depth (default: 2).")
    p.add_argument("--cost-model", choices=VALID_COST_MODELS, default="loop_delta")
    p.add_argument("--supervision", choices=VALID_SUPERVISIONS, default="argmax")
    p.add_argument("--min-agreement", type=float, default=0.95, help="Val agreement target for threshold.")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument("--l2", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--demo-tasks", type=int, default=36)
    p.add_argument("--demo-tokens", type=int, default=20)
    p.add_argument("--json", action="store_true", dest="stdout_json")
    return p


def _format_summary(payload: dict[str, Any]) -> str:
    ev = payload["eval"]
    at = ev["at_threshold"]
    k_lo, k_hi = ev["k_low"], ev["k_high"]
    auroc_s = f"{ev['auroc']:.4f}" if ev["auroc"] is not None else "n/a"
    prec_s = f"{at['exit_precision']:.4f}" if at["exit_precision"] is not None else "n/a"
    calibration_split = payload.get("calibration_split") or "null"
    agreement_label = "no_gain_loss" if payload.get("supervision") == "gain" else "agreement"
    lines = [
        f"# Dory2.0 Post-Output Halt Head ({payload['mode']} | supervision={payload.get('supervision', 'argmax')} | K{k_lo}={effective_layers(k_lo)}L -> K{k_hi}={effective_layers(k_hi)}L)",
        f"- Calibration split: `{calibration_split}` | Eval split: `{payload.get('eval_split')}`",
        f"- Tokens: `{ev['n_tokens']}` ({ev['n_tasks']} tasks) | AUROC: `{auroc_s}` | ECE: `{ev['ece']:.4f}`",
        f"- Brier: `{ev['brier']:.4f}` (control prior: `{ev['control_prior_brier']:.4f}`) | "
        f"LogLoss: `{ev['log_loss']:.4f}` (control prior: `{ev['control_prior_log_loss']:.4f}`)",
        f"- Threshold `{ev['threshold']:.2f}` -> exit_rate=`{at['exit_rate']:.2%}`, "
        f"precision=`{prec_s}`, {agreement_label}=`{at['answer_agreement']:.4f}`",
        f"- Proxy layer cost (NOT real GPU wall-clock savings): "
        f"loop_delta=`{at['expected_layers_loop_delta']:.1f}L` (`{at['layer_savings_loop_delta']:+.2%}`), "
        f"probe_wasted=`{at['expected_layers_probe_wasted']:.1f}L` (`{at['layer_savings_probe_wasted']:+.2%}`)",
    ]
    if "halt_accuracy" in ev:
        capture = f"{ev['gain_capture_rate']:.4f}" if ev["gain_capture_rate"] is not None else "n/a"
        lines.insert(
            -1,
            f"- Real token accuracy: low=`{ev['accuracy_low']:.4f}`, high=`{ev['accuracy_high']:.4f}`, "
            f"halt=`{ev['halt_accuracy']:.4f}` (delta_vs_low=`{ev['accuracy_delta_vs_low']:+.4f}`, "
            f"delta_vs_high=`{ev['accuracy_delta_vs_high']:+.4f}`) | gain_capture=`{capture}`",
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == "eval":
        if args.input is None or args.checkpoint is None:
            parser.error("--mode eval requires --input and --checkpoint")
        head = HaltHead.load(args.checkpoint)
        records = load_traces_jsonl(args.input, supervision=head.supervision)
        payload: dict[str, Any] = {
            "mode": "eval",
            "supervision": head.supervision,
            "calibration_split": None,
            "eval_split": "input",
            "eval": evaluate_head(records, head, cost_model=args.cost_model),
        }
    else:
        if args.mode == "demo":
            records = make_synthetic_traces(
                n_tasks=args.demo_tasks,
                tokens_per_task=args.demo_tokens,
                seed=args.seed,
                include_correctness=args.supervision == "gain",
            )
        else:
            if args.input is None:
                parser.error("--mode fit requires --input")
            records = load_traces_jsonl(args.input, supervision=args.supervision)

        splits = split_by_task(records, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed)
        if not splits["test"]:
            parser.error("--mode fit/demo requires a non-empty test split; use --test-frac > 0")
        head = fit_halt_head(
            splits["train"],
            k_low=args.k_low,
            k_high=args.k_high,
            lr=args.lr,
            l2=args.l2,
            epochs=args.epochs,
            supervision=args.supervision,
        )
        calibration_split = None
        if splits["val"]:
            head.threshold = select_threshold(
                splits["val"], head, min_agreement=args.min_agreement, cost_model=args.cost_model
            )
            calibration_split = "val"
        if args.checkpoint is not None:
            head.save(args.checkpoint)
        eval_split = splits["test"]
        payload = {
            "mode": args.mode,
            "supervision": head.supervision,
            "calibration_split": calibration_split,
            "eval_split": "test",
            "splits": {k: len(v) for k, v in splits.items()},
            "eval": evaluate_head(eval_split, head, cost_model=args.cost_model),
        }

    payload["synthetic"] = args.mode == "demo"
    payload["pilot_only"] = True

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2) if args.stdout_json else _format_summary(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
