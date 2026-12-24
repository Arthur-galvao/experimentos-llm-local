"""Testes CPU/offline para o protótipo PT-BR/EN de tokenização."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from lib.tokenizacao_ptbr import (
    _BYTE_ENCODER,
    _OccurrenceTokenCounter,
    ByteBPETokenizerAdapter,
    ByteTokenizerAdapter,
    CandidateToken,
    ExtendedTokenizerAdapter,
    HFTokenizerAdapter,
    TokenizerJsonBPEAdapter,
    assess_model_extension_compatibility,
    compare_metric_tokens,
    deterministic_split,
    embedding_extension_plan,
    evaluate_corpus,
    evaluate_instruction_response_file,
    generate_ptbr_candidates,
    load_jsonl,
    run_bilingual_extension_experiment,
    score_instruction_check,
    select_extension_sequence,
    train_byte_bpe_tokenizer,
    validate_extension_integrity,
)
from scripts import tokenizacao_ptbr as cli

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"


def test_byte_adapter_roundtrip_accents_unicode_code_and_specials() -> None:
    base = ByteTokenizerAdapter({"<|im_end|>": 256})
    text = "Acentos: coração, avó, ação, não.\nCódigo: def f(x):\n    return x 😀\n<|im_end|>"
    ids = base.encode(text)
    assert ids[-1] == 256
    assert base.decode(ids) == text
    assert base.encode("<|im_end|>") == [256]


def test_byte_bpe_trains_deterministically_and_preserves_roundtrip() -> None:
    train = ["coração coração coração", "ação ação ação", "organização organização"]
    kwargs = {"target_vocab_size": 280, "min_pair_frequency": 2, "special_token_strings": ["<|im_end|>"]}
    tok_a = train_byte_bpe_tokenizer(train, **kwargs)
    tok_b = train_byte_bpe_tokenizer(train, **kwargs)
    assert isinstance(tok_a, ByteBPETokenizerAdapter)
    assert tok_a.vocab_size == tok_b.vocab_size
    assert tok_a.merge_count == tok_b.merge_count
    assert tok_a.merge_count > 0
    text = "coração e ação 😀 <|im_end|>"
    assert tok_a.decode(tok_a.encode(text)) == text
    assert tok_a.encode("<|im_end|>") == [tok_a.special_tokens["<|im_end|>"]]
    assert len(tok_a.encode("coração coração")) < len("coração coração".encode("utf-8"))


def test_extended_adapter_append_only_ids_specials_and_roundtrip() -> None:
    base = ByteTokenizerAdapter({"<|im_end|>": 256})
    extended = ExtendedTokenizerAdapter(base, ["coração", "ação"])
    assert extended.extension_id_map == {"coração": 257, "ação": 258}
    assert extended.encode("coração") == [257]
    assert extended.encode("<|im_end|>") == [256]
    text = "coração, ação e código: print('olá') 😀 <|im_end|>"
    assert extended.decode(extended.encode(text)) == text
    integrity = validate_extension_integrity(base, extended)
    assert integrity["append_only"] is True
    assert integrity["existing_ids_preserved_structurally"] is True
    assert integrity["special_tokens_preserved"] is True
    assert integrity["extension_ids"] == [257, 258]


def test_occurrence_counter_matches_extended_adapter_exactly_on_mixed_text() -> None:
    base = ByteTokenizerAdapter({"<|im_end|>": 256})
    candidates = [
        CandidateToken("abc", 3, 3, 6, 3),
        CandidateToken("ab", 4, 2, 4, 2),
        CandidateToken("coração", 2, 8, 14, 8),
        CandidateToken("ação", 2, 6, 10, 6),
    ]
    texts = ["abcabc ababc coração ação <|im_end|>", "xxabc coracão ação"]
    counter = _OccurrenceTokenCounter(base, candidates, texts)
    subsets = [[], ["abc"], ["ab"], ["abc", "ab"], ["coração", "ação"], ["abc", "ab", "coração", "ação"]]
    for subset in subsets:
        expected = sum(len(ExtendedTokenizerAdapter(base, subset).encode(text)) for text in texts)
        assert counter.count(subset) == expected


def test_embedding_extension_plan_is_read_only_and_decomposes_new_rows() -> None:
    base = ByteTokenizerAdapter({"<|im_end|>": 256})
    extended = ExtendedTokenizerAdapter(base, ["coração"])
    plan = embedding_extension_plan(base, extended)
    assert plan["weights_modified"] is False
    assert plan["append_only_ids"] is True
    assert plan["required_input_embedding_rows"] == extended.next_token_id
    assert plan["required_lm_head_rows_if_untied"] == extended.next_token_id
    assert plan["new_rows"][0]["token"] == "coração"
    assert plan["new_rows"][0]["new_id"] == 257
    assert plan["new_rows"][0]["base_decomposition_ids"] == base.encode("coração")
    assert any("untied" in row for row in plan["compatibility_checks"])


def test_model_extension_compatibility_with_distinct_config_shapes() -> None:
    base = ByteTokenizerAdapter({"<|im_end|>": 256})
    extended = ExtendedTokenizerAdapter(base, ["coração"])
    padded = assess_model_extension_compatibility(
        extended,
        {"vocab_size": 260, "tie_word_embeddings": False, "architectures": ["ToyForCausalLM"]},
    )
    assert padded["status"] == "rows_already_allocated"
    assert padded["rows_to_add_beyond_current_config"] == 0
    assert padded["compatible"] is True
    assert "untied" in padded["matrix_requirement"]
    assert padded["warnings"]

    expansion = assess_model_extension_compatibility(extended, {"vocab_size": 257, "tie_word_embeddings": True})
    assert expansion["status"] == "expansion_required"
    assert expansion["rows_to_add_beyond_current_config"] == 1
    assert "tied" in expansion["matrix_requirement"]

    incompatible = assess_model_extension_compatibility(extended, {"vocab_size": 200})
    assert incompatible["status"] == "base_incompatible"
    assert incompatible["compatible"] is False
    assert incompatible["errors"]


def test_metrics_fertility_bytes_coverage_and_roundtrip() -> None:
    base = ByteTokenizerAdapter()
    metrics = evaluate_corpus(base, ["olá", "def f(x):\n    return x  # coração 😀"])
    assert metrics["encode_failures"] == 0
    assert metrics["roundtrip_exact_ratio"] == 1.0
    assert metrics["character_roundtrip_coverage"] == 1.0
    assert metrics["tokens"] == metrics["utf8_bytes"]
    assert metrics["bytes_per_token"] == 1.0
    assert metrics["fertility_tokens_per_word"] is not None

    extended = ExtendedTokenizerAdapter(base, ["olá"])
    comparison = compare_metric_tokens(metrics, evaluate_corpus(extended, ["olá", "def f(x):\n    return x  # coração 😀"]))
    assert comparison["tokens_saved"] > 0
    assert set(comparison) >= {"baseline_tokens", "variant_tokens", "tokens_saved", "token_delta"}


def test_deterministic_split_dedupes_and_separates_discovery_validation_holdout() -> None:
    docs = [f"documento {idx}" for idx in range(30)] + ["documento 0", "documento 1"]
    split_a = deterministic_split(docs, seed="x")
    split_b = deterministic_split(list(reversed(docs)), seed="x")
    assert split_a == split_b
    assert len(split_a["discovery"] + split_a["validation"] + split_a["holdout"]) == 30
    assert not set(split_a["discovery"]).intersection(split_a["validation"])
    assert not set(split_a["discovery"]).intersection(split_a["holdout"])
    assert not set(split_a["validation"]).intersection(split_a["holdout"])
    assert len(split_a["validation"]) >= 1
    assert len(split_a["holdout"]) >= 1


def test_candidate_generation_finds_ptbr_morphology_and_rejects_controls() -> None:
    base = ByteTokenizerAdapter({"<|im_end|>": 256})
    discovery = [
        "organização organização organização ação ação ação coração coração coração <|im_end|>",
        "explicação explicação explicação detalhada detalhada detalhada",
    ]
    candidates = generate_ptbr_candidates(discovery, base, min_frequency=3, max_candidates=64)
    texts = {candidate.text for candidate in candidates}
    assert "organização" in texts
    assert "ação" in texts or "açã" in texts
    assert all("<" not in candidate.text and ">" not in candidate.text for candidate in candidates)
    assert all(candidate.frequency >= 3 for candidate in candidates)


def test_en_tolerance_is_cumulative_not_per_candidate() -> None:
    class BoundarySensitiveTokenizer:
        @property
        def vocab_size(self) -> int:
            return 4

        @property
        def next_token_id(self) -> int:
            return 4

        @property
        def special_tokens(self):
            return {}

        @property
        def unk_token_id(self):
            return None

        def encode(self, text: str) -> list[int]:
            cost = len(text)
            if text in {"aaaa", "bbbb"}:
                cost = 2
            elif text in {"a", "b"}:
                cost = 2
            return [0] * cost

        def decode(self, ids) -> str:
            return ""

    base = BoundarySensitiveTokenizer()
    candidates = [
        CandidateToken("aaa", 5, 3, 10, 3),
        CandidateToken("bbb", 4, 3, 8, 3),
    ]
    result = select_extension_sequence(
        base,
        candidates,
        ["aaa", "bbb"],
        ["aaaa", "bbbb"],
        strategy="frequency",
        max_budget=2,
        en_regression_tolerance=1,
        min_candidate_gain=1,
    )
    assert result["tokens"] == ["aaa"]
    assert result["cumulative_en_token_delta"] == 1
    rejected = next(row for row in result["steps"] if row["candidate"] == "bbb")
    assert rejected["marginal_en_token_delta"] == 1
    assert rejected["cumulative_en_token_delta"] == 2
    assert rejected["accepted"] is False


def test_frequency_and_marginal_selection_measure_real_savings_with_en_constraint() -> None:
    base = ByteTokenizerAdapter()
    candidates = [
        CandidateToken("ação", frequency=4, estimated_base_tokens=len(base.encode("ação")), estimated_savings=20, utf8_bytes=len("ação".encode())),
        CandidateToken("coração", frequency=3, estimated_base_tokens=len(base.encode("coração")), estimated_savings=21, utf8_bytes=len("coração".encode())),
    ]
    validation_pt = ["ação coração ação coração"]
    validation_en = ["the quick brown fox"]
    base_pt = len(base.encode(validation_pt[0]))

    frequency = select_extension_sequence(
        base,
        candidates,
        validation_pt,
        validation_en,
        strategy="frequency",
        max_budget=2,
    )
    marginal = select_extension_sequence(
        base,
        candidates,
        validation_pt,
        validation_en,
        strategy="marginal",
        max_budget=2,
        marginal_pool_size=2,
    )
    assert frequency["tokens"]
    assert marginal["tokens"]
    assert frequency["validation_ptbr_tokens_final"] < base_pt
    assert marginal["validation_ptbr_tokens_final"] < base_pt
    assert frequency["validation_en_tokens_final"] == len(base.encode(validation_en[0]))
    assert marginal["validation_en_tokens_final"] == len(base.encode(validation_en[0]))
    assert all(step["marginal_en_token_delta"] == 0 for step in frequency["steps"])


def test_bilingual_experiment_reports_holdout_pt_en_and_conservative_append_only_recommendation() -> None:
    pt = [
        f"item {idx}: coração coração coração ação ação ação organização organização organização"
        for idx in range(30)
    ]
    en = [
        f"item {idx}: heart heart heart action action action organization organization organization"
        for idx in range(30)
    ]
    base = ByteTokenizerAdapter({"<|im_end|>": 256})
    report = run_bilingual_extension_experiment(
        pt,
        en,
        base_tokenizer=base,
        budgets=(2, 4),
        candidate_min_frequency=4,
        max_candidates=64,
        marginal_pool_size=24,
        max_selection_chars=None,
        min_ptbr_improvement_ratio=0.01,
        model_config={"vocab_size": 512, "tie_word_embeddings": True, "architectures": ["ToyForCausalLM"]},
    )
    assert report["schema_version"] == "tokenizacao_ptbr.v1"
    assert report["model_or_training_executed"] is False
    assert report["semantic_comprehension_claim"] is False
    assert report["baseline_control"]["unchanged"] is True
    assert report["splits"]["ptbr"]["discovery"]["documents"] > 0
    assert report["splits"]["en"]["holdout"]["documents"] > 0
    assert report["candidate_generation"]["generated"] > 0
    assert report["selection"]["strategies"]["frequency"]["selected_count"] > 0
    assert report["selection"]["strategies"]["marginal"]["selected_count"] > 0
    assert report["holdout"]["entries"]
    assert report["recommendation"]["action"] == "extend_append_only"
    assert report["recommendation"]["extension_tokens"]
    ids = list(report["recommendation"]["extension_ids"].values())
    assert min(ids) >= base.next_token_id
    champion = next(row for row in report["holdout"]["entries"] if row["strategy"] == report["recommendation"]["strategy"])
    assert champion["metrics"]["ptbr"]["comparison"]["tokens_saved"] > 0
    assert champion["metrics"]["en"]["comparison"]["token_delta"] <= 0
    assert champion["integrity"]["special_tokens_preserved"] is True
    assert report["embedding_extension_plan"]["weights_modified"] is False
    assert report["embedding_extension_plan"]["model_compatibility"]["status"] == "rows_already_allocated"
    assert report["embedding_extension_plan"]["model_compatibility"]["compatible"] is True
    assert all(row["baseline"]["roundtrip_exact"] is True for row in report["roundtrip_probes"])


def test_bilingual_experiment_conservatively_keeps_base_without_candidates() -> None:
    pt = [f"documento único {idx} com palavras variadas" for idx in range(8)]
    en = [f"unique document {idx} with varied words" for idx in range(8)]
    report = run_bilingual_extension_experiment(
        pt,
        en,
        base_tokenizer=ByteTokenizerAdapter(),
        budgets=(2,),
        candidate_min_frequency=100,
        max_candidates=8,
        max_selection_chars=None,
    )
    assert report["candidate_generation"]["generated"] == 0
    assert report["validation"]["winner"] is None
    assert report["holdout"]["champion_gate_pass"] is False
    assert report["recommendation"]["action"] == "keep_base_conservative"
    assert report["recommendation"]["extension_tokens"] == []
    assert report["embedding_extension_plan"] is None
    assert report["holdout"]["baseline_metrics"]["ptbr"]["documents"] > 0
    assert report["holdout"]["baseline_metrics"]["en"]["documents"] > 0


def test_hf_tokenizer_json_fallback_local_roundtrip(tmp_path: Path) -> None:
    vocab = {_BYTE_ENCODER[idx]: idx for idx in range(256)}
    vocab["<unk>"] = 299
    special_id = 300
    vocab["<|im_end|>"] = special_id
    tokenizer_json = {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "added_tokens": [
            {
                "id": special_id,
                "content": "<|im_end|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        ],
    }
    fallback = TokenizerJsonBPEAdapter(tokenizer_json)
    text = "coração ação 😀 <|im_end|>"
    assert fallback.decode(fallback.encode(text)) == text
    assert fallback.encode("<|im_end|>") == [special_id]
    assert fallback.decode([299]) == "<unk>"

    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(tokenizer_json), encoding="utf-8")
    adapter = HFTokenizerAdapter.from_file(path)
    assert adapter.decode(adapter.encode(text)) == text
    assert adapter.encode("<|im_end|>") == [special_id]
    assert adapter.decode([299]) == "<unk>"
    assert adapter.next_token_id >= special_id + 1


def test_instruction_response_file_scores_accuracy_regressions_and_improvements() -> None:
    tasks = load_jsonl(FIXTURES / "tokenizacao_ptbr_instruction_tasks.jsonl")
    responses = load_jsonl(FIXTURES / "tokenizacao_ptbr_instruction_responses_synthetic.jsonl")
    report = evaluate_instruction_response_file(tasks, responses)
    assert report["schema_version"] == "tokenizacao_ptbr_instructions.v1"
    assert report["pilot"] is True
    assert report["model_execution"] is False
    assert report["synthetic_response_rows"] == len(responses)
    assert report["languages"]["pt-BR"]["control"]["accuracy"] == round(2 / 3, 6)
    assert report["languages"]["pt-BR"]["variant"]["accuracy"] == round(2 / 3, 6)
    assert report["languages"]["en"]["control"]["accuracy"] == round(2 / 3, 6)
    assert report["languages"]["en"]["variant"]["accuracy"] == round(2 / 3, 6)
    assert report["regressions_vs_control"] == ["pt-lista-002", "en-format-001"]
    assert report["improvements_vs_control"] == ["pt-format-001", "en-constraint-003"]
    pt_format = next(row for row in report["per_task"] if row["task_id"] == "pt-format-001")
    assert pt_format["control"]["passed"] is False
    assert pt_format["variant"]["passed"] is True
    assert pt_format["control"]["checks"][0]["detail"]["keys"] == ["extra", "resumo", "status"]
    assert len(pt_format["control"]["response_sha256"]) == 64
    assert pt_format["control"]["response_characters"] > 0


def test_instruction_check_types_are_verifiable() -> None:
    assert score_instruction_check("abc abc", {"type": "regex", "pattern": "abc", "min_count": 2})["passed"] is True
    assert score_instruction_check("one\ntwo", {"type": "line_count", "exact": 2})["passed"] is True
    assert score_instruction_check("prefix body", {"type": "starts_with", "value": "prefix"})["passed"] is True
    assert score_instruction_check("body suffix", {"type": "ends_with", "value": "suffix"})["passed"] is True
    assert score_instruction_check('{"a": 1}', {"type": "json_keys", "required": ["a"], "exact": True})["passed"] is True
    bad = score_instruction_check("x", {"type": "unsupported"})
    assert bad["passed"] is False
    assert "não suportado" in bad["detail"]["error"]


def test_cli_help_formats_percent_literal() -> None:
    help_text = cli.build_parser().format_help()
    assert "--min-ptbr-improvement" in help_text
    assert "(1%)" in help_text


def test_cli_instruction_scoring_writes_report(tmp_path: Path) -> None:
    output = tmp_path / "instruction_report.json"
    rc = cli.main(
        [
            "--instruction-tasks",
            str(FIXTURES / "tokenizacao_ptbr_instruction_tasks.jsonl"),
            "--instruction-responses",
            str(FIXTURES / "tokenizacao_ptbr_instruction_responses_synthetic.jsonl"),
            "--instruction-output",
            str(output),
        ]
    )
    assert rc == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["model_execution"] is False
    assert payload["tasks_total"] == 6
    assert "pt-lista-002" in payload["regressions_vs_control"]


def test_cli_bilingual_experiment_smoke(tmp_path: Path) -> None:
    pt_path = tmp_path / "pt.txt"
    en_path = tmp_path / "en.txt"
    pt_path.write_text(
        "\n".join(
            f"{idx} coração coração coração ação ação ação organização organização organização"
            for idx in range(18)
        )
        + "\n",
        encoding="utf-8",
    )
    en_path.write_text(
        "\n".join(
            f"{idx} heart heart heart action action action organization organization organization"
            for idx in range(18)
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "report.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.tokenizacao_ptbr",
            "--ptbr-corpus",
            str(pt_path),
            "--en-corpus",
            str(en_path),
            "--budgets",
            "2",
            "--reference-vocab-size",
            "256",
            "--candidate-min-frequency",
            "3",
            "--max-candidates",
            "24",
            "--marginal-pool-size",
            "8",
            "--max-selection-chars",
            "2000",
            "--output",
            str(output),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["baseline_control"]["unchanged"] is True
    assert payload["splits"]["ptbr"]["holdout"]["documents"] > 0
    assert payload["holdout"]["entries"]
    assert payload["model_or_training_executed"] is False
