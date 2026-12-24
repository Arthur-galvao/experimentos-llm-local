"""CPU contract tests for the offline Dory2 memory budget calculator."""

import json

import pytest

from lib.dory2_budget import (
    GDP_INPUT,
    GDP_OUTPUT,
    GDP_RECURRENT,
    GDP_RECURRENT_STATE_BYTES_PER_SEQUENCE,
    HEAD_DIM,
    NUM_KEY_VALUE_HEADS,
    SAFETENSORS_INDEX_TOTAL_BYTES,
    VALID_KV_MODES,
    InferenceInputs,
    TrainingInputs,
    WEIGHT_INVENTORY,
    estimate_inference,
    estimate_lora_trainable_params,
    estimate_training,
    full_attention_slots,
    gdp_state_slots,
    preset_names,
    run_preset,
)
from scripts.dory2_budget import main as budget_main


def test_weight_inventory_matches_safetensors_index_exactly():
    inventory = WEIGHT_INVENTORY
    assert len(inventory["layers"]) == 52
    assert sum(row["bf16_bytes"] for row in inventory["layers"]) > 0
    assert inventory["total_bytes"] == SAFETENSORS_INDEX_TOTAL_BYTES == 8_232_405_632
    counts = {kind: sum(1 for row in inventory["layers"] if row["layer_type"] == kind) for kind in (
        "linear_attention", "full_attention", "mlp"
    )}
    assert counts == {"linear_attention": 23, "full_attention": 6, "mlp": 23}
    conditioned = [row["index"] for row in inventory["layers"] if row["loop_conditioned"]]
    assert conditioned == list(range(14, 52))


def test_cache_slot_scaling_for_full_attention_and_gdp():
    assert full_attention_slots(1, "per_loop") == 6
    assert full_attention_slots(4, "per_loop") == 15
    assert full_attention_slots(4, "last_loop") == 6
    assert gdp_state_slots(4, "per_loop") == GDP_INPUT + GDP_OUTPUT + 4 * GDP_RECURRENT
    assert gdp_state_slots(4, "last_loop") == GDP_INPUT + GDP_OUTPUT + 4 * GDP_RECURRENT
    assert set(VALID_KV_MODES) == {"per_loop", "last_loop"}


def test_inference_q8_kv_bytes_and_component_split():
    result = estimate_inference(
        InferenceInputs(
            num_loops=4,
            ctx=1024,
            kv_mode="per_loop",
            cache_type="q8_0",
            n_gpu_layers=0,
            parallel_sequences=2,
            lm_head_on_gpu=False,
            loop_modules_on_gpu=False,
        )
    )
    components = {row["name"]: row for row in result["components"]}
    expected_kv = 15 * 1024 * 2 * 2 * NUM_KEY_VALUE_HEADS * HEAD_DIM * (34.0 / 32.0)
    assert components["full_attention_kv_cache_host"]["bytes"] == round(expected_kv)
    assert components["full_attention_kv_cache_gpu"]["bytes"] == 0
    assert components["decoder_layers_on_host"]["bytes"] > 0
    assert components["decoder_layers_on_gpu"]["bytes"] == 0
    assert components["gdp_recurrent_states_host"]["location"] == "host"
    assert result["derived"]["full_attention_slots"] == 15
    assert result["derived"]["gdp_state_slots"] == 56
    expected_gdp = 56 * 2 * GDP_RECURRENT_STATE_BYTES_PER_SEQUENCE
    assert components["gdp_recurrent_states_host"]["bytes"] == expected_gdp
    assert components["gdp_recurrent_states_gpu"]["bytes"] == 0
    assert result["status"] in {"infeasible_lower_bound", "unverified_hypothesis_requires_gpu_measurement"}


def test_training_never_reports_viable_and_tracks_logits():
    no_offload = estimate_training(TrainingInputs(max_seq_len=128, micro_batch_size=2))
    assert no_offload["status"] == "infeasible_lower_bound"
    assert no_offload["viability"] == "never_marked_viable_by_estimator"
    assert no_offload["derived"]["logits_bytes"] == 2 * 128 * 131_072 * 4

    hypothesis = estimate_training(
        TrainingInputs(
            base_precision="hypothetical_int4",
            base_offload_ratio=0.9,
            optimizer_offload_ratio=0.9,
            max_seq_len=128,
            micro_batch_size=1,
        )
    )
    assert hypothesis["status"] in {"infeasible_lower_bound", "unverified_hypothesis_requires_gpu_measurement"}
    assert hypothesis["status"] != "viable"
    assert hypothesis["viability"] == "never_marked_viable_by_estimator"
    names = {row["name"] for row in hypothesis["components"]}
    assert {"base_weights_on_gpu", "base_weights_offloaded_to_host", "adam_m_v_offloaded_to_host"} <= names


def test_lora_estimator_uses_official_layer_counts():
    assert estimate_lora_trainable_params(16, "attn_gdp_mlp") > 0
    assert estimate_lora_trainable_params(16, "all_mixers") > estimate_lora_trainable_params(16, "attn")
    with pytest.raises(ValueError, match="target_preset"):
        estimate_lora_trainable_params(16, "missing")


def test_machine_presets_cover_both_lan_profiles():
    names = preset_names()
    assert "infer-rtx4060-32gb-k2-f16" in names
    assert "infer-rtx5060ti-24gb-k2-f16" in names
    rtx4060 = run_preset("infer-rtx4060-32gb-k2-f16")
    rtx5060 = run_preset("infer-rtx5060ti-24gb-k2-f16")
    assert rtx4060["machine"]["ram_gb"] == 32.0
    assert rtx5060["machine"]["ram_gb"] == 24.0
    assert rtx4060["machine"]["vram_gb"] == rtx5060["machine"]["vram_gb"] == 8.0


def test_cli_json_is_reproducible(capsys):
    argv = ["--json", "preset", "infer-rtx4060-32gb-k2-f16"]
    assert budget_main(argv) == 0
    first = capsys.readouterr().out
    assert budget_main(argv) == 0
    second = capsys.readouterr().out
    assert first == second
    payload = json.loads(first)
    assert payload["kind"] == "inference_gguf"
    assert payload["preset"] == "infer-rtx4060-32gb-k2-f16"


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError, match="num_loops"):
        estimate_inference(InferenceInputs(num_loops=5))
    with pytest.raises(ValueError, match="cache_type"):
        estimate_inference(InferenceInputs(cache_type="q6_K"))
    with pytest.raises(ValueError, match="n_gpu_layers"):
        estimate_inference(InferenceInputs(n_gpu_layers=54))
    with pytest.raises(ValueError, match="vram_gb"):
        estimate_inference(InferenceInputs(vram_gb=0.0))
    with pytest.raises(ValueError, match="compute_buffer_mib"):
        estimate_inference(InferenceInputs(compute_buffer_mib=-1.0))
    with pytest.raises(ValueError, match="base_precision"):
        estimate_training(TrainingInputs(base_precision="int4"))
    with pytest.raises(ValueError, match="ram_gb"):
        estimate_training(TrainingInputs(ram_gb=-4.0))
