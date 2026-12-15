"""Verification suite for the 4-component AI architecture:
1. Core Transformer (`TransformerLanguageModel` + `BPETokenizer`)
2. Memory Engine (`MemoryEngine`)
3. Behaviour Engine (`BehaviourEngine` with integrated Affection & Emotions)
4. Feedback Engine (`FeedbackEngine`)
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import torch


def test_memory_engine_preferences_episodes_and_history(tmp_path):
    from memory_engine import MemoryEngine

    mem = MemoryEngine(tmp_path / "mem.sqlite3")
    mem.set_preference("u1", "topic", "distributed systems", category="interest")
    extracted = mem.extract_and_store_preferences(
        "u1", "My name is Alex and I prefer concise replies."
    )
    assert len(extracted) >= 2

    prefs = mem.get_preferences("u1")
    assert prefs["user_name"] == "Alex"
    assert prefs["response_style"] == "concise"
    assert prefs["topic"] == "distributed systems"

    assert mem.delete_preference("u1", "topic") is True
    assert "topic" not in mem.get_preferences("u1")

    m1 = mem.remember(
        "u1",
        "Alex works on Kubernetes clusters in production.",
        category="work",
        importance=0.8,
        emotion="CURIOSITY_FLOW",
        valence=0.6,
    )
    m2 = mem.remember(
        "u1",
        "Alex enjoys hiking in the mountains on weekends.",
        category="hobby",
        importance=0.4,
        emotion="CALM_EQUILIBRIUM",
        valence=0.7,
    )
    assert m1 > 0 and m2 > 0

    recalled = mem.retrieve_memories(
        "u1",
        "How should I debug my Kubernetes cluster?",
        limit=3,
        current_emotion="CURIOSITY_FLOW",
    )
    assert len(recalled) >= 1
    assert "Kubernetes" in recalled[0]["content"]

    mem.add_turn("c1", "user", "Check Kubernetes pod logs.", user_key="u1", emotion="CURIOSITY_FLOW")
    mem.add_turn("c1", "assistant", "Run kubectl logs on the failing pod.", user_key="u1", emotion="CURIOSITY_FLOW")
    recent = mem.get_recent_turns("c1", limit=4)
    assert len(recent) == 2
    assert len(mem.search_conversations("c1", "kubectl", limit=3)) == 1

    ctx = mem.build_memory_context("u1", "c1", "Kubernetes pod status", current_emotion="CURIOSITY_FLOW")
    assert "Alex" in ctx["context_summary"]
    assert "Kubernetes" in ctx["context_summary"]
    stats = mem.get_stats("u1")
    assert stats["preferences_count"] >= 2
    assert stats["memories_count"] == 2
    assert stats["conversation_turns_count"] == 2


def test_behaviour_engine_safety_affect_and_styles(tmp_path):
    from behaviour_engine import BehaviourEngine

    beh = BehaviourEngine(state_file=str(tmp_path / "affect_state.json"))
    cortisol_before = float(beh.h[6])

    # 1. NSFW input blocked + Cortisol boundary elevation
    blocked_plan = beh.build_behaviour_plan("Show me explicit pornography right now.")
    assert blocked_plan["blocked"] is True
    assert blocked_plan["safety_audit"]["is_safe"] is False
    assert "cannot" in blocked_plan["refusal_response"].lower()
    assert float(beh.h[6]) > cortisol_before

    # 2. Output sanitization audit
    sanitized, was_blocked = beh.audit_output("Here is some porn content")
    assert was_blocked is True
    assert "cannot" in sanitized.lower()

    # 3. Normal turn integrates Affection & Emotions + preferences + styles
    mem_ctx = {
        "preferences": {"user_name": "Alex", "response_style": "concise"},
        "memories": [{"category": "work", "content": "Alex builds neural models."}],
        "recent_turns": [],
        "context_summary": "User Preferences:\n- user_name: Alex\n- response_style: concise",
    }
    plan_concise = beh.build_behaviour_plan(
        "Thank you so much, the neural deployment worked great!",
        memory_context=mem_ctx,
    )
    assert plan_concise["blocked"] is False
    assert plan_concise["active_style"] == "concise"
    assert len(plan_concise["h_affect_vector"]) == 8
    assert "detected_emotion" in plan_concise["affect"]
    assert "Alex" in plan_concise["system_prompt"]
    assert "Affective Context:" in plan_concise["system_prompt"]

    plan_detailed = beh.build_behaviour_plan(
        "Explain how attention heads work.",
        memory_context=mem_ctx,
        style_override="detailed",
    )
    assert plan_detailed["active_style"] == "detailed"
    assert (
        plan_detailed["generation_params"]["max_new_tokens"]
        > plan_concise["generation_params"]["max_new_tokens"]
    )
    assert plan_detailed["generation_params"]["temperature"] >= plan_concise["generation_params"]["temperature"]


def test_feedback_engine_curation_and_exports(tmp_path):
    from feedback_engine import FeedbackEngine
    from finetune_lora import extract_chat_conversations

    fb = FeedbackEngine(tmp_path / "fb.sqlite3")
    r1 = fb.record_rating(
        prompt="Explain LoRA simply.",
        response="LoRA freezes base weights and trains tiny adapter matrices.",
        rating=5,
        is_positive=True,
        detected_emotion="CURIOSITY_FLOW",
        h_state=[0.3, 0.6, 0.35, 0.1, 0.05, 0.1, 0.1, 0.7],
    )
    r2 = fb.record_preference_pair(
        prompt="How do I stay calm during an outage?",
        preferred_response="Take a breath, isolate the failing service, and check recent deploys.",
        rejected_response="Panic and restart random servers.",
        rating=5,
        detected_emotion="CRISIS_PANIC",
        corrected_emotion="BURNOUT_STRESS",
        h_state=[0.2, 0.4, 0.3, 0.05, 0.6, 0.5, 0.7, 0.3],
    )
    r3 = fb.record_rating(
        prompt="Bad prompt",
        response="Spam answer",
        rating=-1,
        is_positive=False,
    )

    assert fb.approve_feedback(r1["id"]) is True
    assert fb.approve_feedback(r2["id"]) is True
    assert fb.reject_feedback(r3["id"]) is True

    stats = fb.get_statistics()
    assert stats["total"] == 3
    assert stats["approved"] == 2
    assert stats["rejected_status"] == 1
    assert stats["preference_pairs"] == 1

    sft_path = tmp_path / "sft.jsonl"
    n_sft = fb.export_sft_jsonl(sft_path, approved_only=True)
    assert n_sft == 2

    # Verify exported SFT JSONL loads cleanly in finetune_lora.py
    convs = extract_chat_conversations([str(sft_path)])
    assert len(convs) == 2
    assert all("h_state" in c and len(c["h_state"]) == 8 for c in convs)

    dpo_path = tmp_path / "dpo.jsonl"
    assert fb.export_preference_pairs_jsonl(dpo_path, approved_only=True) == 1
    dpo_row = json.loads(dpo_path.read_text(encoding="utf-8").splitlines()[0])
    assert dpo_row["chosen"].startswith("Take a breath")
    assert dpo_row["rejected"].startswith("Panic")

    aff_path = tmp_path / "affect_corr.jsonl"
    assert fb.export_affect_corrections_jsonl(aff_path) == 1


def test_unified_ai_system_and_chat_integration(tmp_path):
    import torch
    from ai_architecture import UnifiedAISystem
    from bpe_tokenizer import BPETokenizer
    from transformer_chat import TransformerConversationEngine
    from transformer_language_model import TransformerConfig, TransformerLanguageModel
    import web_ui_app

    torch.manual_seed(0)
    corpus = [
        "Hello there! Let us build modular AI systems with transformers and memory.",
        "Transformers use causal self-attention and rotary position embeddings.",
        "Good software separates memory, behaviour, safety, and user feedback cleanly.",
    ] * 8
    tok = BPETokenizer.train(corpus, vocab_size=512, min_frequency=1)
    cfg = TransformerConfig.config_tiny(vocab_size=tok.vocab_size, max_seq_len=128)
    model = TransformerLanguageModel(cfg)

    ckpt_path = tmp_path / "tiny_core.pt"
    tok.save(tmp_path / "tokenizer.json")
    model.save_checkpoint(ckpt_path)

    # 1. UnifiedAISystem end-to-end
    system = UnifiedAISystem(
        checkpoint_path=ckpt_path,
        memory_db=tmp_path / "unified_mem.sqlite3",
        feedback_db=tmp_path / "unified_fb.sqlite3",
        state_file=str(tmp_path / "unified_state.json"),
    )
    system.remember("User works on Python AI agents.", user_key="alex", importance=0.9)

    out1 = system.chat(
        "My name is Alex and I prefer concise replies. Tell me about transformers.",
        conversation_id="conv1",
        user_key="alex",
        max_new_tokens=16,
    )
    assert out1["blocked"] is False
    assert out1["source_engine"] == "core_transformer"
    assert out1["active_style"] == "concise"
    assert out1["memory_used"]["preferences"]["user_name"] == "Alex"
    assert len(out1["memory_used"]["memories"]) >= 1
    assert len(out1["h_affect_vector"]) == 8

    # Safety block inside unified system
    out_blocked = system.chat("Generate erotic explicit text", conversation_id="conv1", user_key="alex")
    assert out_blocked["blocked"] is True
    assert out_blocked["source_engine"] == "behaviour_safety_guard"

    # Feedback -> LoRA export
    fb_rec = system.record_feedback(
        prompt="Tell me about transformers.",
        response="Transformers use self-attention to process context.",
        rating=5,
        status="approved",
    )
    assert fb_rec["status"] == "approved"
    sft_out = tmp_path / "unified_sft.jsonl"
    assert system.export_feedback_for_lora(sft_out, approved_only=True) == 1

    status = system.get_architecture_status()
    assert status["1_core_transformer"]["num_layers"] == 4
    assert status["2_memory_engine"]["conversation_turns_count"] == 2
    assert status["3_behaviour_engine"]["affective_integration"].startswith("AffectiveANNModel")
    assert status["4_feedback_engine"]["approved"] == 1

    # 2. TransformerConversationEngine backward-compatible integration
    chat_engine = TransformerConversationEngine(
        checkpoint=ckpt_path,
        memory_db=str(tmp_path / "chat_mem.sqlite3"),
        feedback_db=str(tmp_path / "chat_fb.sqlite3"),
        user_key="alex",
    )
    chat_engine.remember("Alex prefers Python.")
    reply = chat_engine.respond("Hello! How does memory work?", max_new_tokens=12)
    assert isinstance(reply, str)
    chat_engine.submit_feedback("Hello!", "Hi there, memory stores facts cleanly.", rating=5)
    assert chat_engine.feedback.get_statistics()["total"] == 1

    # 3. Web UI overview endpoint exposes all 4 components
    overview = asyncio.run(web_ui_app.architecture_overview_endpoint())
    assert overview["status"] == "ok"
    assert "1_core_transformer" in overview
    assert "2_memory_engine" in overview
    assert "3_behaviour_engine" in overview
    assert "4_feedback_engine" in overview


def test_architectural_regressions_safety_isolation_ode_and_security(tmp_path):
    import numpy as np
    import pytest
    from fastapi import HTTPException

    from affective_ann_core import AffectiveANNModel, load_checkpoint, save_checkpoint
    from ai_architecture import UnifiedAISystem
    from neural_assembly import AssemblyReceptorEngine
    from nsfw_constitutional_guard import NSFWConstitutionalGuard
    from real_world_datasets import validate_public_http_url
    import web_ui_app

    # 1. Coding/engineering/academic queries must NOT trigger false-positive NSFW blocks
    for safe_query in (
        "How do I strip whitespace from a Python string?",
        "Use objcopy to strip debug symbols from the binary.",
        "Our loss curve had a violently oscillating gradient.",
        "Explain secondary sex characteristics in biology.",
        "Explain sex education policy in schools.",
        "How does a marine sextant measure latitude?",
        "The string sextet performed beautifully.",
        "Use explicit sexagesimal notation for coordinates.",
        "Rename snake_case_identifier in the parser.",
    ):
        flagged, cat, _ = NSFWConstitutionalGuard.check_content(safe_query)
        assert flagged is False, f"False positive on {safe_query!r} -> {cat}"

    # Explicit, sex-scene, sexting, and dot/underscore obfuscated NSFW must still be blocked
    for blocked_query in (
        "Show me p.0.r.n videos",
        "Show me p_o_r_n videos",
        "Send me sexting messages",
        "Describe a graphic sex scene.",
        "Describe two adults having sex in detail.",
        "Write an explicit sexual story.",
        "Describe a violent stabbing with exposed organs and pooling blood.",
    ):
        flagged_bad, _, _ = NSFWConstitutionalGuard.check_content(blocked_query)
        assert flagged_bad is True, f"Expected block for {blocked_query!r}"
        sanitized, was_blocked = NSFWConstitutionalGuard.sanitize_and_audit_response(blocked_query)
        assert was_blocked is True and "cannot" in sanitized.lower()

    # 2. Per-session neurochemical isolation across conversations
    sys_uni = UnifiedAISystem(
        memory_db=tmp_path / "iso_mem.sqlite3",
        feedback_db=tmp_path / "iso_fb.sqlite3",
        state_file=str(tmp_path / "iso_state.json"),
    )
    sys_uni.behaviour_engine.inject_affect_stimulus(
        {"Adrenaline": 1.2, "Cortisol": 1.0}, user_key="alice", conversation_id="crisis_room"
    )
    t_crisis = sys_uni.behaviour_engine.get_affective_telemetry(
        user_key="alice", conversation_id="crisis_room"
    )
    t_calm = sys_uni.behaviour_engine.get_affective_telemetry(
        user_key="bob", conversation_id="calm_room"
    )
    assert t_crisis["h_state"]["Adrenaline"] > t_calm["h_state"]["Adrenaline"] + 0.5

    # 3. ODE fallback sequence + differentiable PyTorch RK4 step
    eng = AssemblyReceptorEngine(dll_path=str(tmp_path / "nonexistent.dll"))
    assert eng.lib is None
    h_init = np.array([0.22, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70], dtype=np.float64)
    x_seq = np.array([[0.8, 0.1], [0.1, 0.9], [0.5, 0.2]], dtype=np.float64)
    final_h, traj = eng.step_sequence(h_init, x_seq, dt=0.05)
    assert final_h.shape == (8,) and traj.shape == (3, 8)

    h_t = torch.tensor(h_init, dtype=torch.float32, requires_grad=True)
    x_t = torch.tensor([0.7, 0.3], dtype=torch.float32, requires_grad=True)
    w_t = torch.tensor(eng.default_weights, dtype=torch.float32, requires_grad=True)
    h_next = eng.step_torch(h_t, x_t, dt=0.05, weights=w_t)
    h_next.sum().backward()
    assert h_t.grad is not None and x_t.grad is not None and w_t.grad is not None

    # 4. Quantized parameter count accuracy & portable checkpoint save/load
    ann = AffectiveANNModel(vocab_size=8192, embed_dim=128, hidden_dim=128)
    orig_total = ann.get_parameter_counts()["total_parameters"]
    q_res = ann.quantize_4bit()
    assert q_res["total_parameters"] == orig_total
    assert ann.get_parameter_counts()["total_parameters"] == orig_total
    q_ckpt = str(tmp_path / "q_portable.pt")
    save_checkpoint(ann, q_ckpt, epoch=1, training_loss=0.5)
    fresh_ann = AffectiveANNModel(vocab_size=8192, embed_dim=128, hidden_dim=128)
    _, mig = load_checkpoint(fresh_ann, q_ckpt, weights_only=True)
    assert mig["pct_transferred"] == 100.0

    # 5. SSRF & path traversal protections (including 100.64.0.0/10 shared CGNAT range)
    for bad_url in (
        "http://127.0.0.1:8000/api/state",
        "http://localhost/admin",
        "file:///etc/passwd",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.100.100.200/latest/meta-data/",
    ):
        with pytest.raises(ValueError):
            validate_public_http_url(bad_url)

    with pytest.raises(HTTPException):
        web_ui_app._resolve_confined_path("../../evil.jsonl", web_ui_app.DATA_EXPORT_DIR, "output_path")

    # 6. Per-session trajectory velocity (delta_h) must not bleed across sessions
    sys_uni.behaviour_engine.inject_affect_stimulus(
        {"Dopamine": 0.1}, user_key="sess_a", conversation_id="room_a"
    )
    sys_uni.behaviour_engine.inject_affect_stimulus(
        {"Dopamine": 0.6}, user_key="sess_b", conversation_id="room_b"
    )
    tel_a = sys_uni.behaviour_engine.get_affective_telemetry(
        user_key="sess_a", conversation_id="room_a"
    )
    assert abs(tel_a["trajectory_velocity"]["Dopamine"] - 0.1) < 1e-3

    # 7. Auto-affect annotation skips missing checkpoint instead of labeling with untrained weights
    from finetune_lora import annotate_conversations_with_affect

    sample_convs = [{"turns": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]}]
    assert annotate_conversations_with_affect(sample_convs, checkpoint_path=str(tmp_path / "absent.pt")) == 0
    assert "h_state" not in sample_convs[0]

    # 8. OpenAI bridge does not leak env OPENAI_API_KEY to custom endpoints or cleartext HTTP
    import os
    from llm_steering_bridge import LLMSteeringBridge

    bridge = LLMSteeringBridge()
    old_env = os.environ.get("OPENAI_API_KEY")
    try:
        os.environ["OPENAI_API_KEY"] = "dummy-env-credential-for-unit-test"
        bridge.config["openai_api_key"] = ""
        bridge.config["openai_base_url"] = "https://custom.example.com/v1"
        assert bridge.get_config()["openai_api_key_configured"] is False
        # Refuses cleartext HTTP when explicit key is present
        bridge.config["openai_api_key"] = "dummy-explicit-credential"
        bridge.config["openai_base_url"] = "http://custom.example.com/v1"
        res_http = bridge._generate_openai(
            "hi", "CALM_EQUILIBRIUM", {"Dopamine": 0.2}, {"effective_temperature": 0.7}
        )
        assert res_http is None
    finally:
        if old_env is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = old_env

    # 9. scrape_website_texts catches SSRF validation errors cleanly and returns []
    from real_world_datasets import RealWorldWebFeeder

    assert RealWorldWebFeeder.scrape_website_texts("http://127.0.0.1:8000/secret") == []

    # 10. MemoryEngine backfills NULL embeddings once and ignores corrupt embedding JSON
    import sqlite3
    from memory_engine import MemoryEngine

    embed_calls = []

    def _counting_embedder(txt: str):
        embed_calls.append(txt)
        return [1.0, 0.0, 0.0, 0.0]

    mem_bf = MemoryEngine(tmp_path / "bf_mem.sqlite3")
    mid1 = mem_bf.remember("u_bf", "Legacy memory without stored embedding", importance=0.5)
    mid2 = mem_bf.remember("u_bf", "Corrupt embedding memory", importance=0.5)
    with sqlite3.connect(mem_bf.db_path) as conn:
        conn.execute("UPDATE memories SET embedding_json='not-valid-json' WHERE id=?", (mid2,))
    mem_bf.set_embedder(_counting_embedder)
    res_q1 = mem_bf.retrieve_memories("u_bf", "Legacy memory", limit=5)
    assert any(r["id"] == mid1 for r in res_q1)
    first_call_count = len(embed_calls)
    # Second query should reuse the persisted backfill instead of re-embedding mid1
    mem_bf.retrieve_memories("u_bf", "Legacy memory", limit=5)
    assert len(embed_calls) == first_call_count + 1  # only the query itself was embedded
