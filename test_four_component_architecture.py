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
    from ai_architecture import UnifiedAISystem
    from bpe_tokenizer import BPETokenizer
    from transformer_chat import TransformerConversationEngine
    from transformer_language_model import TransformerConfig, TransformerLanguageModel
    import web_ui_app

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
