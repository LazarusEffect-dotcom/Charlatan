"""Comprehensive verification suite for the TRYING_AGI Transformer + LoRA architecture."""
from __future__ import annotations

import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent


def test_no_gru_references_remain():
    forbidden = (
        "nn.GRU",
        "gru_language_model",
        "gru_language_chat",
        "GRULanguageModel",
        "GRUConfig",
        "neural_response_generator",
        "english_tokenizer",
        "_gru_model",
        "/api/model/3b/",
        "gru_3b",
    )
    targets = [
        p for p in sorted(ROOT.glob("*.py")) if p.name != "test_transformer_architecture.py"
    ] + [
        ROOT / "ui_template.html",
        ROOT / "index.html",
        ROOT / "kaggle_affective_trainer.ipynb",
        ROOT / "kaggle_deployment" / "kaggle_affective_trainer.ipynb",
    ]
    for path in targets:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for needle in forbidden:
            assert needle not in text, f"Found legacy GRU reference {needle!r} in {path}"


def test_all_root_python_files_compile():
    py_files = sorted(ROOT.glob("*.py"))
    assert len(py_files) >= 10
    for py_file in py_files:
        py_compile.compile(str(py_file), doraise=True)


def test_bpe_tokenizer_contracts(tmp_path):
    from bpe_tokenizer import (
        ASSISTANT,
        BOS_ID,
        EOS_ID,
        PAD_ID,
        SPECIAL_TOKENS,
        SYSTEM,
        UNK_ID,
        USER,
        BPETokenizer,
    )

    corpus = [
        "Hello world! Transformers use causal self-attention and rotary embeddings.",
        "Parameter-efficient fine-tuning with LoRA freezes base weights.",
        "Clean English text helps small language models converge quickly.",
    ] * 10
    tok = BPETokenizer.train(corpus, vocab_size=512, min_frequency=1)

    for idx, sp in enumerate(SPECIAL_TOKENS):
        assert tok._tokenizer.token_to_id(sp) == idx

    vocab_dump = tok._tokenizer.get_vocab()
    assert not any(k.startswith("<|token_") for k in vocab_dump), "Dummy token padding must not exist"

    sample = "Transformers & LoRA work cleanly together!"
    encoded = tok.encode(sample, add_bos=True, add_eos=True)
    assert encoded[0] == BOS_ID
    assert encoded[-1] == EOS_ID
    assert tok.decode(encoded, skip_special_tokens=True) == sample

    exempt = tok.whitespace_or_punct_ids()
    space_ids = tok.encode(" ")
    period_ids = tok.encode(".")
    assert all(sid in exempt for sid in space_ids)
    assert all(pid in exempt for pid in period_ids)

    history = [
        {"role": "user", "content": f"Turn {i} " * 20} for i in range(6)
    ]
    prompt_ids = tok.format_chat_prompt(
        user_text="Final question?",
        system_prompt="System directive pinned.",
        history=history,
        max_seq_len=64,
    )
    assert prompt_ids[0] == BOS_ID
    assert len(prompt_ids) <= 64
    decoded_prompt = tok.decode(prompt_ids, skip_special_tokens=False)
    assert SYSTEM in decoded_prompt
    assert "System directive pinned." in decoded_prompt
    assert USER in decoded_prompt
    assert ASSISTANT in decoded_prompt

    tok_file = tmp_path / "tokenizer.json"
    tok.save(tok_file)
    reloaded = BPETokenizer.from_file(tok_file)
    assert reloaded.encode(sample) == tok.encode(sample)
    assert PAD_ID == 0 and UNK_ID == 1


def test_transformer_presets_and_causality():
    from transformer_language_model import TransformerConfig, TransformerLanguageModel

    tiny = TransformerConfig.config_tiny()
    small = TransformerConfig.config_small()
    sweet = TransformerConfig.config_sweet_spot()
    large = TransformerConfig.config_large()
    assert 3_500_000 <= tiny.compute_parameter_count()["total_parameters"] <= 6_000_000
    assert 25_000_000 <= small.compute_parameter_count()["total_parameters"] <= 35_000_000
    assert 60_000_000 <= sweet.compute_parameter_count()["total_parameters"] <= 75_000_000
    assert sweet.vocab_size == 16384 and sweet.max_seq_len == 1024
    assert 95_000_000 <= large.compute_parameter_count()["total_parameters"] <= 110_000_000

    cfg = TransformerConfig.config_tiny(vocab_size=256, max_seq_len=64)
    model = TransformerLanguageModel(cfg)
    model.eval()

    x1 = torch.tensor([[2, 10, 20, 30, 40, 50]], dtype=torch.long)
    x2 = torch.tensor([[2, 10, 20, 30, 99, 105]], dtype=torch.long)
    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)
    # Positions 0..3 must be identical despite changing tokens at positions 4..5
    assert torch.allclose(logits1[:, :4, :], logits2[:, :4, :], atol=1e-5)


def test_gradient_checkpointing_full_and_lora():
    from transformer_language_model import TransformerConfig, TransformerLanguageModel

    cfg = TransformerConfig.config_tiny(vocab_size=256, max_seq_len=64)
    x = torch.tensor([[2, 11, 22, 33, 44]], dtype=torch.long)
    y = torch.tensor([[11, 22, 33, 44, 3]], dtype=torch.long)

    # Full training with gradient checkpointing
    m_full = TransformerLanguageModel(cfg)
    m_full.gradient_checkpointing_enable()
    m_full.train()
    logits, _ = m_full(x)
    loss = torch.nn.functional.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))
    loss.backward()
    assert m_full.layers[0].attn.q_proj.weight.grad is not None
    assert m_full.layers[-1].mlp.down_proj.weight.grad is not None

    # LoRA training with gradient checkpointing (base embeddings frozen)
    m_lora = TransformerLanguageModel(cfg)
    m_lora.enable_lora(rank=4, alpha=8.0, dropout=0.0, train_affect_bridge=True)
    m_lora.gradient_checkpointing_enable()
    m_lora.train()
    logits_l, _ = m_lora(x)
    loss_l = torch.nn.functional.cross_entropy(logits_l.view(-1, cfg.vocab_size), y.view(-1))
    loss_l.backward()
    for name, p in m_lora.named_parameters():
        if ".lora_A" in name or ".lora_B" in name:
            assert p.grad is not None, f"LoRA param {name} missing grad under gradient checkpointing"
        elif not p.requires_grad:
            assert p.grad is None, f"Frozen param {name} unexpectedly received grad"


def test_open_crawl_filter_and_multiturn_masking():
    from bpe_tokenizer import EOS_ID, BPETokenizer
    from finetune_lora import encode_masked_conversation
    from train_language_model import filter_crawl_document

    # 1. Quality filter checks
    good_text = (
        "Photosynthesis is the biological process by which green plants convert sunlight, "
        "water, and carbon dioxide into glucose and oxygen inside chloroplasts."
    )
    assert filter_crawl_document({"text": good_text, "int_score": 4, "language_score": 0.95}) == good_text
    assert filter_crawl_document({"text": good_text, "int_score": 2, "language_score": 0.95}) is None
    assert (
        filter_crawl_document(
            {
                "text": "Accept all cookies to continue. Read our privacy policy and terms of service. Add to cart now!",
                "int_score": 5,
            }
        )
        is None
    )
    assert filter_crawl_document({"text": "1234567890 !@#$%^&*() 0987654321 " * 6, "int_score": 5}) is None
    assert filter_crawl_document({"text": "Too short.", "int_score": 5}) is None

    # 2. Multi-turn conversation masking checks (3 user/assistant turns)
    corpus = [
        "Explain photosynthesis clearly. Plants convert sunlight into chemical energy.",
        "What about cellular respiration? Cells break down glucose to produce ATP.",
        "How are they connected? The outputs of one feed directly into the other.",
    ] * 4
    tok = BPETokenizer.train(corpus, vocab_size=512, min_frequency=1)
    turns = [
        {"role": "user", "content": "Explain photosynthesis."},
        {"role": "assistant", "content": "Plants convert sunlight into glucose."},
        {"role": "user", "content": "What about respiration?"},
        {"role": "assistant", "content": "Cells release energy as ATP."},
        {"role": "user", "content": "How are they linked?"},
        {"role": "assistant", "content": "They form a complementary energy cycle."},
    ]
    inp, tgt = encode_masked_conversation(
        tok, turns, max_seq_len=256, system_prompt="Be clear and educational."
    )
    assert len(inp) == len(tgt)
    assert tgt[0] == -100
    supervised = [t for t in tgt if t != -100]
    assert supervised.count(EOS_ID) == 3
    decoded_supervised = tok.decode(supervised, skip_special_tokens=True)
    assert "Plants convert sunlight into glucose." in decoded_supervised
    assert "Cells release energy as ATP." in decoded_supervised
    assert "They form a complementary energy cycle." in decoded_supervised
    assert "Explain photosynthesis." not in decoded_supervised
    assert "What about respiration?" not in decoded_supervised
    assert "Be clear and educational." not in decoded_supervised


def test_kv_cache_and_affect_bridge():
    from transformer_language_model import TransformerConfig, TransformerLanguageModel

    cfg = TransformerConfig.config_tiny(vocab_size=256, max_seq_len=64)
    model = TransformerLanguageModel(cfg)
    model.eval()

    ids = torch.tensor([[2, 12, 34, 56, 78]], dtype=torch.long)
    with torch.no_grad():
        full_logits, _ = model(ids, use_cache=False)

        prefill_logits, past_kv = model(ids[:, :3], use_cache=True)
        step4_logits, past_kv = model(ids[:, 3:4], past_key_values=past_kv, use_cache=True)
        step5_logits, _ = model(ids[:, 4:5], past_key_values=past_kv, use_cache=True)

    assert torch.allclose(full_logits[:, :3, :], prefill_logits, atol=1e-4)
    assert torch.allclose(full_logits[:, 3:4, :], step4_logits, atol=1e-4)
    assert torch.allclose(full_logits[:, 4:5, :], step5_logits, atol=1e-4)

    # Zero-gated affect bridge produces identical logits at init
    h_aff = torch.tensor([[0.8, 0.2, 0.5, 0.1, 0.9, 0.7, 0.6, 0.1]], dtype=torch.float32)
    with torch.no_grad():
        aff_logits_zero, _ = model(ids, h_affect=h_aff)
    assert torch.allclose(full_logits, aff_logits_zero, atol=1e-6)

    # Non-zero gate actively modulates logits
    with torch.no_grad():
        model.affect_bridge.affect_gate.fill_(1.0)
        aff_logits_active, _ = model(ids, h_affect=h_aff)
    assert not torch.allclose(full_logits, aff_logits_active, atol=1e-5)


def test_lora_freeze_train_save_load_and_merge(tmp_path):
    from transformer_language_model import TransformerConfig, TransformerLanguageModel

    cfg = TransformerConfig.config_tiny(vocab_size=256, max_seq_len=64)
    model = TransformerLanguageModel(cfg)
    stats = model.enable_lora(rank=4, alpha=8.0, dropout=0.0, train_affect_bridge=True)
    assert stats["is_lora_enabled"] is True
    assert stats["trainable_percent"] < 10.0

    for name, p in model.named_parameters():
        if ".lora_A" in name or ".lora_B" in name or name.startswith("affect_bridge."):
            assert p.requires_grad is True
        else:
            assert p.requires_grad is False

    x = torch.tensor([[2, 15, 25, 35, 45]], dtype=torch.long)
    y = torch.tensor([[15, 25, 35, 45, 3]], dtype=torch.long)
    h_aff = torch.tensor([[0.4, 0.6, 0.3, 0.1, 0.1, 0.2, 0.1, 0.7]], dtype=torch.float32)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        logits, _ = model(x, h_affect=h_aff)
        loss = torch.nn.functional.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))
        opt.zero_grad()
        loss.backward()
        for name, p in model.named_parameters():
            if not p.requires_grad:
                assert p.grad is None, f"Frozen param {name} unexpectedly received gradient"
        opt.step()

    model.eval()
    with torch.no_grad():
        lora_logits, _ = model(x, h_affect=h_aff)

    base_path = tmp_path / "base.pt"
    adapter_path = tmp_path / "lora.pt"
    model.save_lora_adapters(adapter_path)

    # Save an unadapted base model to verify loading adapters onto base restores identical logits
    fresh_base = TransformerLanguageModel(cfg)
    fresh_base.load_state_dict(
        {
            k: v
            for k, v in model.state_dict().items()
            if ".lora_A" not in k and ".lora_B" not in k
        },
        strict=False,
    )
    # Strip `.base_layer` key prefix to simulate original pre-LoRA base checkpoint
    clean_sd = {}
    for k, v in model.state_dict().items():
        if ".lora_A" in k or ".lora_B" in k:
            continue
        clean_sd[k.replace(".base_layer.", ".")] = v
    fresh_base.load_state_dict(clean_sd, strict=True)
    fresh_base.save_checkpoint(base_path)

    reloaded, _, _ = TransformerLanguageModel.from_checkpoint(base_path, lora_path=adapter_path)
    with torch.no_grad():
        reloaded_logits, _ = reloaded(x, h_affect=h_aff)
    assert torch.allclose(lora_logits, reloaded_logits, atol=1e-5)

    reloaded.merge_lora()
    assert reloaded.lora_config is None
    with torch.no_grad():
        merged_logits, _ = reloaded(x, h_affect=h_aff)
    assert torch.allclose(lora_logits, merged_logits, atol=1e-5)


def test_end_to_end_pretrain_lora_and_generate(tmp_path):
    from bpe_tokenizer import BPETokenizer
    from finetune_lora import encode_masked_chat_example

    pretrain_dir = tmp_path / "pretrain"
    lora_dir = tmp_path / "lora"
    merged_ckpt = tmp_path / "merged.pt"

    cmd_pre_1 = [
        sys.executable,
        str(ROOT / "train_language_model.py"),
        "--preset",
        "tiny",
        "--data",
        str(ROOT / "sample_general_language.jsonl"),
        "--epochs",
        "1",
        "--batch-size",
        "2",
        "--block-size",
        "64",
        "--vocab-size",
        "512",
        "--save-every",
        "1",
        "--grad-checkpoint",
        "--output",
        str(pretrain_dir),
    ]
    res_pre_1 = subprocess.run(cmd_pre_1, cwd=str(ROOT), capture_output=True, text=True, check=True)
    assert (pretrain_dir / "train_tokens.bin").exists()
    assert (pretrain_dir / "val_tokens.bin").exists()
    assert (pretrain_dir / "latest_checkpoint.pt").exists()
    assert (pretrain_dir / "base_pretrained.pt").exists()
    assert (pretrain_dir / "tokenizer.json").exists(), res_pre_1.stdout

    # Resume with --auto-resume for epoch 2 reusing packed bins
    cmd_pre_2 = [
        sys.executable,
        str(ROOT / "train_language_model.py"),
        "--preset",
        "tiny",
        "--epochs",
        "2",
        "--batch-size",
        "2",
        "--block-size",
        "64",
        "--save-every",
        "1",
        "--auto-resume",
        "--grad-checkpoint",
        "--output",
        str(pretrain_dir),
    ]
    res_pre_2 = subprocess.run(cmd_pre_2, cwd=str(ROOT), capture_output=True, text=True, check=True)
    assert "Reusing packed token bins" in res_pre_2.stdout

    # Verify prompt masking helper sets prefix labels to -100 and keeps assistant targets
    tok = BPETokenizer.from_file(pretrain_dir / "tokenizer.json")
    inp, tgt = encode_masked_chat_example(
        tok, "What is a Transformer?", "A neural network with self-attention.", max_seq_len=64
    )
    assert len(inp) == len(tgt)
    assert tgt[0] == -100
    assert any(t != -100 for t in tgt)

    cmd_lora = [
        sys.executable,
        str(ROOT / "finetune_lora.py"),
        "--base-checkpoint",
        str(pretrain_dir / "base_pretrained.pt"),
        "--data",
        str(ROOT / "train_conversations.jsonl"),
        "--epochs",
        "2",
        "--batch-size",
        "2",
        "--lora-rank",
        "4",
        "--grad-checkpoint",
        "--output",
        str(lora_dir),
        "--merge-output",
        str(merged_ckpt),
    ]
    subprocess.run(cmd_lora, cwd=str(ROOT), capture_output=True, text=True, check=True)
    assert (lora_dir / "lora_adapter.pt").exists()
    assert merged_ckpt.exists()

    cmd_gen = [
        sys.executable,
        str(ROOT / "generate_language.py"),
        "--checkpoint",
        str(pretrain_dir / "base_pretrained.pt"),
        "--lora",
        str(lora_dir / "lora_adapter.pt"),
        "--prompt",
        "Hello",
        "--max-new-tokens",
        "16",
    ]
    res_gen = subprocess.run(cmd_gen, cwd=str(ROOT), capture_output=True, text=True, check=True)
    assert res_gen.returncode == 0


def test_app_and_bridge_integration():
    from affective_response_system import AffectiveResponseSystem
    from llm_steering_bridge import LLMSteeringBridge
    import web_ui_app

    bridge = LLMSteeringBridge.get_instance()
    status = bridge.load_transformer_model(preset="tiny", vocab_size=512, max_seq_len=64)
    assert status["loaded"] is True
    assert status["num_layers"] == 4
    out = bridge.generate_transformer_text(
        prompt="Status report?",
        max_new_tokens=8,
        h_affect=[0.2, 0.6, 0.3, 0.1, 0.05, 0.1, 0.1, 0.7],
    )
    assert isinstance(out, str)
    bridge.unload_transformer_model()

    ars = AffectiveResponseSystem()
    turn = ars.process_user_turn("Everything is stable and running smoothly.")
    assert "response_text" in turn and len(turn["response_text"]) > 0
    assert web_ui_app.app is not None


def test_multiturn_eos_parity_and_document_masking(tmp_path):
    from bpe_tokenizer import BOS_ID, EOS_ID, BPETokenizer
    from finetune_lora import encode_masked_conversation
    from train_language_model import build_document_causal_mask, mask_cross_doc_targets
    from transformer_language_model import TransformerConfig, TransformerLanguageModel

    corpus = [
        "Explain attention cleanly. Attention lets tokens weight relevant context.",
        "What is RoPE? RoPE rotates query and key projections by position.",
    ] * 6
    tok = BPETokenizer.train(corpus, vocab_size=512, min_frequency=1)

    # 1. Inference format_chat_prompt matches Stage-2 SFT multi-turn <eos> tokens exactly
    history = [
        {"role": "user", "content": "Explain attention cleanly."},
        {"role": "assistant", "content": "Attention lets tokens weight relevant context."},
    ]
    infer_ids = tok.format_chat_prompt(
        user_text="What is RoPE?",
        system_prompt="Be concise.",
        history=history,
    )
    train_inp, _ = encode_masked_conversation(
        tok,
        turns=history
        + [
            {"role": "user", "content": "What is RoPE?"},
            {"role": "assistant", "content": "RoPE rotates projections."},
        ],
        max_seq_len=256,
        system_prompt="Be concise.",
    )
    assert EOS_ID in infer_ids, "Historical assistant turn must preserve EOS_ID at inference"
    assert train_inp[: len(infer_ids)] == infer_ids

    # 2. Document-boundary causal mask blocks cross-document attention
    doc_batch = torch.tensor([[BOS_ID, 10, 11, EOS_ID, BOS_ID, 20, 21, EOS_ID]], dtype=torch.long)
    mask = build_document_causal_mask(doc_batch)
    assert mask.shape == (1, 1, 8, 8)
    # Token at index 5 (doc 2) must NOT attend to index 1 (doc 1)
    assert bool(mask[0, 0, 5, 1]) is False
    # Token at index 5 (doc 2) CAN attend to index 4 (BOS of doc 2) and index 5 (self)
    assert bool(mask[0, 0, 5, 4]) is True
    assert bool(mask[0, 0, 5, 5]) is True

    # Cross-document target <eos> -> <bos> is masked to -100
    x_seq = doc_batch[:, :-1]
    y_seq = doc_batch[:, 1:]
    y_masked = mask_cross_doc_targets(x_seq, y_seq)
    assert int(y_masked[0, 3].item()) == -100

    # 3. Greedy decoding (temperature=0), streaming, and batched generation
    cfg = TransformerConfig.config_tiny(vocab_size=tok.vocab_size, max_seq_len=64)
    model = TransformerLanguageModel(cfg)
    model.eval()
    prompt = torch.tensor([[BOS_ID, 10, 11, 12]], dtype=torch.long)
    g1 = model.generate(prompt, max_new_tokens=6, temperature=0.0)
    g2 = model.generate(prompt, max_new_tokens=6, temperature=0.0)
    assert g1 == g2, "temperature=0.0 must produce deterministic greedy tokens"

    streamed = list(model.generate_stream(prompt, max_new_tokens=6, temperature=0.0))
    assert streamed == g1

    batched_in = torch.tensor([[0, BOS_ID, 10, 11], [BOS_ID, 12, 13, 14]], dtype=torch.long)
    batched_mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.long)
    batched_out = model.generate(
        batched_in, max_new_tokens=5, temperature=0.0, attention_mask=batched_mask
    )
    assert isinstance(batched_out, list) and len(batched_out) == 2
    assert all(isinstance(seq, list) for seq in batched_out)

    # 4. LLMSteeringBridge refuses to substitute an untrained tokenizer if tokenizer.json is missing
    from llm_steering_bridge import LLMSteeringBridge

    lonely_ckpt = tmp_path / "orphan.pt"
    model.save_checkpoint(lonely_ckpt, tokenizer_file="missing_tok.json", extra={"run_path": tmp_path})
    # Verify normalized Path metadata reloads cleanly under weights_only=True
    reloaded_meta, _, ck_meta = TransformerLanguageModel.from_checkpoint(lonely_ckpt)
    assert ck_meta["run_path"] == str(tmp_path)
    assert reloaded_meta is not None

    # Verify 4D all-True mask still stays strictly causal
    all_true_4d = torch.ones((1, 1, 4, 4), dtype=torch.bool)
    causal_4d = TransformerLanguageModel._build_sdpa_mask(all_true_4d, seq_len=4, past_len=0, device=torch.device("cpu"))
    assert bool(causal_4d[0, 0, 0, 3]) is False and bool(causal_4d[0, 0, 3, 0]) is True

    # Verify non-2D masks are rejected at generation entry points
    with pytest.raises(ValueError):
        model.generate(prompt, max_new_tokens=2, attention_mask=all_true_4d)

    # Verify all-NaN score recovery still excludes forbidden token IDs
    from bpe_tokenizer import FORBIDDEN_GEN_IDS

    nan_scores = torch.full((32,), float("nan"))
    greedy_tok = TransformerLanguageModel._sample_next_token(
        nan_scores, [], temperature=0.0, top_k=0, top_p=1.0, repetition_penalty=1.0, repetition_window=8, exempt=set()
    )
    stoch_tok = TransformerLanguageModel._sample_next_token(
        nan_scores, [], temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0, repetition_window=8, exempt=set()
    )
    assert greedy_tok not in FORBIDDEN_GEN_IDS and stoch_tok not in FORBIDDEN_GEN_IDS

    bridge = LLMSteeringBridge()
    with pytest.raises(FileNotFoundError):
        bridge.load_transformer_model(checkpoint_path=str(lonely_ckpt))
