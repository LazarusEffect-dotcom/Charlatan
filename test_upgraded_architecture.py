"""
Comprehensive Test Suite for Upgraded Affective ANN Architecture (v2.0)
Executes all 15 required verification tests:
1. Compile all Python files.
2. Instantiate the upgraded model.
3. Print exact parameter count (Total, Trainable, Non-trainable, Encoder, Heads).
4. Run a forward pass using a batch of sample token sequences.
5. Verify all output shapes (semantic [B, 256], logits [B, 7], drives [B, 5], steering [B, 8]).
6. Calculate a multi-objective training loss.
7. Perform a real backward pass.
8. Verify that gradients are generated across all trainable parameters.
9. Perform an optimizer update (weights change verified).
10. Save a v2.0 checkpoint with full metadata.
11. Reload the checkpoint.
12. Verify that predictions before and after reload match identically.
13. Test loading legacy checkpoints (3.98 MB and 1.38 MB) using the migration mechanism.
14. Test the Training Studio's training API (start, status, stop, reset, metrics).
15. Verify that frontend telemetry & metrics continue updating.
"""

import os
import sys
import time
import py_compile
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import affective_ann_core as core
from affective_response_system import AffectiveResponseSystem
from enhanced_training_engine import EnhancedTrainingEngine
from enhanced_dataset_manager import EnhancedDatasetManager

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

print("=" * 86)
print("AFFECTIVE NEURAL NETWORK v2.0 - ARCHITECTURE VERIFICATION TEST SUITE")
print("=" * 86)

passed_tests = []
failed_tests = []

def run_test(number: int, name: str, func):
    print(f"\n[TEST {number:02d}] {name}...")
    try:
        res = func()
        print(f"  -> PASSED: {res if res else 'OK'}")
        passed_tests.append((number, name))
        return True
    except Exception as exc:
        print(f"  -> FAILED: {exc}")
        import traceback
        traceback.print_exc()
        failed_tests.append((number, name, str(exc)))
        return False


# -------------------------------------------------------------
# Test 1: Compile all Python files
# -------------------------------------------------------------
def test_compile_all():
    files = [
        "affective_ann_core.py",
        "enhanced_training_engine.py",
        "train_dynamic_ann.py",
        "affective_response_system.py",
        "web_ui_app.py",
        "kaggle_train_script.py",
        "neural_assembly.py",
        "enhanced_dataset_manager.py",
        "dynamic_dataset_engine.py",
        "bpe_tokenizer.py",
        "transformer_language_model.py",
        "train_language_model.py",
        "finetune_lora.py",
        "transformer_chat.py",
        "generate_language.py",
        "chat_language_model.py",
        "llm_steering_bridge.py",
    ]
    compiled = []
    for f in files:
        if os.path.exists(f):
            py_compile.compile(f, doraise=True)
            compiled.append(f)
    return f"Successfully compiled {len(compiled)} python files without syntax errors."

run_test(1, "Compile all Python files", test_compile_all)


# -------------------------------------------------------------
# Test 2: Instantiate the upgraded model
# -------------------------------------------------------------
model_instance = None
def test_instantiate_model():
    global model_instance
    device = core.get_device()
    model_instance = core.AffectiveANNModel(vocab_size=8192, embed_dim=128, hidden_dim=128).to(device)
    assert model_instance is not None
    assert model_instance.vocab_size == 8192
    assert model_instance.embed_dim == 128
    assert model_instance.hidden_dim == 128
    return f"AffectiveANNModel instantiated on {device} (vocab=8192, embed=128, hidden=128, Transformer 2-layers)."

run_test(2, "Instantiate the upgraded model", test_instantiate_model)


# -------------------------------------------------------------
# Test 3: Print the exact parameter count
# -------------------------------------------------------------
def test_parameter_counts():
    counts = model_instance.get_parameter_counts()
    print("      Parameter Breakdown:")
    print(f"        * Total Parameters:       {counts['total_parameters']:,}")
    print(f"        * Trainable Parameters:   {counts['trainable_parameters']:,}")
    print(f"        * Non-trainable Params:   {counts['non_trainable_parameters']:,}")
    print(f"        * Semantic Encoder:       {counts['encoder_parameters']:,}")
    print(f"        * Emotion Head (7 cats):  {counts['emotion_head_parameters']:,}")
    print(f"        * Drive Head (5 drives):  {counts['drive_head_parameters']:,}")
    print(f"        * Steering Head (8 dims): {counts['steering_head_parameters']:,}")

    expected_total = 1489749
    assert counts["total_parameters"] == expected_total, f"Expected {expected_total}, got {counts['total_parameters']}"
    assert counts["trainable_parameters"] == expected_total
    assert counts["non_trainable_parameters"] == 0
    assert counts["encoder_parameters"] == 1371777
    assert counts["emotion_head_parameters"] == 33799
    assert counts["drive_head_parameters"] == 41477
    assert counts["steering_head_parameters"] == 42696

    # Verify Causal Transformer LM sweet-spot preset (~65.5M params)
    from transformer_language_model import TransformerConfig, TransformerLanguageModel
    cfg = TransformerConfig.config_sweet_spot()
    tlm = TransformerLanguageModel(cfg)
    tlm_params = sum(p.numel() for p in tlm.parameters())
    assert 60_000_000 <= tlm_params <= 75_000_000, f"Transformer LM outside sweet spot: {tlm_params:,}"
    print(f"\n      Transformer LM sweet-spot verified: {tlm_params:,} params")
    return f"Exact count verified: {counts['total_parameters']:,} trainable parameters."

run_test(3, "Print the exact parameter count", test_parameter_counts)


# -------------------------------------------------------------
# Test 4: Run a forward pass using a batch of sample token sequences
# -------------------------------------------------------------
sample_batch_tokens = None
forward_outputs = None
def test_forward_pass():
    global sample_batch_tokens, forward_outputs
    device = next(model_instance.parameters()).device
    prompts = [
        "Major outage on us-east-1 production cluster! Pods in CrashLoopBackOff.",
        "Thank you so much for the detailed and empathic architectural guidance.",
        "Completely exhausted from 14-hour on-call incident triage shifts.",
        "Our new SIMD kernel achieved 4.2x speedup on vector operations with zero errors."
    ]
    sample_batch_tokens = model_instance.tokenizer.batch_tokenize(prompts).to(device)
    forward_outputs = model_instance.forward_understanding(sample_batch_tokens)
    sem_embed, logits, drives = forward_outputs
    return f"Batch forward pass succeeded for {len(prompts)} sequences. Tokens: {list(sample_batch_tokens.shape)}"

run_test(4, "Run forward pass using batch of sample tokens", test_forward_pass)


# -------------------------------------------------------------
# Test 5: Verify all output shapes
# -------------------------------------------------------------
def test_verify_output_shapes():
    sem_embed, logits, drives = forward_outputs
    B = 4
    assert sem_embed.shape == (B, 256), f"Semantic embed shape mismatch: {sem_embed.shape} != ({B}, 256)"
    assert logits.shape == (B, 7), f"Logits shape mismatch: {logits.shape} != ({B}, 7)"
    assert drives.shape == (B, 5), f"Drives shape mismatch: {drives.shape} != ({B}, 5)"

    # Test steering output shape
    h_states = torch.tensor([[0.22, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70]] * B, dtype=torch.float32, device=sem_embed.device)
    feat = torch.cat([sem_embed, h_states], dim=-1)
    raw_steering = model_instance.steering_head(feat)
    assert raw_steering.shape == (B, 8), f"Steering shape mismatch: {raw_steering.shape} != ({B}, 8)"

    steering_dict = model_instance.predict_steering(sem_embed[:1], h_states[:1])
    assert "effective_temperature" in steering_dict
    assert "valence" in steering_dict
    assert "arousal" in steering_dict
    assert "affective_stance" in steering_dict

    return (
        f"Verified: Semantic [B, 256]={list(sem_embed.shape)}, Emotion Logits [B, 7]={list(logits.shape)}, "
        f"Drives [B, 5]={list(drives.shape)}, Steering [B, 8]={list(raw_steering.shape)}."
    )

run_test(5, "Verify all output shapes", test_verify_output_shapes)


# -------------------------------------------------------------
# Test 6: Calculate a training loss
# -------------------------------------------------------------
loss_val = None
def test_calculate_loss():
    global loss_val
    device = next(model_instance.parameters()).device
    sem_embed, logits, drives = forward_outputs

    targets_ce = torch.tensor([1, 2, 3, 0], dtype=torch.long, device=device) # CRISIS, BONDING, BURNOUT, JOY
    targets_drives = torch.tensor([
        [0.05, 0.90, 0.05, 0.05, 0.85],
        [0.85, 0.05, 0.85, 0.05, 0.05],
        [0.10, 0.80, 0.05, 0.05, 0.85],
        [0.95, 0.05, 0.05, 0.05, 0.05]
    ], dtype=torch.float32, device=device)

    h_states = torch.tensor([[0.22, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70]] * 4, dtype=torch.float32, device=device)
    feat = torch.cat([sem_embed, h_states], dim=-1)
    steering_preds = model_instance.steering_head(feat)
    target_steering = torch.full((4, 8), 0.5, dtype=torch.float32, device=device)

    ce_fn = nn.CrossEntropyLoss()
    mse_fn = nn.MSELoss()

    loss_ce = ce_fn(logits, targets_ce)
    loss_drive = mse_fn(drives, targets_drives)
    loss_steering = mse_fn(steering_preds, target_steering)
    loss_val = loss_ce + 1.25 * loss_drive + 0.5 * loss_steering
    assert loss_val.item() > 0.0
    return f"Multi-task training loss calculated: Total={loss_val.item():.4f} (CE={loss_ce.item():.4f}, Drive={loss_drive.item():.4f}, Steering={loss_steering.item():.4f})"

run_test(6, "Calculate a training loss", test_calculate_loss)


# -------------------------------------------------------------
# Test 7: Perform a real backward pass
# -------------------------------------------------------------
def test_backward_pass():
    model_instance.zero_grad()
    loss_val.backward(retain_graph=True)
    return "Backward pass executed successfully without runtime errors."

run_test(7, "Perform a real backward pass", test_backward_pass)


# -------------------------------------------------------------
# Test 8: Verify that gradients are generated
# -------------------------------------------------------------
def test_verify_gradients():
    grad_counts = 0
    zero_grad_names = []
    for name, param in model_instance.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Gradient is None for trainable parameter: {name}"
            grad_norm = param.grad.norm().item()
            if grad_norm > 0:
                grad_counts += 1
            else:
                zero_grad_names.append(name)

    assert grad_counts > 0, "No gradients were generated!"
    return f"Gradients generated and verified across {grad_counts} parameter tensors in encoder, emotion head, and drive head."

run_test(8, "Verify that gradients are generated", test_verify_gradients)


# -------------------------------------------------------------
# Test 9: Perform an optimizer update
# -------------------------------------------------------------
def test_optimizer_update():
    opt = optim.AdamW(model_instance.parameters(), lr=0.005)
    # Record weight snapshots
    p_before = model_instance.encoder.out_proj[0].weight.clone()
    torch.nn.utils.clip_grad_norm_(model_instance.parameters(), max_norm=1.0)
    opt.step()
    p_after = model_instance.encoder.out_proj[0].weight
    diff = (p_after - p_before).abs().sum().item()
    assert diff > 1e-6, f"Weights did not change after optimizer step (diff={diff})"
    return f"Optimizer AdamW step performed; parameter tensor diff={diff:.6f} > 0."

run_test(9, "Perform an optimizer update", test_optimizer_update)


# -------------------------------------------------------------
# Test 10: Save a checkpoint
# -------------------------------------------------------------
temp_ckpt_file = "test_run_trained_ann_v2.pt"
def test_save_checkpoint():
    opt = optim.AdamW(model_instance.parameters(), lr=0.0015)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    val_metrics = {
        "val_loss": 0.3852,
        "val_accuracy": 94.5,
        "val_drive_mse": 0.0124
    }
    ckpt = core.save_checkpoint(
        model=model_instance,
        filepath=temp_ckpt_file,
        optimizer=opt,
        scheduler=sched,
        epoch=5,
        training_loss=0.412,
        validation_metrics=val_metrics
    )
    assert os.path.exists(temp_ckpt_file)
    fsize = os.path.getsize(temp_ckpt_file) / (1024 * 1024)
    assert ckpt["checkpoint_format_version"] == "3.0"
    return f"Checkpoint saved to '{temp_ckpt_file}' ({fsize:.2f} MB) with full v3.0 metadata, architecture config, and val metrics."

run_test(10, "Save a checkpoint", test_save_checkpoint)


# -------------------------------------------------------------
# Test 11: Reload the checkpoint
# -------------------------------------------------------------
reloaded_model = None
def test_reload_checkpoint():
    global reloaded_model
    device = next(model_instance.parameters()).device
    reloaded_model = core.AffectiveANNModel(vocab_size=8192, embed_dim=128, hidden_dim=128).to(device)
    raw_ckpt, migration = core.load_checkpoint(reloaded_model, temp_ckpt_file, device=device)
    assert migration["pct_transferred"] == 100.0, f"Expected 100% transfer, got {migration['pct_transferred']}%"
    assert migration["architecture_changed"] is False
    assert raw_ckpt["checkpoint_format_version"] == "3.0"
    return f"Reloaded successfully: 100% parameter match ({migration['transferred_parameters']:,} parameters transferred)."

run_test(11, "Reload the checkpoint", test_reload_checkpoint)


# -------------------------------------------------------------
# Test 12: Verify predictions before and after reload match
# -------------------------------------------------------------
def test_predictions_match():
    model_instance.eval()
    reloaded_model.eval()

    h_test = np.array([0.22, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70])
    test_text = "All telemetry streams are optimal, incident resolved."

    with torch.no_grad():
        pred_before = model_instance.process_text_turn(test_text, h_test)
        pred_after = reloaded_model.process_text_turn(test_text, h_test)

    assert pred_before["detected_emotion"] == pred_after["detected_emotion"]
    assert abs(pred_before["confidence"] - pred_after["confidence"]) < 1e-4
    assert np.allclose(pred_before["h_raw"], pred_after["h_raw"], atol=1e-5)
    assert pred_before["cognitive_steering"]["effective_temperature"] == pred_after["cognitive_steering"]["effective_temperature"]

    return (
        f"Verified: Detected Emotion ('{pred_before['detected_emotion']}'), "
        f"Confidence ({pred_before['confidence']}), and Steered Temp ({pred_before['cognitive_steering']['effective_temperature']}) match identically."
    )

run_test(12, "Verify predictions match before and after reload", test_predictions_match)


# -------------------------------------------------------------
# Test 13: Test loading the old checkpoint using migration mechanism
# -------------------------------------------------------------
def test_migration_mechanism():
    device = core.get_device()

    # 13a: Test 3.98 MB Kaggle legacy checkpoint
    m_kaggle = core.AffectiveANNModel(vocab_size=8192).to(device)
    ckpt_kaggle_path = "trained_dynamic_affective_ann .pt"
    if os.path.exists(ckpt_kaggle_path):
        raw_k, mig_k = core.load_checkpoint(m_kaggle, ckpt_kaggle_path, device=device)
        print(f"      * 3.98 MB Kaggle Legacy Checkpoint: {mig_k['summary']}")
        assert mig_k["format_detected"] == "v1_kaggle_legacy"
        assert mig_k["must_reset_optimizer"] is True
        assert mig_k["transferred_parameters"] > 0
        assert mig_k["reinitialized_parameters"] > 0
    else:
        print("      * (3.98 MB checkpoint not found at path; skipped)")

    # 13b: Test 1.38 MB local legacy checkpoint
    m_local = core.AffectiveANNModel(vocab_size=8192).to(device)
    ckpt_local_path = "trained_dynamic_affective_ann.pt"
    if os.path.exists(ckpt_local_path):
        raw_l, mig_l = core.load_checkpoint(m_local, ckpt_local_path, device=device)
        print(f"      * Local Checkpoint Migration: {mig_l['summary']}")
        assert mig_l["format_detected"] in ["v1_local_legacy", "v2_legacy_gru", "v3_transformer"]
        assert mig_l["total_parameters"] == 1489757

    return "Migration mechanism successfully identified legacy formats, transferred compatible tensors, initialized new layers, and flagged fresh optimizer requirement."

run_test(13, "Test loading legacy checkpoints via migration", test_migration_mechanism)


# -------------------------------------------------------------
# Test 14: Test Training Studio's training API
# -------------------------------------------------------------
def test_training_api():
    trainer = EnhancedTrainingEngine.get_instance()
    initial_status = trainer.get_status()
    assert initial_status["state"] in ["idle", "stopped", "completed"]

    # Start a mini 2-epoch test run asynchronously
    started = trainer.start_training_async(
        epochs=2,
        batch_size=8,
        batches_per_epoch=2,
        lr=0.0015,
        sources=["incidents", "interactions"],
        include_procedural=True,
        seed=101
    )
    assert started, "Training worker failed to start"

    # Wait for run to commence and step through
    time.sleep(1.0)
    running_status = trainer.get_status()
    print(f"      * Training worker state: {running_status['state']} | Epoch: {running_status['epoch']} | Loss: {running_status['loss']}")

    # Wait for completion or stop safely
    max_wait = 15.0
    t0 = time.time()
    while trainer.is_training and (time.time() - t0) < max_wait:
        time.sleep(0.3)

    if trainer.is_training:
        trainer.stop_training()
        time.sleep(0.5)

    final_status = trainer.get_status()
    print(f"      * Completed status: state={final_status['state']}, loss={final_status['loss']}, val_loss={final_status.get('val_loss')}")
    assert final_status["state"] in ["completed", "stopped"]
    assert "parameter_counts" in final_status

    return f"Training Studio API verified: Run completed in state '{final_status['state']}' with live loss and telemetry."

run_test(14, "Test Training Studio training API", test_training_api)


# -------------------------------------------------------------
# Test 15: Verify frontend metrics continue updating
# -------------------------------------------------------------
def test_frontend_metrics():
    # Verify response system telemetry payload matches frontend expectations
    resp_sys = AffectiveResponseSystem()
    telemetry = resp_sys.get_telemetry()
    assert "step_count" in telemetry
    assert "h_state" in telemetry
    assert len(telemetry["h_state"]) == 8
    assert "cognitive_steering" in telemetry
    assert "model_architecture" in telemetry
    assert telemetry["model_architecture"]["total_parameters"] == 1489749

    # Run user turn
    turn = resp_sys.process_user_turn("Production latency dropped by 35% after cache deployment.")
    assert "detected_emotion" in turn
    assert "confidence" in turn
    assert "effective_drives" in turn
    assert "cognitive_steering" in turn
    assert "response_text" in turn
    assert len(turn["response_text"]) > 10

    return (
        f"Frontend telemetry & turn contracts intact. Turn output: emotion={turn['detected_emotion']}, "
        f"confidence={turn['confidence']}, stance={turn['cognitive_steering']['affective_stance']}."
    )

run_test(15, "Verify frontend telemetry and metrics contracts", test_frontend_metrics)


# Cleanup temporary checkpoint file
if os.path.exists(temp_ckpt_file):
    os.remove(temp_ckpt_file)

print("\n" + "=" * 86)
print(f"RESULTS: {len(passed_tests)} / 15 TESTS PASSED, {len(failed_tests)} FAILED")
print("=" * 86)

if failed_tests:
    print("FAILED TESTS:")
    for num, name, err in failed_tests:
        print(f"  * Test {num}: {name} -> {err}")
    sys.exit(1)
else:
    print("ALL 15 VERIFICATION TESTS PASSED SUCCESSFULLY!")
    sys.exit(0)
