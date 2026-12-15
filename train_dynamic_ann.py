"""
Dynamic ANN Training Engine (v3.0 Transformer Architecture)
Trains the 1.49M parameter Transformer AffectiveANNModel on non-preset dynamic datasets
and live web event streams.
Uses multi-task loss for emotion comprehension, continuous physiological drives,
and response steering direction.
"""

import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, List, Optional, Tuple
import random
from dynamic_dataset_engine import DynamicAffectiveDatasetEngine
from affective_ann_core import (
    AffectiveANNModel,
    EMOTION_NAMES,
    get_device,
    load_checkpoint,
    save_checkpoint
)

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

CHECKPOINT_PATH = "trained_dynamic_affective_ann.pt"


def _split_train_val_by_text(
    records: List[Dict[str, Any]],
    rng: random.Random,
    val_ratio: float = 0.20,
    min_val: int = 4,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Group records by normalized text before splitting so duplicates never leak across train/val."""
    if len(records) < 10:
        return list(records), []
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        norm_text = str(rec.get("text", "")).strip()
        groups.setdefault(norm_text, []).append(rec)
    group_keys = list(groups.keys())
    if len(group_keys) < 2:
        return list(records), []
    rng.shuffle(group_keys)
    val_group_count = max(
        1, min(len(group_keys) - 1, max(min_val, int(len(group_keys) * val_ratio)))
    )
    val_keys = set(group_keys[:val_group_count])
    train_pool: List[Dict[str, Any]] = []
    val_pool: List[Dict[str, Any]] = []
    for key in group_keys:
        if key in val_keys:
            val_pool.extend(groups[key])
        else:
            train_pool.extend(groups[key])
    return train_pool, val_pool


def _simulate_turn_receptors(
    model: AffectiveANNModel,
    drives: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Match inference receptor dynamics: 2x dt=0.05 RK4 steps + conditional neuropeptide infusions."""
    bsz = drives.size(0)
    dev = drives.device
    h_cur = model.h_baseline.to(dev).unsqueeze(0).expand(bsz, -1)
    x_rt = drives[:, :2]
    for _ in range(2):
        h_cur = model.assembly_engine.step_torch_differentiable(h_cur, x_rt, dt=0.05)

    is_bond = (labels == 2).float()
    is_calm = (labels == 4).float()
    is_stress = ((labels == 1) | (labels == 3)).float()

    h_out = h_cur.clone()
    h_out[:, 2] = torch.clamp(h_cur[:, 2] + drives[:, 2] * 0.15 * is_bond, 0.0, 2.5)
    h_out[:, 7] = torch.clamp(h_cur[:, 7] + drives[:, 3] * 0.15 * is_calm, 0.0, 1.5)
    h_out[:, 6] = torch.clamp(h_cur[:, 6] + drives[:, 4] * 0.20 * is_stress, 0.0, 2.5)
    return h_out


def train_dynamic_ann(
    epochs: int = 35,
    batch_size: int = 16,
    batches_per_epoch: int = 8,
    lr: float = 0.0015,
    include_web: bool = True,
    sources: Optional[List[str]] = None,
    save_path: str = CHECKPOINT_PATH,
    seed: int = 42,
    web_count: int = 8,
) -> AffectiveANNModel:
    """
    Trains the upgraded v3.0 ANN model dynamically using combined real-world datasets,
    procedural variations, and optional live web entries.
    """
    # Deterministic seeding
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if sources is None:
        sources = ['incidents', 'interactions', 'scraped_web']
        if include_web:
            sources.append('hacker_news')

    device = get_device()
    model = AffectiveANNModel(vocab_size=8192, embed_dim=128, hidden_dim=128).to(device)
    param_counts = model.get_parameter_counts()

    print("=" * 86)
    print("DYNAMIC AFFECTIVE ANN TRAINING PIPELINE (v3.0 TRANSFORMER ARCHITECTURE)")
    print(f"Device: {device} | Total Parameters: {param_counts['total_parameters']:,} (Trainable: {param_counts['trainable_parameters']:,})")
    print(f"Dataset Mode: Dynamic Non-Preset Stream + {'Live Web APIs' if include_web else 'Procedural'}")
    print(f"Epochs: {epochs} | Batch Size: {batch_size} | Batches/Epoch: {batches_per_epoch} | LR: {lr}")
    print("=" * 86)

    # Safe Checkpoint Migration
    if os.path.exists(save_path):
        try:
            raw_ckpt, migration = load_checkpoint(model, save_path, device=device)
            print(f"[Model] Migration report: {migration['summary']}")
        except Exception as e:
            print(f"[Model] Initializing fresh model weights ({e}).")
    else:
        print("[Model] Initialized fresh weights (no previous checkpoint found).")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)

    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()

    # Pre-generate a fixed held-out validation set of dynamic prompts to evaluate generalization
    val_prompts = [
        {"text": "CRITICAL OUTAGE: All servers in us-east-1 went dark, customers unable to login!", "emotion_idx": 1, "reward": 0.0, "threat": 0.95},
        {"text": "Thank you so much for guiding me through this complex deployment, you were awesome!", "emotion_idx": 2, "reward": 0.90, "threat": 0.05},
        {"text": "I'm feeling so exhausted and completely burned out from these endless 16-hour shifts.", "emotion_idx": 3, "reward": 0.05, "threat": 0.85},
        {"text": "Benchmark finished: we sped up matrix multiplication by 4.2x with zero regressions!", "emotion_idx": 0, "reward": 0.95, "threat": 0.05},
        {"text": "All unit tests pass and all latency metrics are nominal at 42ms p99.", "emotion_idx": 4, "reward": 0.60, "threat": 0.05},
        {"text": "Why was this unauthorized PR merged to main without code review?", "emotion_idx": 5, "reward": 0.05, "threat": 0.75},
        {"text": "Investigating how transformer key-value caching reduces token inference overhead.", "emotion_idx": 6, "reward": 0.80, "threat": 0.10}
    ]

    # Load combined real-world training dataset (curriculum source)
    from enhanced_dataset_manager import EnhancedDatasetManager
    dm = EnhancedDatasetManager.get_instance()
    if include_web and web_count > 0:
        try:
            dm.fetch_hacker_news(limit=int(web_count))
        except Exception as exc:
            print(f"[Dataset] Notice: live Hacker News fetch skipped ({exc}).")
    _all = dm.get_combined_dataset(sources_filter=sources)
    train_real_pool, val_real_pool = _split_train_val_by_text(_all, rng)

    eval_pool = val_real_pool if val_real_pool else val_prompts
    val_text_set = {str(s.get("text", "")).strip() for s in eval_pool}

    start_time = time.time()
    loss_history = []
    val_loss_history = []
    v_acc = 0.0
    v_drive = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_ce = 0.0
        epoch_drive = 0.0
        epoch_steer = 0.0
        epoch_total = 0.0
        epoch_correct = 0
        epoch_samples = 0
        epoch_batches_run = 0

        for b_idx in range(batches_per_epoch):
            optimizer.zero_grad()

            # Combine real-world dataset samples with dynamic procedural/web batches
            # strictly excluding held-out validation texts (never restoring leaked rows).
            n_real = min(len(train_real_pool), batch_size // 2) if train_real_pool else 0
            real_part = rng.sample(train_real_pool, n_real) if n_real > 0 else []
            n_dyn = max(1, batch_size - len(real_part))
            dyn_part: List[Dict[str, Any]] = []
            for attempt in range(3):
                needed = max(1, n_dyn - len(dyn_part))
                cand = DynamicAffectiveDatasetEngine.get_dynamic_batch(
                    batch_size=needed,
                    include_web=(include_web and attempt == 0 and epoch % 3 == 0 and b_idx == 0),
                )
                filtered = [
                    s for s in cand if str(s.get("text", "")).strip() not in val_text_set
                ]
                dyn_part.extend(filtered)
                if len(dyn_part) >= n_dyn:
                    dyn_part = dyn_part[:n_dyn]
                    break
            batch = real_part + dyn_part
            if not batch:
                continue
            epoch_batches_run += 1

            texts = [s["text"] for s in batch]
            tokens = model.tokenizer.batch_tokenize(texts).to(device)
            labels = torch.tensor([int(s["emotion_idx"]) for s in batch], dtype=torch.long, device=device)

            target_r = torch.tensor([float(s.get("reward", 0.3)) for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
            target_t = torch.tensor([float(s.get("threat", 0.1)) for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
            target_o = torch.tensor([0.85 if int(s["emotion_idx"]) == 2 else 0.05 for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
            target_g = torch.tensor([0.85 if int(s["emotion_idx"]) == 4 else 0.05 for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
            target_c = torch.tensor([0.85 if int(s["emotion_idx"]) in (1, 3) else 0.05 for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
            target_drives = torch.cat([target_r, target_t, target_o, target_g, target_c], dim=1)

            sem_embed, logits, pred_drives = model.forward_understanding(tokens)

            # Simulate ODE receptor transition + conditional infusions to supervise steering_head
            h_sim = _simulate_turn_receptors(model, pred_drives.detach(), labels)
            steer_feat = torch.cat([sem_embed, h_sim], dim=-1)
            pred_steering = model.steering_head(steer_feat)
            target_steering = model.compute_steering_targets(labels, target_drives)

            loss_ce = ce_loss_fn(logits, labels)
            loss_drive = mse_loss_fn(pred_drives, target_drives)
            loss_steer = mse_loss_fn(pred_steering, target_steering)
            epoch_frac = min(1.0, epoch / max(1, epochs))
            dyn_w = 1.25 * (0.6 + 0.9 * (1 - epoch_frac))
            total_loss = loss_ce + dyn_w * loss_drive + 0.5 * loss_steer

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            preds = torch.argmax(logits, dim=1)
            epoch_correct += (preds == labels).sum().item()
            epoch_samples += len(batch)
            epoch_ce += loss_ce.item()
            epoch_drive += loss_drive.item()
            epoch_steer += loss_steer.item()
            epoch_total += total_loss.item()

        scheduler.step()

        avg_loss = epoch_total / max(1, epoch_batches_run)
        train_acc = (epoch_correct / max(epoch_samples, 1)) * 100.0
        loss_history.append(avg_loss)

        # Held-out validation evaluation (mini-batched over eval_pool)
        model.eval()
        with torch.no_grad():
            v_ce_sum = 0.0
            v_drive_sum = 0.0
            v_steer_sum = 0.0
            v_correct = 0
            v_total_n = len(eval_pool)
            for v_start in range(0, v_total_n, max(1, batch_size)):
                v_chunk = eval_pool[v_start : v_start + max(1, batch_size)]
                v_n = len(v_chunk)
                v_tokens = model.tokenizer.batch_tokenize([p["text"] for p in v_chunk]).to(device)
                v_labels = torch.tensor([int(p["emotion_idx"]) for p in v_chunk], dtype=torch.long, device=device)
                v_tr = torch.tensor([float(p.get("reward", 0.3)) for p in v_chunk], dtype=torch.float32, device=device).unsqueeze(1)
                v_tt = torch.tensor([float(p.get("threat", 0.1)) for p in v_chunk], dtype=torch.float32, device=device).unsqueeze(1)
                v_to = torch.tensor([0.85 if int(p["emotion_idx"]) == 2 else 0.05 for p in v_chunk], dtype=torch.float32, device=device).unsqueeze(1)
                v_tg = torch.tensor([0.85 if int(p["emotion_idx"]) == 4 else 0.05 for p in v_chunk], dtype=torch.float32, device=device).unsqueeze(1)
                v_tc = torch.tensor([0.85 if int(p["emotion_idx"]) in (1, 3) else 0.05 for p in v_chunk], dtype=torch.float32, device=device).unsqueeze(1)
                v_drives = torch.cat([v_tr, v_tt, v_to, v_tg, v_tc], dim=1)

                v_sem, v_logits, v_pred_drives = model.forward_understanding(v_tokens)
                v_preds = torch.argmax(v_logits, dim=1)
                vh_sim = _simulate_turn_receptors(model, v_pred_drives, v_preds)
                v_pred_steer = model.steering_head(torch.cat([v_sem, vh_sim], dim=-1))
                v_tgt_steer = model.compute_steering_targets(v_labels, v_drives)

                v_ce_sum += ce_loss_fn(v_logits, v_labels).item() * v_n
                v_drive_sum += mse_loss_fn(v_pred_drives, v_drives).item() * v_n
                v_steer_sum += mse_loss_fn(v_pred_steer, v_tgt_steer).item() * v_n
                v_correct += (v_preds == v_labels).sum().item()

            v_ce = v_ce_sum / max(1, v_total_n)
            v_drive = v_drive_sum / max(1, v_total_n)
            v_steer = v_steer_sum / max(1, v_total_n)
            epoch_frac_val = min(1.0, epoch / max(1, epochs))
            dyn_w_val = 1.25 * (0.6 + 0.9 * (1 - epoch_frac_val))
            v_total = v_ce + dyn_w_val * v_drive + 0.5 * v_steer
            v_acc = (v_correct / max(1, v_total_n)) * 100.0
            val_loss_history.append(v_total)

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            lr_curr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_loss:.4f} (Acc: {train_acc:.1f}%) | "
                  f"Val Loss: {v_total:.4f} (Val Acc: {v_acc:.1f}%, Drive MSE: {v_drive:.4f}) | LR: {lr_curr:.5f}")

    elapsed = time.time() - start_time
    print(f"\nDynamic training successfully completed in {elapsed:.2f}s!")
    print(f"Initial Train Loss: {loss_history[0]:.4f} -> Final Train Loss: {loss_history[-1]:.4f}")
    print(f"Final Validation Loss: {val_loss_history[-1]:.4f}")

    # Save upgraded v3.0 checkpoint
    save_checkpoint(
        model=model,
        filepath=save_path,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=epochs,
        training_loss=loss_history[-1],
        validation_metrics={
            "val_loss": round(val_loss_history[-1], 4),
            "val_accuracy": round(v_acc, 1),
            "val_drive_mse": round(v_drive, 4)
        }
    )
    print(f"Trained v3.0 Transformer ANN checkpoint saved to: {os.path.abspath(save_path)}")

    # Run quick validation on fresh dynamic scenarios
    print("\n" + "-" * 60)
    print("VALIDATION ON UNSEEN FRESH DYNAMIC PROMPTS:")
    print("-" * 60)
    test_prompts = [
        "CRITICAL OUTAGE: All servers in us-east-1 went dark, customers unable to login!",
        "Thank you so much for guiding me through this complex deployment, you were awesome!",
        "I'm feeling so exhausted and completely burned out from these endless 16-hour shifts.",
        "Benchmark finished: we sped up matrix multiplication by 4.2x with zero regressions!"
    ]
    h_curr = np.array([0.22, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70])
    for p in test_prompts:
        res = model.process_text_turn(p, h_curr)
        print(f"Query: \"{p[:65]}...\"")
        print(f"  -> Emotion: {res['detected_emotion']} (Conf: {res['confidence']:.2f}) | Stance: {res['cognitive_steering']['affective_stance']} | Temp: {res['cognitive_steering']['effective_temperature']}")
    print("-" * 60 + "\n")

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Affective ANN on Dynamic Non-Preset Datasets")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Dynamic batch size")
    parser.add_argument("--batches", type=int, default=6, help="Batches per epoch")
    parser.add_argument("--lr", type=float, default=0.0015, help="Learning rate")
    parser.add_argument("--no_web", action="store_true", help="Disable live web data ingestion")
    parser.add_argument("--sources", type=str, nargs="+", default=["incidents", "interactions"], help="Real dataset source filter")
    args = parser.parse_args()

    train_dynamic_ann(
        epochs=args.epochs,
        batch_size=args.batch_size,
        batches_per_epoch=args.batches,
        lr=args.lr,
        include_web=not args.no_web,
        sources=args.sources
    )
