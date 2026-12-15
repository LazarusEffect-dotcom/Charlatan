"""
Enhanced Training Engine with Real-Time Telemetry Streaming (v3.0 Transformer Architecture)
Executes asynchronous training runs over real-world datasets and dynamic generators.
Features:
- Full support for v3.0 Transformer AffectiveANNModel (~1.49M parameters)
- Hardware auto-detection (NVIDIA CUDA GPU with safe CPU fallback)
- Safe checkpoint migration preserving compatible weights and initializing new layers
- Disjoint non-overlapping train / validation splitting
- Separate training vs validation loss, emotion accuracy, drive MSE, and steering MSE
- Divergence / overfitting detection
- Gradient clipping and adaptive learning rate scheduling
- Complete v3.0 checkpoint saving with model config, parameter counts, and validation metrics
"""

import os
import sys
import time
import random
import threading
import traceback
from typing import Dict, Any, List, Optional, Callable
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from affective_ann_core import (
    AffectiveANNModel,
    EMOTION_NAMES,
    get_device,
    load_checkpoint,
    save_checkpoint,
    migrate_checkpoint
)
from enhanced_dataset_manager import EnhancedDatasetManager
from dynamic_dataset_engine import DynamicAffectiveDatasetEngine

CHECKPOINT_PATH = "trained_dynamic_affective_ann.pt"


class EnhancedTrainingEngine:
    _instance: Optional['EnhancedTrainingEngine'] = None

    @classmethod
    def get_instance(cls) -> 'EnhancedTrainingEngine':
        if cls._instance is None:
            cls._instance = EnhancedTrainingEngine()
        return cls._instance

    def __init__(self, checkpoint_path: str = CHECKPOINT_PATH):
        self.checkpoint_path = checkpoint_path
        self.dataset_manager = EnhancedDatasetManager.get_instance()
        
        self.is_training = False
        self._starting = False
        self.stop_requested = False
        self._checkpoint_io_in_progress = False
        self.thread: Optional[threading.Thread] = None
        self._state_lock = threading.RLock()

        # Telemetry & Status state
        self.status: Dict[str, Any] = {
            "state": "idle", # 'idle', 'running', 'completed', 'stopped', 'error'
            "epoch": 0,
            "total_epochs": 0,
            "step": 0,
            "total_steps": 0,
            "loss": 0.0,
            "loss_ce": 0.0,
            "loss_drive": 0.0,
            "loss_steering": 0.0,
            "accuracy": 0.0,
            "val_loss": None,
            "val_accuracy": None,
            "val_drive_mse": None,
            "is_overfitting": False,
            "overfitting_warning": None,
            "learning_rate": 0.0015,
            "elapsed_seconds": 0.0,
            "current_sample_preview": "",
            "message": "Ready to train.",
            "hardware_device": str(get_device()),
            "parameter_counts": {},
            "loss_history": [],
            "accuracy_history": [],
            "val_history": []
        }

        # Initialize parameter count metadata from a temporary instance
        try:
            temp_model = AffectiveANNModel()
            self.status["parameter_counts"] = temp_model.get_parameter_counts()
        except Exception:
            pass

        self.callbacks: List[Callable[[Dict[str, Any]], None]] = []
        self.hot_reload_target: Optional[Any] = None

    def register_callback(self, cb: Callable[[Dict[str, Any]], None]):
        """Registers a listener function for real-time training step updates."""
        if cb not in self.callbacks:
            self.callbacks.append(cb)

    def set_hot_reload_target(self, response_system: Any):
        """Sets the active conversational response system instance to hot-reload after training."""
        self.hot_reload_target = response_system

    def get_status(self) -> Dict[str, Any]:
        with self._state_lock:
            snapshot = dict(self.status)
            snapshot["loss_history"] = list(self.status.get("loss_history", []))
            snapshot["accuracy_history"] = list(self.status.get("accuracy_history", []))
            snapshot["val_history"] = list(self.status.get("val_history", []))
            if "parameter_counts" in self.status:
                snapshot["parameter_counts"] = dict(self.status["parameter_counts"])
            return snapshot

    def stop_training(self):
        """Signals the worker to stop at the next safe batch boundary."""
        with self._state_lock:
            if self.is_training:
                self.stop_requested = True
                self.status["seq"] = int(self.status.get("seq", 0)) + 1
                self.status["state"] = "stopping"
                self.status["message"] = "Stop requested; finishing the current batch..."
                snapshot = self.get_status()
            else:
                snapshot = self.get_status()
        self._notify_subscribers(snapshot)
        return snapshot

    def try_acquire_checkpoint_io(self) -> bool:
        """Reserve exclusive checkpoint mutation access when training is idle."""
        with self._state_lock:
            if (
                self._starting
                or self.is_training
                or self._checkpoint_io_in_progress
                or (self.thread is not None and self.thread.is_alive())
            ):
                return False
            self._checkpoint_io_in_progress = True
            return True

    def release_checkpoint_io(self) -> None:
        """Release exclusive checkpoint mutation reservation."""
        with self._state_lock:
            self._checkpoint_io_in_progress = False

    def is_checkpoint_io_active(self) -> bool:
        with self._state_lock:
            return bool(self._checkpoint_io_in_progress)

    def reset_engine(self):
        """Reset only after the worker has actually exited; never orphan a live or starting thread."""
        with self._state_lock:
            if self._starting or self.is_training or (self.thread is not None and self.thread.is_alive()):
                raise RuntimeError("Training is still running. Stop it and wait for the worker to finish before resetting.")
            if self._checkpoint_io_in_progress:
                raise RuntimeError("A checkpoint upload or Kaggle pull is currently in progress.")
            self.is_training = False
            self.stop_requested = False
            self.status.update({
                "seq": int(self.status.get("seq", 0)) + 1,
                "state": "idle", "epoch": 0, "total_epochs": 0,
                "step": 0, "total_steps": 0, "loss": 0.0,
                "loss_ce": 0.0, "loss_drive": 0.0, "loss_steering": 0.0, "accuracy": 0.0,
                "val_loss": None, "val_accuracy": None, "val_drive_mse": None,
                "is_overfitting": False, "overfitting_warning": None,
                "elapsed_seconds": 0.0, "current_sample_preview": "",
                "message": "Trainer reset to ready state.",
                "loss_history": [], "accuracy_history": [], "val_history": []
            })
            snapshot = self.get_status()
        self._notify_subscribers(snapshot)
        return snapshot

    def start_training_async(
        self,
        epochs: int = 25,
        batch_size: int = 16,
        batches_per_epoch: int = 8,
        lr: float = 0.0015,
        sources: Optional[List[str]] = None,
        include_procedural: bool = True,
        seed: int = 42
    ) -> bool:
        """Launches training in a background daemon thread."""
        with self._state_lock:
            if (
                self._starting
                or self.is_training
                or self._checkpoint_io_in_progress
                or (self.thread is not None and self.thread.is_alive())
            ):
                return False

        if epochs < 1 or batch_size < 1 or batches_per_epoch < 1 or lr <= 0:
            raise ValueError("epochs, batch size, batches per epoch, and learning rate must all be positive.")
        if batch_size > 512 or epochs > 10000 or batches_per_epoch > 1000:
            raise ValueError("Requested training configuration is too large.")
        if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed < 2**63):
            raise ValueError("seed must be an integer in [0, 2**63 - 1].")

        if sources is None:
            sources = ['incidents', 'interactions', 'hacker_news', 'scraped_web', 'online_streaming', 'custom', 'feedback']

        with self._state_lock:
            if (
                self._starting
                or self.is_training
                or self._checkpoint_io_in_progress
                or (self.thread is not None and self.thread.is_alive())
            ):
                return False
            self._starting = True
            self.is_training = True
            self.stop_requested = False
            next_seq = int(self.status.get("seq", 0)) + 1
            self.status.update({
                "seq": next_seq,
                "state": "running",
                "epoch": 0,
                "total_epochs": epochs,
                "step": 0,
                "total_steps": epochs * batches_per_epoch,
                "loss_history": [],
                "accuracy_history": [],
                "val_history": [],
                "val_loss": None,
                "val_accuracy": None,
                "val_drive_mse": None,
                "is_overfitting": False,
                "overfitting_warning": None,
                "message": "Initializing upgraded v3.0 training pipeline...",
            })
            worker_thread = threading.Thread(
                target=self._run_training_worker,
                args=(epochs, batch_size, batches_per_epoch, lr, sources, include_procedural, seed),
                daemon=True,
            )
            self.thread = worker_thread
            initial_snapshot = self.get_status()

        # Publish initial running snapshot BEFORE starting the worker so worker
        # error/completion updates can never be overwritten by the initial notification.
        try:
            self._notify_subscribers(initial_snapshot)
            worker_thread.start()
        except Exception as start_err:
            with self._state_lock:
                self._starting = False
                self.is_training = False
                self.stop_requested = False
                self.thread = None
                self.status["seq"] = int(self.status.get("seq", 0)) + 1
                self.status["state"] = "error"
                self.status["message"] = f"Failed to start training worker: {start_err}"
                err_snapshot = self.get_status()
            self._notify_subscribers(err_snapshot)
            raise
        finally:
            with self._state_lock:
                self._starting = False
        return True

    def _notify_subscribers(self, update: Dict[str, Any]):
        for cb in list(self.callbacks):
            try:
                cb(update)
            except Exception:
                pass

    def _update_status(self, **kwargs: Any) -> None:
        with self._state_lock:
            kwargs["seq"] = int(self.status.get("seq", 0)) + 1
            self.status.update(kwargs)

    @staticmethod
    def _simulate_turn_receptors(
        model: AffectiveANNModel,
        drives: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Match inference receptor trajectory: 2x dt=0.05 RK4 steps + conditional infusions."""
        bsz = drives.size(0)
        device = drives.device
        h_cur = model.h_baseline.to(device).unsqueeze(0).expand(bsz, -1)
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

    def _run_training_worker(
        self,
        epochs: int,
        batch_size: int,
        batches_per_epoch: int,
        lr: float,
        sources: List[str],
        include_procedural: bool,
        seed: int
    ):
        try:
            # Local deterministic RNG avoids mutating process-wide random state unnecessarily
            rng = random.Random(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            # Automatic Hardware Acceleration Detection
            device = get_device()
            self._update_status(hardware_device=str(device))
            print(f"[TrainingEngine] Execution device detected: {device}")

            start_time = time.time()
            last_notify_time = 0.0

            # Instantiate v3.0 Transformer AffectiveANNModel (8,192 vocab, 128 embed, 2-layer Transformer, 256 semantic dim)
            model = AffectiveANNModel(vocab_size=8192, embed_dim=128, hidden_dim=128).to(device)
            param_counts = model.get_parameter_counts()
            self._update_status(parameter_counts=param_counts)
            print(f"[TrainingEngine] Upgraded model instantiated with {param_counts['total_parameters']:,} parameters.")

            # Safe Checkpoint Migration & Weight Loading
            if os.path.exists(self.checkpoint_path):
                try:
                    raw_ckpt, migration = load_checkpoint(model, self.checkpoint_path, device=device)
                    print(f"[TrainingEngine] Checkpoint migration: {migration['summary']}")
                    self._update_status(message=f"Resumed weights: {migration['summary']}")
                except Exception as e:
                    print(f"[TrainingEngine] Migration notice: Fresh weights initialized ({e}).")
                    self._update_status(message=f"Fresh weights initialized ({e}).")
            else:
                self._update_status(message="Fresh weights initialized (no prior checkpoint).")

            # Separate non-overlapping train and validation datasets
            all_real_samples = self.dataset_manager.get_combined_dataset(sources)
            if not all_real_samples and not include_procedural:
                raise ValueError(
                    f"No training samples found for selected sources {sources} while include_procedural=False."
                )
            train_real_pool: List[Dict[str, Any]] = []
            val_real_pool: List[Dict[str, Any]] = []

            if len(all_real_samples) >= 10:
                # Deterministic split: 80% train, 20% validation
                indices = list(range(len(all_real_samples)))
                rng.shuffle(indices)
                val_count = max(4, int(len(all_real_samples) * 0.20))
                val_indices = set(indices[:val_count])
                train_indices = [i for i in indices if i not in val_indices]

                train_real_pool = [all_real_samples[i] for i in train_indices]
                val_real_pool = [all_real_samples[i] for i in val_indices]
                print(f"[TrainingEngine] Non-overlapping dataset split: {len(train_real_pool)} train, {len(val_real_pool)} validation samples.")
            else:
                train_real_pool = list(all_real_samples)
                val_real_pool = []
                print(f"[TrainingEngine] Dataset size ({len(all_real_samples)}) is insufficient for a separate validation split (<10 samples).")

            # Group real training samples by emotion so class-balanced sampling
            # draws randomly across the ENTIRE real pool rather than repeating 7 fixed rows.
            real_by_emotion: Dict[str, List[Dict[str, Any]]] = {}
            for s in train_real_pool:
                emo = s.get("emotion", "CALM_EQUILIBRIUM")
                real_by_emotion.setdefault(emo, []).append(s)
            emotion_buckets = list(real_by_emotion.values())

            # Always initialize a fresh optimizer for the upgraded architecture
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)

            ce_loss_fn = nn.CrossEntropyLoss()
            mse_loss_fn = nn.MSELoss()
            drive_loss_weight = 1.25
            steering_loss_weight = 0.50

            global_step = 0
            best_val_loss = float("inf")
            val_loss_divergence_counter = 0

            for epoch in range(1, epochs + 1):
                if self.stop_requested:
                    self._update_status(
                        state="stopped",
                        message=f"Training stopped by user at epoch {epoch-1}.",
                    )
                    break

                model.train()
                epoch_loss_accum = 0.0
                epoch_ce_accum = 0.0
                epoch_drive_accum = 0.0
                epoch_steering_accum = 0.0
                epoch_correct = 0
                epoch_total = 0
                epoch_batches_done = 0

                for b_idx in range(batches_per_epoch):
                    if self.stop_requested:
                        break

                    global_step += 1
                    epoch_batches_done += 1
                    optimizer.zero_grad()

                    # Class-balanced sampling across ALL real samples, respecting batch_size and include_procedural
                    candidates: List[Dict[str, Any]] = []
                    if train_real_pool:
                        real_quota = batch_size if not include_procedural else max(1, (batch_size + 1) // 2)
                        shuffled_buckets = list(emotion_buckets)
                        rng.shuffle(shuffled_buckets)
                        # First pass: up to one random sample per emotion bucket
                        for bucket in shuffled_buckets:
                            if len(candidates) >= real_quota:
                                break
                            candidates.append(rng.choice(bucket))
                        # Fill remaining real quota randomly across the full real training pool
                        while len(candidates) < real_quota:
                            candidates.append(rng.choice(train_real_pool))

                    remaining = batch_size - len(candidates)
                    if remaining > 0 and include_procedural:
                        proc_batch = DynamicAffectiveDatasetEngine.get_dynamic_batch(
                            batch_size=remaining, include_web=False
                        )
                        candidates.extend(proc_batch)
                    if not candidates:
                        raise RuntimeError(
                            f"Selected training sources {sources} produced zero usable samples with include_procedural=False."
                        )
                    candidates = candidates[:batch_size]
                    rng.shuffle(candidates)

                    batch = candidates
                    texts = [s["text"] for s in batch]
                    tokens = model.tokenizer.batch_tokenize(texts).to(device)
                    labels = torch.tensor([s["emotion_idx"] for s in batch], dtype=torch.long, device=device)

                    # Dynamic targets for physiological drives [R, T, delta_O, delta_G, delta_C]
                    target_r = torch.tensor([s["reward"] for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
                    target_t = torch.tensor([s["threat"] for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
                    target_o = torch.tensor([0.85 if s["emotion"] == "BONDING_EMPATHY" else 0.05 for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
                    target_g = torch.tensor([0.85 if s["emotion"] == "CALM_EQUILIBRIUM" else 0.05 for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
                    target_c = torch.tensor([0.85 if s["emotion"] in ["CRISIS_PANIC", "BURNOUT_STRESS"] else 0.05 for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
                    target_drives = torch.cat([target_r, target_t, target_o, target_g, target_c], dim=1)

                    sem_embed, logits, pred_drives = model.forward_understanding(tokens)

                    # Train steering_head using the exact same 2-step RK4 + infusion dynamics as inference
                    h_stepped = self._simulate_turn_receptors(model, pred_drives, labels)
                    steering_in = torch.cat([sem_embed, h_stepped], dim=-1)
                    pred_steering = model.steering_head(steering_in)
                    target_steering = AffectiveANNModel.compute_steering_targets(labels, target_drives)

                    loss_ce = ce_loss_fn(logits, labels)
                    loss_drive = mse_loss_fn(pred_drives, target_drives)
                    loss_steering = mse_loss_fn(pred_steering, target_steering)
                    loss = loss_ce + drive_loss_weight * loss_drive + steering_loss_weight * loss_steering

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                    # Batch metrics
                    preds = torch.argmax(logits, dim=1)
                    correct = (preds == labels).sum().item()
                    batch_accuracy = (correct / len(batch)) * 100.0

                    epoch_loss_accum += loss.item()
                    epoch_ce_accum += loss_ce.item()
                    epoch_drive_accum += loss_drive.item()
                    epoch_steering_accum += loss_steering.item()
                    epoch_correct += correct
                    epoch_total += len(batch)

                    sample_preview = f"[{batch[0].get('emotion', 'UNKNOWN')}] {batch[0]['text'][:80]}..."

                    # Update status under lock
                    self._update_status(
                        epoch=epoch,
                        step=global_step,
                        loss=round(loss.item(), 4),
                        loss_ce=round(loss_ce.item(), 4),
                        loss_drive=round(loss_drive.item(), 4),
                        loss_steering=round(loss_steering.item(), 4),
                        accuracy=round(batch_accuracy, 1),
                        learning_rate=round(scheduler.get_last_lr()[0], 6),
                        elapsed_seconds=round(time.time() - start_time, 1),
                        current_sample_preview=sample_preview,
                    )

                    # Throttle WebSocket notifications to prevent UI freezing
                    now = time.time()
                    if (now - last_notify_time) >= 0.12 or b_idx == batches_per_epoch - 1:
                        self._notify_subscribers(self.get_status())
                        last_notify_time = now

                    time.sleep(0.04)  # yield CPU to web server and async event loop

                if self.stop_requested:
                    self._update_status(
                        state="stopped",
                        message=f"Training stopped by user at epoch {epoch}.",
                    )
                    break

                # ---------------------------------------------------------
                # END OF EPOCH VALIDATION EVALUATION (STRICT NON-OVERLAPPING, MINI-BATCHED)
                # ---------------------------------------------------------
                denom = max(epoch_batches_done, 1)
                epoch_avg_train_loss = epoch_loss_accum / denom
                epoch_avg_ce = epoch_ce_accum / denom
                epoch_avg_drive = epoch_drive_accum / denom
                epoch_avg_steering = epoch_steering_accum / denom
                epoch_avg_accuracy = (epoch_correct / max(epoch_total, 1)) * 100.0

                val_metrics = None
                if val_real_pool:
                    model.eval()
                    val_ce_sum = 0.0
                    val_drive_sum = 0.0
                    val_steering_sum = 0.0
                    val_correct = 0
                    val_count_total = len(val_real_pool)
                    val_chunk = max(1, batch_size)
                    with torch.no_grad():
                        for v_start in range(0, val_count_total, val_chunk):
                            v_slice = val_real_pool[v_start : v_start + val_chunk]
                            n_slice = len(v_slice)
                            val_texts = [s["text"] for s in v_slice]
                            val_tokens = model.tokenizer.batch_tokenize(val_texts).to(device)
                            val_labels = torch.tensor([s["emotion_idx"] for s in v_slice], dtype=torch.long, device=device)

                            val_tr = torch.tensor([s["reward"] for s in v_slice], dtype=torch.float32, device=device).unsqueeze(1)
                            val_tt = torch.tensor([s["threat"] for s in v_slice], dtype=torch.float32, device=device).unsqueeze(1)
                            val_to = torch.tensor([0.85 if s["emotion"] == "BONDING_EMPATHY" else 0.05 for s in v_slice], dtype=torch.float32, device=device).unsqueeze(1)
                            val_tg = torch.tensor([0.85 if s["emotion"] == "CALM_EQUILIBRIUM" else 0.05 for s in v_slice], dtype=torch.float32, device=device).unsqueeze(1)
                            val_tc = torch.tensor([0.85 if s["emotion"] in ["CRISIS_PANIC", "BURNOUT_STRESS"] else 0.05 for s in v_slice], dtype=torch.float32, device=device).unsqueeze(1)
                            val_target_drives = torch.cat([val_tr, val_tt, val_to, val_tg, val_tc], dim=1)

                            val_sem, val_logits, val_drives = model.forward_understanding(val_tokens)
                            val_preds = torch.argmax(val_logits, dim=1)
                            val_h_stepped = self._simulate_turn_receptors(model, val_drives, val_preds)
                            val_pred_steering = model.steering_head(torch.cat([val_sem, val_h_stepped], dim=-1))
                            val_target_steering = AffectiveANNModel.compute_steering_targets(val_labels, val_target_drives)

                            val_ce_sum += ce_loss_fn(val_logits, val_labels).item() * n_slice
                            val_drive_sum += mse_loss_fn(val_drives, val_target_drives).item() * n_slice
                            val_steering_sum += mse_loss_fn(val_pred_steering, val_target_steering).item() * n_slice
                            val_correct += (val_preds == val_labels).sum().item()

                    val_loss_ce = val_ce_sum / val_count_total
                    val_loss_drive = val_drive_sum / val_count_total
                    val_loss_steering = val_steering_sum / val_count_total
                    val_total_loss = (
                        val_loss_ce
                        + drive_loss_weight * val_loss_drive
                        + steering_loss_weight * val_loss_steering
                    )
                    val_acc = (val_correct / val_count_total) * 100.0

                    val_metrics = {
                        "val_loss": round(val_total_loss, 4),
                        "val_loss_ce": round(val_loss_ce, 4),
                        "val_drive_mse": round(val_loss_drive, 4),
                        "val_steering_mse": round(val_loss_steering, 4),
                        "val_accuracy": round(val_acc, 1),
                        "val_sample_count": val_count_total,
                    }

                    # Overfitting Detection
                    is_overfit = False
                    overfit_warn = None
                    if val_total_loss < best_val_loss:
                        best_val_loss = val_total_loss
                        val_loss_divergence_counter = 0
                    elif val_total_loss > best_val_loss * 1.15 and epoch >= 4:
                        val_loss_divergence_counter += 1
                        if val_loss_divergence_counter >= 2:
                            is_overfit = True
                            overfit_warn = (
                                f"Validation loss ({val_total_loss:.4f}) is diverging from "
                                f"best ({best_val_loss:.4f}). Possible overfitting."
                            )

                    self._update_status(
                        val_loss=val_metrics["val_loss"],
                        val_accuracy=val_metrics["val_accuracy"],
                        val_drive_mse=val_metrics["val_drive_mse"],
                        is_overfitting=is_overfit,
                        overfitting_warning=overfit_warn,
                    )
                else:
                    self._update_status(
                        val_loss=None,
                        val_accuracy=None,
                        val_drive_mse=None,
                        is_overfitting=False,
                        overfitting_warning="Insufficient real samples for validation split (<10 samples).",
                    )

                with self._state_lock:
                    cur_val_loss = self.status["val_loss"]
                    cur_val_acc = self.status["val_accuracy"]
                    cur_val_drive = self.status["val_drive_mse"]
                    history_entry = {
                        "step": global_step,
                        "epoch": epoch,
                        "loss": round(epoch_avg_train_loss, 4),
                        "loss_ce": round(epoch_avg_ce, 4),
                        "loss_drive": round(epoch_avg_drive, 4),
                        "loss_steering": round(epoch_avg_steering, 4),
                        "accuracy": round(epoch_avg_accuracy, 1),
                        "val_loss": cur_val_loss,
                        "val_accuracy": cur_val_acc,
                        "val_drive_mse": cur_val_drive,
                    }
                    self.status["loss_history"].append(history_entry)
                    if len(self.status["loss_history"]) > 200:
                        self.status["loss_history"].pop(0)
                    val_summary_str = (
                        f" | Val Loss: {cur_val_loss} | Val Acc: {cur_val_acc}%"
                        if cur_val_loss is not None
                        else ""
                    )
                    self.status["seq"] = int(self.status.get("seq", 0)) + 1
                    self.status["message"] = (
                        f"Epoch {epoch}/{epochs} | Train Loss: {epoch_avg_train_loss:.4f} "
                        f"| Train Acc: {epoch_avg_accuracy:.1f}%{val_summary_str}"
                    )

                scheduler.step()
                self._notify_subscribers(self.get_status())

            # ---------------------------------------------------------
            # TRAINING COMPLETION & CHECKPOINT SAVING
            # ---------------------------------------------------------
            if not self.stop_requested:
                with self._state_lock:
                    val_save_dict = {
                        "val_loss": self.status.get("val_loss"),
                        "val_accuracy": self.status.get("val_accuracy"),
                        "val_drive_mse": self.status.get("val_drive_mse"),
                        "is_overfitting": self.status.get("is_overfitting", False),
                    }
                    final_train_loss = self.status["loss"]

                save_checkpoint(
                    model=model,
                    filepath=self.checkpoint_path,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epochs,
                    training_loss=final_train_loss,
                    validation_metrics=val_save_dict
                )

                completion_msg = f"Training completed successfully! Upgraded v3.0 checkpoint saved to {self.checkpoint_path}."

                # Hot-reload active response system or BehaviourEngine if attached
                if self.hot_reload_target is not None:
                    try:
                        reload_fn = getattr(self.hot_reload_target, "load_model_weights", None) or getattr(
                            self.hot_reload_target, "reload_weights", None
                        )
                        if reload_fn is None:
                            completion_msg += " (Hot-reload notice: target exposes no reload method.)"
                        else:
                            ok = reload_fn()
                            if ok is False:
                                completion_msg += " (Hot-reload notice: live model did not reload weights.)"
                            else:
                                completion_msg += " Live model hot-reloaded with upgraded weights!"
                    except Exception as re_err:
                        completion_msg += f" (Hot-reload notice: {re_err})"

                self._update_status(state="completed", message=completion_msg)
                self._notify_subscribers(self.get_status())

        except Exception as e:
            traceback.print_exc()
            self._update_status(state="error", message=f"Training error: {str(e)}")
            self._notify_subscribers(self.get_status())

        finally:
            with self._state_lock:
                self._starting = False
                self.is_training = False
                self.stop_requested = False
                if self.status.get("state") == "stopping":
                    self.status["seq"] = int(self.status.get("seq", 0)) + 1
                    self.status["state"] = "stopped"
                    self.status["message"] = "Training stopped by user."
            self._notify_subscribers(self.get_status())
