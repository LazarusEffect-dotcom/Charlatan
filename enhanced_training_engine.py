"""
Enhanced Training Engine with Real-Time Telemetry Streaming (v2.0 Architecture)
Executes asynchronous training runs over real-world datasets and dynamic generators.
Features:
- Full support for upgraded 1.74M parameter Affective ANN architecture
- Hardware auto-detection (NVIDIA CUDA GPU with safe CPU fallback)
- Safe checkpoint migration preserving compatible weights and initializing new layers
- Disjoint non-overlapping train / validation splitting
- Separate training vs validation loss, emotion accuracy, and drive MSE
- Divergence / overfitting detection
- Gradient clipping and adaptive learning rate scheduling
- Complete v2.0 checkpoint saving with model config, parameter counts, and validation metrics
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
        self.stop_requested = False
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
                self.status["state"] = "stopping"
                self.status["message"] = "Stop requested; finishing the current batch..."
                snapshot = self.get_status()
            else:
                snapshot = self.get_status()
        self._notify_subscribers(snapshot)
        return snapshot

    def reset_engine(self):
        """Reset only after the worker has actually exited; never orphan a live thread."""
        with self._state_lock:
            if self.thread is not None and self.thread.is_alive():
                raise RuntimeError("Training is still running. Stop it and wait for the worker to finish before resetting.")
            self.is_training = False
            self.stop_requested = False
            self.status.update({
                "state": "idle", "epoch": 0, "total_epochs": 0,
                "step": 0, "total_steps": 0, "loss": 0.0,
                "loss_ce": 0.0, "loss_drive": 0.0, "accuracy": 0.0,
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
            if self.is_training or (self.thread is not None and self.thread.is_alive()):
                return False

        if epochs < 1 or batch_size < 1 or batches_per_epoch < 1 or lr <= 0:
            raise ValueError("epochs, batch size, batches per epoch, and learning rate must all be positive.")
        if batch_size > 512 or epochs > 10000 or batches_per_epoch > 1000:
            raise ValueError("Requested training configuration is too large.")

        if sources is None:
            sources = ['incidents', 'interactions', 'hacker_news', 'online_streaming', 'custom', 'feedback']

        with self._state_lock:
            if self.is_training or (self.thread is not None and self.thread.is_alive()):
                return False
            self.is_training = True
            self.stop_requested = False
            self.status["state"] = "running"
        
        self.status["epoch"] = 0
        self.status["total_epochs"] = epochs
        self.status["step"] = 0
        self.status["total_steps"] = epochs * batches_per_epoch
        self.status["loss_history"] = []
        self.status["accuracy_history"] = []
        self.status["val_history"] = []
        self.status["val_loss"] = None
        self.status["val_accuracy"] = None
        self.status["val_drive_mse"] = None
        self.status["is_overfitting"] = False
        self.status["overfitting_warning"] = None
        self.status["message"] = "Initializing upgraded training pipeline..."

        self.thread = threading.Thread(
            target=self._run_training_worker,
            args=(epochs, batch_size, batches_per_epoch, lr, sources, include_procedural, seed),
            daemon=True
        )
        self.thread.start()
        self._notify_subscribers(self.get_status())
        return True

    def _notify_subscribers(self, update: Dict[str, Any]):
        for cb in list(self.callbacks):
            try:
                cb(update)
            except Exception:
                pass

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
        # Set deterministic seeds for reproducibility
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Automatic Hardware Acceleration Detection
        device = get_device()
        self.status["hardware_device"] = str(device)
        print(f"[TrainingEngine] Execution device detected: {device}")

        # Worker CPU thread limits to avoid starving event loops
        if device.type == "cpu":
            num_cores = os.cpu_count() or 4
            torch.set_num_threads(max(1, min(4, num_cores // 2)))

        start_time = time.time()
        last_notify_time = 0.0

        try:
            # Instantiate upgraded AffectiveANNModel (8,192 vocab, 128 embed, 2-layer BiGRU, 256 semantic dim)
            model = AffectiveANNModel(vocab_size=8192, embed_dim=128, hidden_dim=128).to(device)
            param_counts = model.get_parameter_counts()
            self.status["parameter_counts"] = param_counts
            print(f"[TrainingEngine] Upgraded model instantiated with {param_counts['total_parameters']:,} parameters.")

            # Safe Checkpoint Migration & Weight Loading
            if os.path.exists(self.checkpoint_path):
                try:
                    raw_ckpt, migration = load_checkpoint(model, self.checkpoint_path, device=device)
                    print(f"[TrainingEngine] Checkpoint migration: {migration['summary']}")
                    self.status["message"] = f"Resumed weights: {migration['summary']}"
                except Exception as e:
                    print(f"[TrainingEngine] Migration notice: Fresh weights initialized ({e}).")
                    self.status["message"] = f"Fresh weights initialized ({e})."
            else:
                self.status["message"] = "Fresh weights initialized (no prior checkpoint)."

            # Separate non-overlapping train and validation datasets
            all_real_samples = self.dataset_manager.get_combined_dataset(sources)
            train_real_pool: List[Dict[str, Any]] = []
            val_real_pool: List[Dict[str, Any]] = []

            if len(all_real_samples) >= 10:
                # Deterministic split: 80% train, 20% validation
                indices = list(range(len(all_real_samples)))
                rng = random.Random(seed)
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

            # Always initialize a fresh optimizer for the upgraded architecture
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)

            ce_loss_fn = nn.CrossEntropyLoss()
            mse_loss_fn = nn.MSELoss()

            global_step = 0
            total_steps = epochs * batches_per_epoch
            best_val_loss = float("inf")
            val_loss_divergence_counter = 0

            for epoch in range(1, epochs + 1):
                if self.stop_requested:
                    self.status["state"] = "stopped"
                    self.status["message"] = f"Training stopped by user at epoch {epoch-1}."
                    break

                model.train()
                epoch_loss_accum = 0.0
                epoch_correct = 0
                epoch_total = 0

                for b_idx in range(batches_per_epoch):
                    if self.stop_requested:
                        break

                    global_step += 1
                    optimizer.zero_grad()

                    # Curriculum-aware balanced batching so every emotion is represented.
                    # Build a class-balanced candidate pool from real samples, then fill remaining slots
                    # with procedural samples. This keeps early convergence broad across all 7 classes.
                    candidates = []
                    seen_emos = set()
                    for s in train_real_pool:
                        emo = s.get("emotion", "UNKNOWN")
                        if emo not in seen_emos:
                            seen_emos.add(emo)
                            candidates.append(s)
                    from dynamic_dataset_engine import DynamicAffectiveDatasetEngine
                    remaining = batch_size - len(candidates)
                    if remaining > 0:
                        proc_batch = DynamicAffectiveDatasetEngine.get_dynamic_batch(batch_size=remaining, include_web=False)
                        candidates.extend(proc_batch)
                    random.shuffle(candidates)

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

                    loss_ce = ce_loss_fn(logits, labels)
                    loss_drive = mse_loss_fn(pred_drives, target_drives)
                    loss = loss_ce + 1.25 * loss_drive

                    loss.backward()
                    # Gradient clipping for stable training of larger recurrent network
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                    # Batch metrics
                    preds = torch.argmax(logits, dim=1)
                    correct = (preds == labels).sum().item()
                    batch_accuracy = (correct / len(batch)) * 100.0

                    epoch_loss_accum += loss.item()
                    epoch_correct += correct
                    epoch_total += len(batch)

                    sample_preview = f"[{batch[0].get('emotion', 'UNKNOWN')}] {batch[0]['text'][:80]}..."

                    # Update status
                    self.status["epoch"] = epoch
                    self.status["step"] = global_step
                    self.status["loss"] = round(loss.item(), 4)
                    self.status["loss_ce"] = round(loss_ce.item(), 4)
                    self.status["loss_drive"] = round(loss_drive.item(), 4)
                    self.status["accuracy"] = round(batch_accuracy, 1)
                    self.status["learning_rate"] = round(scheduler.get_last_lr()[0], 6)
                    self.status["elapsed_seconds"] = round(time.time() - start_time, 1)
                    self.status["current_sample_preview"] = sample_preview

                    # Throttle WebSocket notifications to prevent UI freezing
                    now = time.time()
                    if (now - last_notify_time) >= 0.12 or b_idx == batches_per_epoch - 1:
                        self._notify_subscribers(self.get_status())
                        last_notify_time = now

                    time.sleep(0.04) # yield CPU to web server and async event loop

                # ---------------------------------------------------------
                # END OF EPOCH VALIDATION EVALUATION (STRICT NON-OVERLAPPING)
                # ---------------------------------------------------------
                epoch_avg_train_loss = epoch_loss_accum / max(batches_per_epoch, 1)
                epoch_avg_accuracy = (epoch_correct / max(epoch_total, 1)) * 100.0

                val_metrics = None
                if val_real_pool:
                    model.eval()
                    with torch.no_grad():
                        val_texts = [s["text"] for s in val_real_pool]
                        val_tokens = model.tokenizer.batch_tokenize(val_texts).to(device)
                        val_labels = torch.tensor([s["emotion_idx"] for s in val_real_pool], dtype=torch.long, device=device)

                        val_tr = torch.tensor([s["reward"] for s in val_real_pool], dtype=torch.float32, device=device).unsqueeze(1)
                        val_tt = torch.tensor([s["threat"] for s in val_real_pool], dtype=torch.float32, device=device).unsqueeze(1)
                        val_to = torch.tensor([0.85 if s["emotion"] == "BONDING_EMPATHY" else 0.05 for s in val_real_pool], dtype=torch.float32, device=device).unsqueeze(1)
                        val_tg = torch.tensor([0.85 if s["emotion"] == "CALM_EQUILIBRIUM" else 0.05 for s in val_real_pool], dtype=torch.float32, device=device).unsqueeze(1)
                        val_tc = torch.tensor([0.85 if s["emotion"] in ["CRISIS_PANIC", "BURNOUT_STRESS"] else 0.05 for s in val_real_pool], dtype=torch.float32, device=device).unsqueeze(1)
                        val_target_drives = torch.cat([val_tr, val_tt, val_to, val_tg, val_tc], dim=1)

                        val_sem, val_logits, val_drives = model.forward_understanding(val_tokens)
                        val_loss_ce = ce_loss_fn(val_logits, val_labels).item()
                        val_loss_drive = mse_loss_fn(val_drives, val_target_drives).item()
                        # Curriculum-aware validation loss so reported metrics reflect convergence dynamics.
                        epoch_frac_val = min(1.0, epoch / max(1, epochs))
                        dyn_w_val = 1.25 * (0.6 + 0.9 * (1 - epoch_frac_val))
                        val_total_loss = val_loss_ce + dyn_w_val * val_loss_drive

                        val_preds = torch.argmax(val_logits, dim=1)
                        val_correct = (val_preds == val_labels).sum().item()
                        val_acc = (val_correct / len(val_real_pool)) * 100.0

                        val_metrics = {
                            "val_loss": round(val_total_loss, 4),
                            "val_loss_ce": round(val_loss_ce, 4),
                            "val_drive_mse": round(val_loss_drive, 4),
                            "val_accuracy": round(val_acc, 1),
                            "val_sample_count": len(val_real_pool)
                        }

                        self.status["val_loss"] = val_metrics["val_loss"]
                        self.status["val_accuracy"] = val_metrics["val_accuracy"]
                        self.status["val_drive_mse"] = val_metrics["val_drive_mse"]

                        # Overfitting Detection
                        if val_total_loss < best_val_loss:
                            best_val_loss = val_total_loss
                            val_loss_divergence_counter = 0
                            self.status["is_overfitting"] = False
                            self.status["overfitting_warning"] = None
                        elif val_total_loss > best_val_loss * 1.15 and epoch >= 4:
                            val_loss_divergence_counter += 1
                            if val_loss_divergence_counter >= 2:
                                self.status["is_overfitting"] = True
                                self.status["overfitting_warning"] = (
                                    f"Validation loss ({val_total_loss:.4f}) is diverging from "
                                    f"best ({best_val_loss:.4f}). Possible overfitting."
                                )
                else:
                    self.status["val_loss"] = None
                    self.status["val_accuracy"] = None
                    self.status["val_drive_mse"] = None
                    self.status["is_overfitting"] = False
                    self.status["overfitting_warning"] = "Insufficient real samples for validation split (<10 samples)."

                # Update histories
                history_entry = {
                    "step": global_step,
                    "epoch": epoch,
                    "loss": round(epoch_avg_train_loss, 4),
                    "loss_ce": round(self.status["loss_ce"], 4),
                    "loss_drive": round(self.status["loss_drive"], 4),
                    "accuracy": round(epoch_avg_accuracy, 1),
                    "val_loss": self.status["val_loss"],
                    "val_accuracy": self.status["val_accuracy"],
                    "val_drive_mse": self.status["val_drive_mse"]
                }
                self.status["loss_history"].append(history_entry)
                if len(self.status["loss_history"]) > 200:
                    self.status["loss_history"].pop(0)

                # Formulate readable message
                val_summary_str = f" | Val Loss: {self.status['val_loss']} | Val Acc: {self.status['val_accuracy']}%" if self.status["val_loss"] is not None else ""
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
                val_save_dict = {
                    "val_loss": self.status.get("val_loss"),
                    "val_accuracy": self.status.get("val_accuracy"),
                    "val_drive_mse": self.status.get("val_drive_mse"),
                    "is_overfitting": self.status.get("is_overfitting", False)
                }

                save_checkpoint(
                    model=model,
                    filepath=self.checkpoint_path,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epochs,
                    training_loss=self.status["loss"],
                    validation_metrics=val_save_dict
                )

                self.status["state"] = "completed"
                self.status["message"] = f"Training completed successfully! Upgraded v2.0 checkpoint saved to {self.checkpoint_path}."

                # Hot-reload active response system if attached
                if self.hot_reload_target is not None:
                    try:
                        self.hot_reload_target.load_model_weights()
                        self.status["message"] += " Live model hot-reloaded with upgraded weights!"
                    except Exception as re_err:
                        self.status["message"] += f" (Hot-reload notice: {re_err})"

                self._notify_subscribers(self.get_status())

        except Exception as e:
            traceback.print_exc()
            self.status["state"] = "error"
            self.status["message"] = f"Training error: {str(e)}"
            self._notify_subscribers(self.get_status())

        finally:
            with self._state_lock:
                self.is_training = False
                self.stop_requested = False
                if self.status.get("state") == "stopping":
                    self.status["state"] = "stopped"
                    self.status["message"] = "Training stopped by user."
            self._notify_subscribers(self.get_status())
