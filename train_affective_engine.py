"""
Real-World Affective Model Training Pipeline
Trains the Neuromodulated LLM Bridge and Steering Vectors on Real-World Datasets
(Incident Outages, Technical Dialogues, and Live Web Text Feeds)
Utilizes the x86-64 SSE SIMD Assembly Core (neural.s / neural_core.dll).
"""

import argparse
import os
import sys
import tempfile
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Dict, Any

from affective_neural_network import ReceptorParams, VectorisedEmotionRNN, AnthropicAffectiveLLMBridge
from neural_assembly import AssemblyReceptorEngine
from real_world_datasets import get_training_corpus, REAL_INCIDENT_TIMELINES, RealWorldWebFeeder
from affective_nlp_encoder import RealWorldAffectiveNLPEncoder

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


class TrainableAffectiveSteeringEngine(nn.Module):
    """
    Trainable neural architecture bridging continuous real-world neurochemical dynamics
    to transformer residual steering and cognitive generation parameters.
    """
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.d_model = d_model
        self.rnn = VectorisedEmotionRNN(dt=0.05)
        self.bridge = AnthropicAffectiveLLMBridge(d_model=d_model)
        
        # Assembly acceleration engine
        self.assembly_engine = AssemblyReceptorEngine.get_instance()

        # Trainable adaptive projection heads (consumes both 8-receptor state and bridge steering vector)
        self.cognitive_head = nn.Sequential(
            nn.Linear(8 + d_model, 32),
            nn.SiLU(),
            nn.Linear(32, 6) # [temperature, entropy_beta, memory_bw, prosocial, buffering, defensiveness]
        )

    def forward_assembly_step(self, h_prev: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Executes differentiable RK4 ODE update via receptor integrator."""
        return self.assembly_engine.step_torch_differentiable(h_prev, x, dt=self.rnn.dt)

    def forward_cognitive_prediction(self, h: torch.Tensor) -> torch.Tensor:
        """Predicts cognitive steering parameters jointly from receptor state and residual steering bridge."""
        steer_vec = self.bridge.generate_steering_vector(h)
        combined = torch.cat([h, steer_vec], dim=-1)
        return torch.sigmoid(self.cognitive_head(combined))


def train_model(epochs: int = 25, lr: float = 0.003, use_live_web_data: bool = True):
    print("=" * 88)
    print("TRAINING AFFECTIVE RECURRENT NEURAL ENGINE ON REAL-WORLD DATASETS")
    print("Hardware Accelerator: x86-64 SSE SIMD Assembly Kernel (neural_core.dll)")
    print("=" * 88)

    encoder = RealWorldAffectiveNLPEncoder()
    model = TrainableAffectiveSteeringEngine(d_model=128)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    # 1. Ingest Real-World Dataset Samples
    corpus = get_training_corpus()
    print(f"\n[Dataset] Loaded {len(corpus)} real-world incident & interaction samples.")

    # 2. Ingest Live Web Feed Samples (Hacker News Live)
    if use_live_web_data:
        print("[Dataset] Fetching live web events from HackerNews API...")
        hn_items = RealWorldWebFeeder.fetch_live_hacker_news(limit=10)
        for item in hn_items:
            r, t, _ = encoder.encode(item["text"])
            corpus.append({
                "text": f"[Live Web - {item['title']}]",
                "threat": t,
                "reward": r,
                "label": "live_web"
            })
        print(f"[Dataset] Added {len(hn_items)} live web samples. Total corpus size: {len(corpus)}")

    # 3. Training Loop
    print("\nStarting Training Optimization over Real-World Dynamics...")
    start_time = time.time()
    history_loss = []

    if not corpus:
        raise ValueError("Training corpus is empty; cannot train affective engine.")

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        h_current = model.rnn.h_baseline.unsqueeze(0).clone().requires_grad_(True) # [1, 8]

        for sample in corpus:
            optimizer.zero_grad()

            r_val, t_val, _ = encoder.encode(sample["text"])
            # Blend with ground truth if explicitly provided
            r_target = 0.7 * r_val + 0.3 * sample.get("reward", r_val)
            t_target = 0.7 * t_val + 0.3 * sample.get("threat", t_val)

            x_t = torch.tensor([[r_target, t_target]], dtype=torch.float32)

            # Differentiable continuous state step
            h_next = model.forward_assembly_step(h_current, x_t)

            # Supervised / Self-Consistency Target Formulation
            target_temp = 0.6 + 0.8 * float(t_target)
            target_beta = 1.0 - 0.5 * float(t_target) # Attention sharpening
            target_mem_bw = max(0.1, 1.0 - 0.7 * float(t_target))
            target_prosocial = min(1.0, 0.4 + 0.6 * float(r_target) - 0.3 * float(t_target))
            target_buffering = 0.5 + 0.4 * float(r_target)
            target_defensiveness = min(1.0, 0.1 + 0.85 * float(t_target))

            targets = torch.tensor([[
                target_temp / 2.0, target_beta, target_mem_bw,
                target_prosocial, target_buffering, target_defensiveness
            ]], dtype=torch.float32)

            preds = model.forward_cognitive_prediction(h_next)
            loss = loss_fn(preds, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            h_current = h_next.detach().requires_grad_(True)

        avg_loss = epoch_loss / len(corpus)
        history_loss.append(avg_loss)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.6f} | Final H State: "
                  f"D={h_current[0,0]:.2f} S={h_current[0,1]:.2f} A={h_current[0,4]:.2f} "
                  f"C={h_current[0,6]:.2f} G={h_current[0,7]:.2f}")

    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed:.2f}s! Final Mean Squared Error: {history_loss[-1]:.6f}")

    # Save trained checkpoint atomically
    save_path = "trained_affective_engine.pt"
    dest_dir = os.path.dirname(os.path.abspath(save_path)) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".ckpt_", suffix=".tmp", dir=dest_dir)
    os.close(fd)
    try:
        torch.save({
            "model_state_dict": model.state_dict(),
            "final_loss": history_loss[-1],
            "epochs": epochs
        }, tmp_path)
        os.replace(tmp_path, save_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    print(f"Model checkpoint saved successfully to: {save_path}")

    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the legacy affective steering engine on real-world datasets."
    )
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.003, help="Learning rate")
    parser.add_argument(
        "--no-live-web",
        action="store_true",
        help="Disable live Hacker News web feed ingestion during training",
    )
    args = parser.parse_args()
    train_model(
        epochs=args.epochs,
        lr=args.lr,
        use_live_web_data=not args.no_live_web,
    )


if __name__ == "__main__":
    main()
