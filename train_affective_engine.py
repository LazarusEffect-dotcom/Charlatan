"""
Real-World Affective Model Training Pipeline
Trains the Neuromodulated LLM Bridge and Steering Vectors on Real-World Datasets
(Incident Outages, Technical Dialogues, and Live Web Text Feeds)
Utilizes the x86-64 SSE SIMD Assembly Core (neural.s / neural_core.dll).
"""

import os
import sys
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

        # Trainable adaptive projection heads
        self.cognitive_head = nn.Sequential(
            nn.Linear(8, 32),
            nn.SiLU(),
            nn.Linear(32, 6) # [temperature, entropy_beta, memory_bw, prosocial, buffering, defensiveness]
        )

    def forward_assembly_step(self, h_prev: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Executes hardware-accelerated SIMD update via assembly DLL."""
        return self.assembly_engine.step_torch(h_prev, x, dt=self.rnn.dt)

    def forward_cognitive_prediction(self, h: torch.Tensor) -> torch.Tensor:
        """Predicts cognitive steering parameters from the 8-receptor vector."""
        return torch.sigmoid(self.cognitive_head(h))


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

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        h_current = model.rnn.h_baseline.unsqueeze(0).clone() # [1, 8]

        for sample in corpus:
            optimizer.zero_grad()

            r_val, t_val, _ = encoder.encode(sample["text"])
            # Blend with ground truth if explicitly provided
            r_target = 0.7 * r_val + 0.3 * sample.get("reward", r_val)
            t_target = 0.7 * t_val + 0.3 * sample.get("threat", t_val)

            x_t = torch.tensor([[r_target, t_target]], dtype=torch.float32)

            # Continuous state step via SIMD Assembly
            h_next = model.forward_assembly_step(h_current, x_t)

            # Supervised / Self-Consistency Target Formulation
            # Under high threat (T): temperature should rise/sharpen, defensiveness should rise, memory should throttle
            # Under high reward (R): prosocial and calm should rise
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
            h_current = h_next.detach()

        avg_loss = epoch_loss / len(corpus)
        history_loss.append(avg_loss)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.6f} | Final H State: "
                  f"D={h_current[0,0]:.2f} S={h_current[0,1]:.2f} A={h_current[0,4]:.2f} "
                  f"C={h_current[0,6]:.2f} G={h_current[0,7]:.2f}")

    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed:.2f}s! Final Mean Squared Error: {history_loss[-1]:.6f}")

    # Save trained checkpoint
    save_path = "trained_affective_engine.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "final_loss": history_loss[-1],
        "epochs": epochs
    }, save_path)
    print(f"Model checkpoint saved successfully to: {save_path}")

    return model


if __name__ == "__main__":
    train_model(epochs=30, use_live_web_data=True)
