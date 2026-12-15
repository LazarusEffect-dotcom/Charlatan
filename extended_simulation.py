"""
Extended Affective Engine with ASCII Visualization, Closed-Loop Adaptive Control,
and Mechanistic Transformer Attention & Generation Simulation.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from affective_neural_network import ReceptorParams, VectorisedEmotionRNN, AnthropicAffectiveLLMBridge

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

def render_ascii_sparkline(values, width=30):
    """Renders a robust ASCII bar sparkline for a trajectory."""
    chars = ["_", ".", "-", "=", "+", "*", "#", "%", "@"]
    if not values:
        return chars[0] * width
    min_v, max_v = min(values), max(values)
    if abs(max_v - min_v) < 1e-6:
        return chars[0] * width
    indices = np.linspace(0, len(values) - 1, width, dtype=int)
    sampled = [values[i] for i in indices]
    res = []
    for v in sampled:
        norm = (v - min_v) / (max_v - min_v)
        idx = int(norm * (len(chars) - 1))
        res.append(chars[idx])
    return "".join(res)

class CognitiveTransformerToy(nn.Module):
    """
    Toy Transformer Block with Neuromodulatory Attention & Steering Injection
    Illustrating Anthropic Mechanistic Activation Patching.
    """
    def __init__(self, vocab_size=32, d_model=64, n_heads=4):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Steering projection (SAE latent vector mapping)
        self.W_affect_steer = nn.Linear(8, d_model, bias=False)

    def forward(self, input_ids: torch.Tensor, h_affect: torch.Tensor, 
                temperature: float = 1.0, attn_entropy_beta: float = 1.0):
        """
        Forward pass with neuromodulator-steered attention and residual stream injection.
        """
        B, S = input_ids.shape
        x = self.token_embed(input_ids)  # [B, S, d_model]

        # 1. Residual Stream Steering (Activation Addition)
        steer_vec = self.W_affect_steer(h_affect)  # [B, d_model]
        x = x + steer_vec.unsqueeze(1) * 0.3  # Inject affective steering vector

        # 2. Multi-Head Attention with Noradrenergic Entropy Sharpening
        Q = self.W_q(x).view(B, S, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, S, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, S, self.n_heads, self.d_k).transpose(1, 2)

        # Attention scores scaled by dynamic locus-coeruleus gain
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (math.sqrt(self.d_k) * attn_entropy_beta)
        attn_weights = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_weights, V).transpose(1, 2).contiguous().view(B, S, self.d_model)

        # Residual connection
        x = x + self.W_o(attn_out)

        # LM Head logits
        logits = self.lm_head(x[:, -1, :]) / max(temperature, 0.05)
        probs = F.softmax(logits, dim=-1)
        return logits, probs, attn_weights

def run_extended_experiment():
    # Adjusted params with balanced recovery time constants
    params = ReceptorParams(
        alpha_D=1.20, gamma_D=0.50, K_D=0.40, beta_D=0.70,
        Lambda_S=0.80, S_max=1.00, gamma_S=0.20,
        alpha_O=0.80, gamma_O=0.25,
        alpha_E=1.50, gamma_E=0.50,
        alpha_A=2.20, gamma_A=1.10,  # Fast clearance of acute adrenaline
        alpha_N=1.10, gamma_N=0.60,
        alpha_C=0.40, gamma_C=0.15,  # Balanced physiological clearance of cortisol
        alpha_G=1.10, gamma_G=0.30
    )
    rnn = VectorisedEmotionRNN(params=params, dt=0.08)
    bridge = AnthropicAffectiveLLMBridge(d_model=64)
    toy_llm = CognitiveTransformerToy(vocab_size=16, d_model=64)

    # 5 Long Phases to capture steady states and recovery
    phases = [
        ("Phase 1: Baseline Calm", 50, 0.40, 0.01),
        ("Phase 2: Acute P0 Threat Shock", 40, 0.00, 0.95),
        ("Phase 3: Prolonged High-Stress Crunch", 60, 0.10, 0.60),
        ("Phase 4: Breakthrough Resolution & Reward", 60, 0.95, 0.02),
        ("Phase 5: Homeostatic Recovery & Rest", 70, 0.20, 0.00),
    ]

    h_t = rnn.h_baseline.unsqueeze(0).clone()
    records = {name: [] for name in VectorisedEmotionRNN.NAMES}
    metrics_records = {"Temperature": [], "MemoryBW": [], "Defensiveness": [], "AttentionBeta": []}

    step = 0
    print(f"{'Step':<5} | {'Phase':<28} | {'D':<6} {'S':<6} {'O':<6} {'E':<6} {'A':<6} {'N':<6} {'C':<6} {'G':<6} | {'Temp':<5} {'MemBW':<6}")
    print("-" * 95)

    for p_name, duration, r_base, t_base in phases:
        for _ in range(duration):
            step += 1
            # Closed-loop behavioral adaptation:
            # Endorphins buffer perceived threat
            cur_E = h_t[0, 3].item()
            effective_T = max(0.0, t_base - 0.35 * cur_E)

            # Cortisol blunts perceived reward
            cur_C = h_t[0, 6].item()
            effective_R = max(0.0, r_base * (1.0 - 0.3 * cur_C))

            x_t = torch.tensor([[effective_R, effective_T]], dtype=torch.float32)
            h_t = rnn.step_rk4(h_t, x_t)

            cog = bridge.compute_cognitive_modulation(h_t[0])

            # Store for trajectory sparklines
            for i, name in enumerate(VectorisedEmotionRNN.NAMES):
                records[name].append(h_t[0, i].item())

            metrics_records["Temperature"].append(cog["effective_temperature"])
            metrics_records["MemoryBW"].append(cog["memory_bandwidth"])
            metrics_records["Defensiveness"].append(cog["threat_defensiveness"])
            metrics_records["AttentionBeta"].append(cog["attention_entropy_beta"])

            if step % 25 == 0 or step == 1:
                vals = [h_t[0, i].item() for i in range(8)]
                print(f"{step:<5} | {p_name:<28} | "
                      f"{vals[0]:.3f}  {vals[1]:.3f}  {vals[2]:.3f}  {vals[3]:.3f}  "
                      f"{vals[4]:.3f}  {vals[5]:.3f}  {vals[6]:.3f}  {vals[7]:.3f} | "
                      f"{cog['effective_temperature']:.2f}  {cog['memory_bandwidth']:.2f}")

    print("\n" + "=" * 80)
    print("DYNAMICAL TRAJECTORY SPARKLINE TELEMETRY (Across All 280 Steps)")
    print("=" * 80)
    for name in VectorisedEmotionRNN.NAMES:
        arr = records[name]
        spark = render_ascii_sparkline(arr, width=40)
        print(f"{name:<15} [min={min(arr):.3f}, max={max(arr):.3f}, end={arr[-1]:.3f}] : |{spark}|")

    print("\nCOGNITIVE MODULATION TELEMETRY:")
    for k, arr in metrics_records.items():
        spark = render_ascii_sparkline(arr, width=40)
        print(f"{k:<15} [min={min(arr):.2f}, max={max(arr):.2f}, end={arr[-1]:.2f}] : |{spark}|")

if __name__ == "__main__":
    run_extended_experiment()
