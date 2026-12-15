"""
Affective Artificial Neural Network (AffectiveANNModel) - v3.0 Transformer Architecture
Deep Continuous Neuromodulated Architecture for Dynamic Emotion Understanding & Generation Directivity.

Components:
1. Subword Hash Tokenizer (8,192 vocabulary, 128 max sequence length, CRC32 deterministic hashing)
2. Neural Semantic Encoder (128-dim Embedding + Positional Embedding + 2-layer Transformer Encoder + Masked Attention Pooling + LayerNorm + SiLU -> 256-dim Semantic Representation)
3. Emotion Understanding Head (256 -> 128 -> SiLU -> Dropout 0.2 -> 7 Affective Categories)
4. Dynamic Physiological Drive Head (256 -> 128 -> SiLU -> 64 -> SiLU -> 5 Physiological Drives -> Sigmoid)
5. Neuromodulatory Cognitive Steering Head ([256 semantic + 8 receptor] -> 128 -> SiLU -> 64 -> SiLU -> 8 Coordinates -> Sigmoid)
6. Hardware-Accelerated 8-Receptor SSE SIMD Assembly Kernel (neural_core.dll) with portable RK4 fallback
7. Safe Checkpoint Migration & Self-Contained 4-bit/8-bit Linear Quantization Subsystem
"""

import os
import sys
import tempfile
import threading
import time
import math
import re
import zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Tuple, List, Optional, Union

from neural_assembly import AssemblyReceptorEngine

# 4-bit quantization support via bitsandbytes (optional)
try:
    import bitsandbytes as bnb
    BNB_AVAILABLE = True
except ImportError:
    BNB_AVAILABLE = False
    bnb = None

EMOTION_NAMES = [
    "JOY_TRIUMPH",         # 0
    "CRISIS_PANIC",        # 1
    "BONDING_EMPATHY",     # 2
    "BURNOUT_STRESS",      # 3
    "CALM_EQUILIBRIUM",    # 4
    "CONFLICT_ANGER",      # 5
    "CURIOSITY_FLOW"       # 6
]

RECEPTOR_NAMES = [
    "Dopamine", "Serotonin", "Oxytocin", "Endorphins",
    "Adrenaline", "Norepinephrine", "Cortisol", "GABA"
]
RECEPTOR_SYMBOLS = ["D", "S", "O", "E", "A", "N", "C", "G"]

CHECKPOINT_FORMAT_VERSION = "3.0"


def get_device() -> torch.device:
    """
    Detects and returns the optimal available hardware execution device.
    Prefers NVIDIA CUDA GPU when available, falling back safely to CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def init_layer_weights(module: nn.Module):
    """
    Applies standard, stable weight initialization across model modules.
    """
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].fill_(0)
    elif isinstance(module, nn.LayerNorm):
        if module.elementwise_affine:
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)


class _PackedLinear4bit(nn.Module):
    """Self-contained grouped symmetric INT4 quantized linear layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: Optional[torch.Tensor] = None,
        group_size: int = 64,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        numel = self.out_features * self.in_features
        pad = (self.group_size - (numel % self.group_size)) % self.group_size
        groups = (numel + pad) // self.group_size
        self.register_buffer("packed_weight", torch.zeros((groups, self.group_size // 2), dtype=torch.uint8))
        self.register_buffer("scales", torch.ones((groups, 1), dtype=torch.float16))
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone().float())
        else:
            self.bias = None

    @classmethod
    def from_float(cls, linear: nn.Linear, group_size: int = 64) -> "_PackedLinear4bit":
        qmod = cls(linear.in_features, linear.out_features, bias=linear.bias, group_size=group_size)
        w = linear.weight.detach().cpu().float().reshape(-1)
        pad = (group_size - (w.numel() % group_size)) % group_size
        if pad:
            w = F.pad(w, (0, pad))
        w_groups = w.view(-1, group_size)
        scales = (w_groups.abs().amax(dim=1, keepdim=True) / 7.0).clamp_min(1e-8)
        q = torch.clamp(torch.round(w_groups / scales), -7, 7).to(torch.int8) + 8
        lo = q[:, 0::2].to(torch.uint8)
        hi = q[:, 1::2].to(torch.uint8)
        qmod.packed_weight.copy_(lo | (hi << 4))
        qmod.scales.copy_(scales.to(torch.float16))
        return qmod.to(linear.weight.device)

    def unpack_weights(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        lo = (self.packed_weight & 0x0F).to(torch.int8) - 8
        hi = ((self.packed_weight >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack([lo, hi], dim=-1).view(-1, self.group_size).float()
        w = (unpacked * self.scales.float()).reshape(-1)[: self.out_features * self.in_features]
        return w.view(self.out_features, self.in_features).to(dtype)

    @property
    def logical_numel(self) -> int:
        return self.out_features * self.in_features + (self.out_features if self.bias is not None else 0)

    @property
    def weight(self) -> torch.Tensor:
        return self.unpack_weights().to(self.packed_weight.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.unpack_weights(dtype=x.dtype).to(x.device)
        b = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class _PackedLinear8bit(nn.Module):
    """Self-contained per-row symmetric INT8 quantized linear layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("qweight", torch.zeros((self.out_features, self.in_features), dtype=torch.int8))
        self.register_buffer("scales", torch.ones((self.out_features, 1), dtype=torch.float16))
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone().float())
        else:
            self.bias = None

    @classmethod
    def from_float(cls, linear: nn.Linear) -> "_PackedLinear8bit":
        qmod = cls(linear.in_features, linear.out_features, bias=linear.bias)
        w = linear.weight.detach().cpu().float()
        scales = (w.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        q = torch.clamp(torch.round(w / scales), -128, 127).to(torch.int8)
        qmod.qweight.copy_(q)
        qmod.scales.copy_(scales.to(torch.float16))
        return qmod.to(linear.weight.device)

    def unpack_weights(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return (self.qweight.float() * self.scales.float()).to(dtype)

    @property
    def logical_numel(self) -> int:
        return self.out_features * self.in_features + (self.out_features if self.bias is not None else 0)

    @property
    def weight(self) -> torch.Tensor:
        return self.unpack_weights().to(self.qweight.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.unpack_weights(dtype=x.dtype).to(x.device)
        b = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class SubwordHashTokenizer:
    """
    Robust deterministic hashing tokenizer mapping arbitrary strings to fixed subword & token index sequences.
    Uses C-accelerated CRC32 for process-independent deterministic token hashing across all sessions.
    Vocab size: 8,192 tokens. Max seq len: 128.
    """
    def __init__(self, vocab_size: int = 8192, max_seq_len: int = 128):
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len

    def tokenize(self, text: str) -> torch.Tensor:
        clean = text.lower().strip()
        tokens = re.findall(r"\b\w+\b|[!?,.;]", clean)
        ids = []
        for token in tokens:
            b_tok = token.encode("utf-8")
            h1 = (zlib.crc32(b_tok) % (self.vocab_size - 1)) + 1
            ids.append(h1)
            if len(token) >= 3:
                h2 = (zlib.crc32(token[:3].encode("utf-8")) % (self.vocab_size - 1)) + 1
                ids.append(h2)
            if len(ids) >= self.max_seq_len:
                break
        
        if not ids:
            ids = [0]
        while len(ids) < self.max_seq_len:
            ids.append(0)
            
        return torch.tensor(ids[:self.max_seq_len], dtype=torch.long)

    def batch_tokenize(self, texts: List[str]) -> torch.Tensor:
        tensors = [self.tokenize(t) for t in texts]
        return torch.stack(tensors, dim=0)


class AffectiveNeuralEncoder(nn.Module):
    """
    Encodes text token sequences into a dense 256-dimensional semantic affective representation
    using learned token + positional embeddings (128-dim), a 2-layer Pre-Norm Transformer Encoder,
    masked attention pooling, and an out_proj layer with LayerNorm and SiLU.
    """
    def __init__(
        self,
        vocab_size: int = 8192,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        max_seq_len: int = 128,
        dropout: float = 0.15
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.dropout_rate = dropout

        # Token & positional embeddings
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_seq_len, embed_dim)

        # 2-layer Pre-Norm Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        # Attention-based pooling over non-padding tokens
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        # Projection layer: Semantic representation dimension = 256, with LayerNorm and SiLU
        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU()
        )

        # Initialize weights
        self.apply(init_layer_weights)

    def forward(self, x_tokens: torch.Tensor) -> torch.Tensor:
        # x_tokens: [B, S]
        if x_tokens.size(1) > self.max_seq_len:
            x_tokens = x_tokens[:, :self.max_seq_len]
        bsz, seq_len = x_tokens.shape
        positions = torch.arange(seq_len, device=x_tokens.device).unsqueeze(0).expand(bsz, seq_len)

        x = self.embedding(x_tokens) + self.pos_embedding(positions)  # [B, S, embed_dim]
        pad_mask = x_tokens.eq(0)
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False

        enc_out = self.transformer(x, src_key_padding_mask=pad_mask)  # [B, S, embed_dim]

        # Masked attention-based pooling
        attn_scores = self.attention(enc_out).masked_fill(pad_mask.unsqueeze(-1), -1e9)
        attn_weights = F.softmax(attn_scores, dim=1)
        pooled = torch.sum(enc_out * attn_weights, dim=1)             # [B, embed_dim]

        # Output projection with LayerNorm and SiLU -> [B, 256]
        return self.out_proj(pooled)


class AffectiveANNModel(nn.Module):
    """
    Upgraded Neuromodulated 8-Receptor Artificial Neural Network (v3.0 Transformer Architecture).
    Preserves the exact forward contract, steering contract, and response generation directivity.
    """
    def __init__(
        self,
        vocab_size: int = 8192,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        max_seq_len: int = 128
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len

        self.tokenizer = SubwordHashTokenizer(vocab_size=vocab_size, max_seq_len=max_seq_len)
        self.encoder = AffectiveNeuralEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            num_heads=4,
            max_seq_len=max_seq_len,
            dropout=0.15
        )

        # 1. Emotion Classification Head (Input: 256, Hidden: 128, SiLU, Dropout 0.2, Output: 7 categories)
        self.emotion_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, len(EMOTION_NAMES))
        )

        # 2. Physiological Driving Force Head (Input: 256, Hidden: 128 & 64, SiLU, Output: 5 drives, Sigmoid)
        # Drives vector: [Reward R, Threat T, delta_O, delta_G, delta_C]
        self.drive_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 5),
            nn.Sigmoid()
        )

        # 3. Cognitive Steering Head (Input: 256 semantic + 8 h_state = 264, Hidden: 128 & 64, SiLU, Output: 8, Sigmoid)
        self.steering_head = nn.Sequential(
            nn.Linear(256 + 8, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 8),
            nn.Sigmoid()
        )

        # Baseline resting equilibrium state (calm, safe baseline)
        self.register_buffer("h_baseline", torch.tensor([0.22, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70], dtype=torch.float32))

        # 4-bit quantization state
        self.is_quantized = False
        self.quantization_config = None
        self._original_state_dict = None

        # Hardware SIMD Assembly Engine reference
        self.assembly_engine = AssemblyReceptorEngine.get_instance()
        self._inference_lock = threading.RLock()

        # Initialize heads
        self.emotion_head.apply(init_layer_weights)
        self.drive_head.apply(init_layer_weights)
        self.steering_head.apply(init_layer_weights)

    @staticmethod
    def _count_module_params(module: nn.Module) -> Tuple[int, int]:
        """Return (total_logical_params, trainable_params) accurately even when quantized."""
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        non_trainable = sum(p.numel() for p in module.parameters() if not p.requires_grad)
        quant_logical = sum(
            m.logical_numel
            for m in module.modules()
            if isinstance(m, (_PackedLinear4bit, _PackedLinear8bit))
        )
        total = trainable + non_trainable + quant_logical
        return total, trainable

    def get_parameter_counts(self) -> Dict[str, Any]:
        """
        Calculates exact parameter counts across total, trainable, non-trainable,
        encoder, and each individual head (accounting for packed quantized layers).
        """
        total_params, trainable_params = self._count_module_params(self)
        non_trainable_params = total_params - trainable_params

        encoder_params, _ = self._count_module_params(self.encoder)
        emotion_head_params, _ = self._count_module_params(self.emotion_head)
        drive_head_params, _ = self._count_module_params(self.drive_head)
        steering_head_params, _ = self._count_module_params(self.steering_head)

        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "non_trainable_parameters": non_trainable_params,
            "encoder_parameters": encoder_params,
            "emotion_head_parameters": emotion_head_params,
            "drive_head_parameters": drive_head_params,
            "steering_head_parameters": steering_head_params,
            "architecture_version": CHECKPOINT_FORMAT_VERSION
        }

    @staticmethod
    def compute_steering_targets(
        emotion_indices: torch.Tensor,
        target_drives: torch.Tensor,
    ) -> torch.Tensor:
        """Compute supervised [B, 8] steering targets in [0, 1] for training `steering_head`.

        Dimensions: [temp_norm, valence_norm, arousal, empathy, urgency, depth, calm, defensiveness].
        """
        # Canonical emotion prototypes matching EMOTION_NAMES order:
        # 0:JOY_TRIUMPH, 1:CRISIS_PANIC, 2:BONDING_EMPATHY, 3:BURNOUT_STRESS,
        # 4:CALM_EQUILIBRIUM, 5:CONFLICT_ANGER, 6:CURIOSITY_FLOW
        proto = torch.tensor(
            [
                [0.72, 0.90, 0.72, 0.65, 0.45, 0.65, 0.55, 0.10],  # JOY_TRIUMPH
                [0.35, 0.15, 0.92, 0.45, 0.92, 0.70, 0.25, 0.80],  # CRISIS_PANIC
                [0.62, 0.85, 0.40, 0.92, 0.25, 0.60, 0.75, 0.08],  # BONDING_EMPATHY
                [0.45, 0.25, 0.30, 0.88, 0.18, 0.45, 0.82, 0.25],  # BURNOUT_STRESS
                [0.52, 0.60, 0.25, 0.55, 0.30, 0.68, 0.85, 0.12],  # CALM_EQUILIBRIUM
                [0.38, 0.18, 0.80, 0.40, 0.65, 0.60, 0.50, 0.85],  # CONFLICT_ANGER
                [0.65, 0.75, 0.58, 0.55, 0.40, 0.90, 0.65, 0.10],  # CURIOSITY_FLOW
            ],
            dtype=torch.float32,
            device=emotion_indices.device,
        )
        idx = emotion_indices.clamp(0, len(EMOTION_NAMES) - 1)
        targets = proto[idx].clone()
        # Blend continuous reward/threat drive signals into valence, arousal, urgency, defensiveness
        r = target_drives[:, 0].clamp(0.0, 1.0)
        t = target_drives[:, 1].clamp(0.0, 1.0)
        targets[:, 1] = torch.clamp(0.7 * targets[:, 1] + 0.3 * (0.5 + 0.5 * (r - t)), 0.0, 1.0)
        targets[:, 2] = torch.clamp(0.7 * targets[:, 2] + 0.3 * torch.maximum(r, t), 0.0, 1.0)
        targets[:, 4] = torch.clamp(0.75 * targets[:, 4] + 0.25 * t, 0.0, 1.0)
        targets[:, 7] = torch.clamp(0.75 * targets[:, 7] + 0.25 * t, 0.0, 1.0)
        return targets

    def encode_text(self, text: str) -> List[float]:
        """Encode text into an L2-normalized 256-dim semantic vector for memory retrieval."""
        with self._inference_lock:
            was_training = self.training
            if was_training:
                self.eval()
            device = next(self.parameters()).device
            with torch.no_grad():
                tokens = self.tokenizer.tokenize(str(text or "")).unsqueeze(0).to(device)
                sem = self.encoder(tokens)[0]
                normed = F.normalize(sem.float(), p=2, dim=0)
                vec = normed.cpu().tolist()
            if was_training:
                self.train()
            return vec

    def get_architecture_config(self) -> Dict[str, Any]:
        """Returns full specification of the upgraded architecture."""
        return {
            "version": CHECKPOINT_FORMAT_VERSION,
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "max_seq_len": self.max_seq_len,
            "encoder_type": "transformer",
            "num_transformer_layers": self.encoder.num_layers,
            "num_attention_heads": self.encoder.num_heads,
            "encoder_dropout": 0.15,
            "semantic_dim": 256,
            "emotion_classes": len(EMOTION_NAMES),
            "emotion_labels": list(EMOTION_NAMES),
            "drive_dim": 5,
            "steering_input_dim": 264,
            "steering_output_dim": 8,
            "receptor_names": list(RECEPTOR_NAMES)
        }

    def forward_understanding(self, text_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Passes text tokens through neural encoder and outputs:
        (semantic_embeddings [B, 256], emotion_logits [B, 7], drives [B, 5])
        """
        sem_embed = self.encoder(text_tokens)      # [B, 256]
        logits = self.emotion_head(sem_embed)      # [B, 7]
        drives = self.drive_head(sem_embed)        # [B, 5]
        return sem_embed, logits, drives

    def step_receptors_assembly(
        self,
        h_current: np.ndarray,
        r_val: float,
        t_val: float,
        delta_o: float = 0.0,
        delta_g: float = 0.0,
        delta_c: float = 0.0,
        dt: float = 0.05
    ) -> np.ndarray:
        """
        Executes hardware-accelerated SSE SIMD Assembly step on neural_core.dll (or portable RK4 fallback).
        """
        x_vec = np.array([r_val, t_val], dtype=np.float64)
        h_updated = h_current.copy()
        for _ in range(2):
            h_updated = self.assembly_engine.step(h_updated, x_vec, dt=dt)
        
        # Neuropeptide infusions
        h_updated[2] = float(np.clip(h_updated[2] + delta_o, 0.0, 2.5)) # Oxytocin
        h_updated[7] = float(np.clip(h_updated[7] + delta_g, 0.0, 1.5)) # GABA
        h_updated[6] = float(np.clip(h_updated[6] + delta_c, 0.0, 2.5)) # Cortisol
        return h_updated

    def predict_steering(
        self,
        sem_embed: torch.Tensor,
        h_state: torch.Tensor,
        detected_emotion: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Projects semantic context [B, 256] and 8-receptor vector [B, 8] into response generation parameters.
        Concatenated input is [B, 264]. Output is 8-dimensional steering vector.
        """
        with self._inference_lock:
            feat = torch.cat([sem_embed, h_state], dim=-1) # [B, 264]
            raw_steering = self.steering_head(feat)[0]     # [8]

        temp = float(0.20 + 1.00 * raw_steering[0].item())
        valence = float(-1.0 + 2.0 * raw_steering[1].item())
        arousal = float(raw_steering[2].item())
        empathy = float(raw_steering[3].item())
        urgency = float(raw_steering[4].item())
        depth = float(raw_steering[5].item())
        calm = float(raw_steering[6].item())
        defensiveness = float(raw_steering[7].item())

        # Determine dominant affective stance combining continuous neurochemistry with detected affect
        h_arr = h_state[0].detach().cpu().numpy()
        D, S, O, E, A, N, C, G = h_arr

        if detected_emotion == "CRISIS_PANIC" or (A > 0.35 and detected_emotion != "CALM_EQUILIBRIUM"):
            stance = "CRISIS_VIGILANT"
            urgency = max(urgency, 0.85)
            defensiveness = max(defensiveness, 0.70)
        elif detected_emotion == "BURNOUT_STRESS" or (C > 0.60 and detected_emotion not in ["CURIOSITY_FLOW", "BONDING_EMPATHY", "JOY_TRIUMPH"]):
            stance = "BURNOUT_GENTLE_SUPPORT"
            empathy = max(empathy, 0.75)
            urgency = min(urgency, 0.20)
        elif detected_emotion == "JOY_TRIUMPH" or D > 0.45:
            stance = "FLOW_HIGH_AGENCY"
            temp = max(temp, 0.85)
            valence = max(valence, 0.70)
        elif detected_emotion == "BONDING_EMPATHY" or O > 0.45:
            stance = "COLLABORATIVE_EMPATHIC"
            empathy = max(empathy, 0.85)
        elif detected_emotion == "CONFLICT_ANGER":
            stance = "PROTECTIVE_GUARD"
            defensiveness = max(defensiveness, 0.80)
        elif detected_emotion == "CURIOSITY_FLOW":
            stance = "ANALYTICAL_GROUNDING"
            depth = max(depth, 0.85)
        elif G > 0.65 or calm > 0.60:
            stance = "CALM_HOMEOSTATIC"
        else:
            stance = "ANALYTICAL_GROUNDING"

        return {
            "effective_temperature": round(temp, 2),
            "valence": round(valence, 2),
            "arousal": round(arousal, 2),
            "empathy_warmth": round(empathy, 2),
            "urgency_directness": round(urgency, 2),
            "analytical_depth": round(depth, 2),
            "calm_soothing": round(calm, 2),
            "threat_defensiveness": round(defensiveness, 2),
            "affective_stance": stance
        }

    def quantize_4bit(self) -> Dict[str, Any]:
        """
        Convert model linear layers to 4-bit INT4 quantization.
        Preserves trained weights, requires zero external dependencies, and executes on CPU and GPU.
        """
        with self._inference_lock:
            if self.is_quantized and self.quantization_config and self.quantization_config.get("bits") == 4:
                return {"status": "already_quantized", "message": "Model is already 4-bit quantized."}
            if self.is_quantized:
                self.dequantize()

            def _quantize_module(module: nn.Module):
                for name, child in list(module.named_children()):
                    if type(child) is nn.Linear:
                        setattr(module, name, _PackedLinear4bit.from_float(child))
                    else:
                        _quantize_module(child)

            _quantize_module(self)
            self.is_quantized = True
            self.quantization_config = {"bits": 4, "dtype": "int4", "format": "int4_group"}

            counts = self.get_parameter_counts()
            total_params = counts["total_parameters"]
            float32_mem = total_params * 4 / (1024**3)
            int4_mem = total_params * 0.5 / (1024**3)

            return {
                "status": "quantized",
                "message": "Model converted to 4-bit INT4 quantization.",
                "total_parameters": total_params,
                "float32_memory_gb": round(float32_mem, 4),
                "int4_memory_gb": round(int4_mem, 4),
                "memory_reduction_percent": round((1 - 0.5/4) * 100, 1),
                "quantization_config": self.quantization_config
            }

    def quantize_8bit(self) -> Dict[str, Any]:
        """Convert model linear layers to 8-bit INT8 quantization."""
        with self._inference_lock:
            if self.is_quantized and self.quantization_config and self.quantization_config.get("bits") == 8:
                return {"status": "already_quantized", "message": "Model is already 8-bit quantized."}
            if self.is_quantized:
                self.dequantize()

            def _quantize_module(module: nn.Module):
                for name, child in list(module.named_children()):
                    if type(child) is nn.Linear:
                        setattr(module, name, _PackedLinear8bit.from_float(child))
                    else:
                        _quantize_module(child)

            _quantize_module(self)
            self.is_quantized = True
            self.quantization_config = {"bits": 8, "dtype": "int8", "format": "int8_weight"}

            total_params = self.get_parameter_counts()["total_parameters"]
            return {
                "status": "quantized",
                "message": "Model converted to 8-bit INT8 quantization.",
                "total_parameters": total_params,
                "quantization_config": self.quantization_config
            }

    def dequantize(self) -> Dict[str, Any]:
        """Deconvert model weights back to float32."""
        with self._inference_lock:
            if not self.is_quantized:
                return {"status": "not_quantized", "message": "Model is not currently quantized."}

            def _dequantize_module(module: nn.Module):
                for name, child in list(module.named_children()):
                    if hasattr(child, "unpack_weights") and hasattr(child, "in_features"):
                        W = child.unpack_weights()
                        has_bias = child.bias is not None
                        lin = nn.Linear(
                            child.in_features,
                            child.out_features,
                            bias=has_bias,
                            device=W.device,
                            dtype=W.dtype,
                        )
                        with torch.no_grad():
                            lin.weight.copy_(W)
                            if has_bias:
                                lin.bias.copy_(child.bias.to(device=W.device, dtype=W.dtype))
                        setattr(module, name, lin)
                    else:
                        _dequantize_module(child)

            _dequantize_module(self)
            self.is_quantized = False
            self.quantization_config = None

            return {
                "status": "dequantized",
                "message": "Model dequantized back to float32."
            }

    def process_text_turn(self, utterance: str, h_current: np.ndarray) -> Dict[str, Any]:
        """
        Full inference step for a user conversational turn:
        1. Tokens -> Neural text encoder
        2. Understands emotion & drives
        3. Steps continuous 8-receptor state via SIMD assembly
        4. Calculates response direction parameters
        """
        with self._inference_lock:
            was_training = self.training
            if was_training:
                self.eval()
            device = next(self.parameters()).device
            with torch.no_grad():
                tokens = self.tokenizer.tokenize(utterance).unsqueeze(0).to(device) # [1, max_seq_len]
                sem_embed, logits, drives = self.forward_understanding(tokens)
                
                probs = F.softmax(logits, dim=-1)[0]
                pred_idx = int(torch.argmax(probs).item())
                detected_emotion = EMOTION_NAMES[pred_idx]
                confidence = float(probs[pred_idx].item())

                # Drives
                drives_vec = drives[0].cpu().numpy()
                r_eff = float(drives_vec[0])
                t_eff = float(drives_vec[1])
                delta_o = float(drives_vec[2] * 0.15) if detected_emotion == "BONDING_EMPATHY" else 0.0
                delta_g = float(drives_vec[3] * 0.15) if detected_emotion == "CALM_EQUILIBRIUM" else 0.0
                delta_c = float(drives_vec[4] * 0.20) if detected_emotion in ["CRISIS_PANIC", "BURNOUT_STRESS"] else 0.0

                # Step 8-receptor state
                h_next = self.step_receptors_assembly(h_current, r_eff, t_eff, delta_o, delta_g, delta_c)

                # Predict steering
                h_tensor = torch.tensor(h_next, dtype=torch.float32, device=device).unsqueeze(0)
                steering = self.predict_steering(sem_embed, h_tensor, detected_emotion=detected_emotion)

                # Trajectory velocity
                delta_h = h_next - h_current

                result = {
                    "detected_emotion": detected_emotion,
                    "confidence": round(confidence, 3),
                    "emotion_probabilities": {name: round(float(probs[i]), 3) for i, name in enumerate(EMOTION_NAMES)},
                    "effective_drives": {"R": round(r_eff, 3), "T": round(t_eff, 3)},
                    "h_state": {name: round(float(h_next[i]), 3) for i, name in enumerate(RECEPTOR_NAMES)},
                    "h_raw": h_next,
                    "trajectory_velocity": {name: round(float(delta_h[i]), 4) for i, name in enumerate(RECEPTOR_NAMES)},
                    "cognitive_steering": steering
                }
            if was_training:
                self.train()
            return result


# ==============================================================================
# SAFE CHECKPOINT MIGRATION & MANAGEMENT SUBSYSTEM
# ==============================================================================

def detect_checkpoint_format(ckpt: Any) -> str:
    """
    Detects the format version and provenance of a checkpoint dictionary.
    """
    if not isinstance(ckpt, dict):
        return "unknown_non_dict"
    if ckpt.get("checkpoint_format_version") == CHECKPOINT_FORMAT_VERSION:
        return "v3_transformer"
    if ckpt.get("checkpoint_format_version") == "2.0":
        return "v2_legacy_gru"
    if "val_accuracy" in ckpt and "optimizer_state_dict" in ckpt:
        return "v1_kaggle_legacy"
    if "model_state_dict" in ckpt:
        return "v1_local_legacy"
    if any(k.startswith("encoder.") for k in ckpt.keys()):
        return "raw_state_dict"
    return "unknown"


def _unpack_legacy_quantized_state(
    raw_state: Dict[str, Any], target_shapes: Dict[str, torch.Size]
) -> Dict[str, Any]:
    """Unpack legacy INT4 (.packed_weight/.scales) and INT8 (.qweight/.scales) tensors to float weights."""
    normalized = dict(raw_state)
    for key, target_shape in target_shapes.items():
        if not key.endswith(".weight") or isinstance(normalized.get(key), torch.Tensor):
            continue
        prefix = key[: -len(".weight")]
        scales = normalized.get(f"{prefix}.scales")
        if not isinstance(scales, torch.Tensor) or scales.is_sparse or len(target_shape) != 2:
            continue
        out_f, in_f = int(target_shape[0]), int(target_shape[1])
        packed4 = normalized.get(f"{prefix}.packed_weight")
        qweight8 = normalized.get(f"{prefix}.qweight")
        if (
            isinstance(packed4, torch.Tensor)
            and not packed4.is_sparse
            and packed4.ndim == 2
            and packed4.shape[0] > 0
            and packed4.shape[1] > 0
            and scales.shape == (int(packed4.shape[0]), 1)
        ):
            group_size = int(packed4.shape[1]) * 2
            lo = (packed4 & 0x0F).to(torch.int8) - 8
            hi = ((packed4 >> 4) & 0x0F).to(torch.int8) - 8
            unpacked = torch.stack([lo, hi], dim=-1).view(-1, group_size).float()
            flat = (unpacked * scales.float()).reshape(-1)
            if flat.numel() >= out_f * in_f:
                normalized[key] = flat[: out_f * in_f].view(out_f, in_f)
        elif (
            isinstance(qweight8, torch.Tensor)
            and not qweight8.is_sparse
            and qweight8.shape == target_shape
            and scales.shape == (out_f, 1)
        ):
            normalized[key] = (qweight8.float() * scales.float()).view(out_f, in_f)
    return normalized


def migrate_checkpoint(
    model: AffectiveANNModel,
    checkpoint: Dict[str, Any],
    device: Optional[torch.device] = None
) -> Dict[str, Any]:
    """
    Safe migration mechanism:
    1. Detects old and new checkpoint formats (including legacy packed INT4/INT8 weights).
    2. Validates and stages migrated tensors BEFORE mutating the live model.
    3. Loads compatible model tensors when their names and dimensions match.
    4. Initializes incompatible or newly added layers properly.
    5. Reports the number of transferred and newly initialized parameters.
    6. Preserves the live model's quantization mode even if loading fails.
    """
    if device is None:
        device = next(model.parameters()).device

    lock = getattr(model, "_inference_lock", None)
    if lock is not None:
        lock.acquire()
    try:
        format_detected = detect_checkpoint_format(checkpoint)
        raw_state_in = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else {}
        if not isinstance(raw_state_in, dict):
            raise ValueError("Checkpoint state dict must be a mapping")

        # Build canonical float reference state BEFORE mutating the live model
        model_state = _export_portable_state_dict(model)
        prior_state = {k: v.clone() for k, v in model_state.items()}
        target_shapes = {k: v.shape for k, v in model_state.items()}
        raw_state = _unpack_legacy_quantized_state(raw_state_in, target_shapes)

        new_state: Dict[str, torch.Tensor] = {}
        transferred_params = 0
        reinitialized_params = 0
        transferred_layers = []
        reinitialized_layers = []

        for key, param in model_state.items():
            cand = raw_state.get(key)
            if isinstance(cand, torch.Tensor) and not cand.is_sparse and cand.shape == param.shape:
                new_state[key] = cand.to(device=device, dtype=param.dtype)
                p_count = param.numel()
                transferred_params += p_count
                transferred_layers.append({"name": key, "shape": list(param.shape), "params": p_count})
            else:
                new_state[key] = param.to(device)
                p_count = param.numel()
                reinitialized_params += p_count
                if key in raw_state and isinstance(cand, torch.Tensor) and cand.is_sparse:
                    reason = "Sparse tensor unsupported"
                    found_shape = list(cand.shape)
                elif key in raw_state and isinstance(cand, torch.Tensor):
                    reason = "Shape mismatch"
                    found_shape = list(cand.shape)
                elif key in raw_state:
                    reason = "Invalid non-tensor checkpoint entry"
                    found_shape = None
                else:
                    reason = "New layer not in checkpoint"
                    found_shape = None
                reinitialized_layers.append({
                    "name": key,
                    "expected_shape": list(param.shape),
                    "found_shape": found_shape,
                    "params": p_count,
                    "reason": reason
                })

        # Commit staged weights into live model, restoring prior weights and quantization mode on failure
        restore_qbits = (model.quantization_config or {}).get("bits") if getattr(model, "is_quantized", False) else None
        if restore_qbits is not None:
            model.dequantize()
        try:
            model.load_state_dict(new_state)
        except Exception:
            try:
                model.load_state_dict({k: v.to(device=device) for k, v in prior_state.items()})
            except Exception:
                pass
            raise
        finally:
            if restore_qbits == 4 and not getattr(model, "is_quantized", False):
                model.quantize_4bit()
            elif restore_qbits == 8 and not getattr(model, "is_quantized", False):
                model.quantize_8bit()
    finally:
        if lock is not None:
            lock.release()

    total_params = transferred_params + reinitialized_params
    pct_transferred = (transferred_params / total_params * 100.0) if total_params > 0 else 0.0

    # Architecture changed if any parameter layer was reinitialized
    architecture_changed = reinitialized_params > 0
    must_reset_optimizer = architecture_changed

    summary = (
        f"Format '{format_detected}' loaded: {transferred_params:,} / {total_params:,} parameters "
        f"transferred ({pct_transferred:.1f}%). {reinitialized_params:,} parameters freshly initialized. "
        f"Optimizer reset: {must_reset_optimizer}."
    )

    return {
        "format_detected": format_detected,
        "transferred_parameters": transferred_params,
        "reinitialized_parameters": reinitialized_params,
        "total_parameters": total_params,
        "pct_transferred": round(pct_transferred, 2),
        "transferred_layers_count": len(transferred_layers),
        "reinitialized_layers_count": len(reinitialized_layers),
        "architecture_changed": architecture_changed,
        "must_reset_optimizer": must_reset_optimizer,
        "transferred_layers": transferred_layers,
        "reinitialized_layers": reinitialized_layers,
        "summary": summary
    }


def _export_portable_state_dict(model: AffectiveANNModel) -> Dict[str, torch.Tensor]:
    """Return a standard float32 state_dict even if the live model is 4-bit/8-bit quantized."""
    lock = getattr(model, "_inference_lock", None)
    if lock is not None:
        lock.acquire()
    try:
        if not model.is_quantized:
            return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        exported: Dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            if k.endswith((".packed_weight", ".qweight", ".scales")):
                continue
            exported[k] = v.detach().cpu().clone()
        for name, mod in model.named_modules():
            if isinstance(mod, (_PackedLinear4bit, _PackedLinear8bit)):
                exported[f"{name}.weight"] = mod.unpack_weights(dtype=torch.float32).cpu()
                if mod.bias is not None:
                    exported[f"{name}.bias"] = mod.bias.detach().cpu().float()
        return exported
    finally:
        if lock is not None:
            lock.release()


def save_checkpoint(
    model: AffectiveANNModel,
    filepath: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: int = 0,
    training_loss: float = 0.0,
    validation_metrics: Optional[Dict[str, Any]] = None,
    extra_meta: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Saves a portable v3.0 checkpoint with complete training and architectural metadata.
    """
    val_meta = validation_metrics or {}
    ckpt = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "timestamp": time.time(),
        "epoch": epoch,
        "training_loss": round(float(training_loss), 5),
        "final_loss": round(float(training_loss), 5),  # backward compatibility
        "validation_metrics": val_meta,
        "model_architecture_configuration": model.get_architecture_config(),
        "parameter_count": model.get_parameter_counts(),
        "model_state_dict": _export_portable_state_dict(model),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "emotions": EMOTION_NAMES
    }
    if extra_meta:
        ckpt.update(extra_meta)

    dest_dir = os.path.dirname(os.path.abspath(filepath))
    if dest_dir:
        os.makedirs(dest_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".ckpt_", suffix=".tmp", dir=dest_dir or ".")
    os.close(fd)
    try:
        torch.save(ckpt, tmp_path)
        os.replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return ckpt


def load_checkpoint(
    model: AffectiveANNModel,
    filepath: str,
    device: Optional[torch.device] = None,
    weights_only: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Safely loads a checkpoint from file, executing migration if needed.
    Uses `weights_only=True` by default to prevent arbitrary pickle code execution;
    falls back only when explicitly allowed (`weights_only=False`).
    Returns (raw_checkpoint, migration_report).
    """
    if device is None:
        device = next(model.parameters()).device
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found at: {filepath}")

    try:
        raw_ckpt = torch.load(filepath, map_location=device, weights_only=True)
    except Exception:
        if weights_only:
            raise
        raw_ckpt = torch.load(filepath, map_location=device, weights_only=False)
    migration_report = migrate_checkpoint(model, raw_ckpt, device=device)
    return raw_ckpt, migration_report
