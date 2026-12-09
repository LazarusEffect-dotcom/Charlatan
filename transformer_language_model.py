"""Modern Decoder-Only Causal Transformer Language Model with Built-in LoRA.

Architecture highlights:
- Pre-RMSNorm residual blocks (eliminates vanishing/exploding gradient path)
- Rotary Position Embeddings (RoPE) with KV-cache offset support
- Grouped-Query / Multi-Head Causal Self-Attention via scaled_dot_product_attention
- SwiGLU Feed-Forward Network
- Built-in Parameter-Efficient Fine-Tuning (LoRALinear, enable_lora, merge_lora, save/load adapters)
- Native 8-receptor AffectiveConditioningBridge (zero-gated at init for clean pre-training)
- Sized for the 1-2 day Colab GPU sweet spot (~65.5M params default; also ~4.1M tiny, ~28.1M small, ~101.3M large)
"""
from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from bpe_tokenizer import BPETokenizer, EOS_ID, FORBIDDEN_GEN_IDS

CHECKPOINT_FORMAT = "trying_agi_transformer_lm_v1"
LORA_FORMAT = "trying_agi_transformer_lora_v1"


@dataclass
class TransformerConfig:
    """Configuration for the decoder-only causal Transformer language model."""

    vocab_size: int = 16384
    hidden_dim: int = 640
    num_layers: int = 12
    n_heads: int = 10
    n_kv_heads: int = 5
    intermediate_dim: int = 1728
    max_seq_len: int = 1024
    dropout: float = 0.1
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_weights: bool = True
    affect_dim: int = 8

    def validate(self) -> "TransformerConfig":
        """Validate architectural invariants and dimensions."""
        if self.vocab_size < 16 or self.hidden_dim < 16 or self.intermediate_dim < 16:
            raise ValueError("vocab_size, hidden_dim, and intermediate_dim must be >= 16")
        if self.num_layers < 1 or self.max_seq_len < 8:
            raise ValueError("num_layers must be >= 1 and max_seq_len must be >= 8")
        if self.n_heads < 1 or self.n_kv_heads < 1:
            raise ValueError("n_heads and n_kv_heads must be >= 1")
        if self.hidden_dim % self.n_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        head_dim = self.hidden_dim // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if self.affect_dim < 1:
            raise ValueError("affect_dim must be >= 1")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TransformerConfig":
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered).validate()

    def compute_parameter_count(self) -> Dict[str, int]:
        """Analytically compute parameter counts for this configuration."""
        head_dim = self.hidden_dim // self.n_heads
        kv_dim = self.n_kv_heads * head_dim

        embed_p = self.vocab_size * self.hidden_dim
        attn_p = (
            self.hidden_dim * self.hidden_dim
            + 2 * self.hidden_dim * kv_dim
            + self.hidden_dim * self.hidden_dim
        )
        mlp_p = 3 * self.hidden_dim * self.intermediate_dim
        norm_per_layer = 2 * self.hidden_dim
        blocks_p = self.num_layers * (attn_p + mlp_p + norm_per_layer)
        final_norm_p = self.hidden_dim
        affect_p = (
            (self.affect_dim * self.hidden_dim + self.hidden_dim)
            + (self.hidden_dim * self.hidden_dim + self.hidden_dim)
            + 1
        )
        out_p = 0 if self.tie_weights else (self.hidden_dim * self.vocab_size)
        total_p = embed_p + blocks_p + final_norm_p + affect_p + out_p
        return {
            "embedding_parameters": embed_p,
            "transformer_block_parameters": blocks_p,
            "affect_bridge_parameters": affect_p,
            "norm_parameters": final_norm_p,
            "output_parameters": out_p,
            "total_parameters": total_p,
        }

    @classmethod
    def config_tiny(
        cls, vocab_size: int = 4096, max_seq_len: int = 256
    ) -> "TransformerConfig":
        """Lightweight ~4M parameter preset for CPU/smoke testing."""
        return cls(
            vocab_size=vocab_size,
            hidden_dim=256,
            num_layers=4,
            n_heads=4,
            n_kv_heads=4,
            intermediate_dim=640,
            max_seq_len=max_seq_len,
            dropout=0.1,
            tie_weights=True,
        ).validate()

    @classmethod
    def config_small(
        cls, vocab_size: int = 8192, max_seq_len: int = 512
    ) -> "TransformerConfig":
        """~28.1M parameter compact GPU preset."""
        return cls(
            vocab_size=vocab_size,
            hidden_dim=512,
            num_layers=8,
            n_heads=8,
            n_kv_heads=4,
            intermediate_dim=1408,
            max_seq_len=max_seq_len,
            dropout=0.1,
            tie_weights=True,
        ).validate()

    @classmethod
    def config_sweet_spot(
        cls, vocab_size: int = 16384, max_seq_len: int = 1024
    ) -> "TransformerConfig":
        """Default ~65.5M parameter Colab 1-2 day sweet-spot preset."""
        return cls(
            vocab_size=vocab_size,
            hidden_dim=640,
            num_layers=12,
            n_heads=10,
            n_kv_heads=5,
            intermediate_dim=1728,
            max_seq_len=max_seq_len,
            dropout=0.1,
            tie_weights=True,
        ).validate()

    @classmethod
    def config_medium(
        cls, vocab_size: int = 16384, max_seq_len: int = 1024
    ) -> "TransformerConfig":
        """Alias for the ~65.5M parameter sweet-spot preset."""
        return cls.config_sweet_spot(vocab_size=vocab_size, max_seq_len=max_seq_len)

    @classmethod
    def config_large(
        cls, vocab_size: int = 16384, max_seq_len: int = 1024
    ) -> "TransformerConfig":
        """~101.3M parameter preset for multi-day Colab/L4 training."""
        return cls(
            vocab_size=vocab_size,
            hidden_dim=768,
            num_layers=14,
            n_heads=12,
            n_kv_heads=4,
            intermediate_dim=2048,
            max_seq_len=max_seq_len,
            dropout=0.1,
            tie_weights=True,
        ).validate()

    @classmethod
    def from_preset(
        cls,
        name: str,
        vocab_size: Optional[int] = None,
        max_seq_len: Optional[int] = None,
    ) -> "TransformerConfig":
        key = str(name).strip().lower()
        builders = {
            "tiny": cls.config_tiny,
            "small": cls.config_small,
            "sweet_spot": cls.config_sweet_spot,
            "medium": cls.config_medium,
            "large": cls.config_large,
        }
        if key not in builders:
            raise ValueError(f"Unknown Transformer preset {name!r}; choose from {list(builders)}")
        cfg = builders[key]()
        if vocab_size is not None:
            cfg.vocab_size = int(vocab_size)
        if max_seq_len is not None:
            cfg.max_seq_len = int(max_seq_len)
        return cfg.validate()


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        rms = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (rms * self.weight.float()).to(orig_dtype)


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Position Embeddings."""
    inv_freq = 1.0 / (
        float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]
    return torch.cos(angles), torch.sin(angles)


def _rotate_tensor(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return rotated


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query [B, H, S, D] and key [B, H_kv, S, D]."""
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    cos_b = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, S, D//2]
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    q_out = _rotate_tensor(q.float(), cos_b, sin_b).to(orig_q_dtype)
    k_out = _rotate_tensor(k.float(), cos_b, sin_b).to(orig_k_dtype)
    return q_out, k_out


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around a frozen nn.Linear layer."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be >= 1")
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, self.in_features), device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.rank), device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        dropped = self.lora_dropout(x)
        lora_a = self.lora_A.to(dtype=dropped.dtype)
        lora_b = self.lora_B.to(dtype=dropped.dtype)
        lora_out = F.linear(F.linear(dropped, lora_a), lora_b) * self.scaling
        return base_out + lora_out.to(dtype=base_out.dtype)

    def merge_to_linear(self) -> nn.Linear:
        """Fold LoRA delta into a standard nn.Linear module."""
        has_bias = self.base_layer.bias is not None
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=has_bias,
            device=self.base_layer.weight.device,
            dtype=self.base_layer.weight.dtype,
        )
        with torch.no_grad():
            delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
            merged.weight.copy_(
                (self.base_layer.weight.float() + delta).to(self.base_layer.weight.dtype)
            )
            if has_bias and self.base_layer.bias is not None:
                merged.bias.copy_(self.base_layer.bias)
        return merged


class CausalSelfAttention(nn.Module):
    """Multi-head / grouped-query causal self-attention with RoPE and KV-cache."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = config.hidden_dim // config.n_heads
        self.attn_dropout = float(config.dropout)

        self.q_proj = nn.Linear(config.hidden_dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present_kv = (k, v) if use_cache else None

        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn = k
            v_attn = v

        dropout_p = self.attn_dropout if self.training else 0.0
        if past_kv is None and seq_len > 1:
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=None, dropout_p=dropout_p, is_causal=True
            )
        elif past_kv is not None and seq_len > 1:
            total_len = k_attn.size(2)
            past_len = total_len - seq_len
            causal_mask = torch.tril(
                torch.ones((seq_len, total_len), dtype=torch.bool, device=x.device),
                diagonal=past_len,
            )
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=causal_mask, dropout_p=dropout_p, is_causal=False
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=None, dropout_p=dropout_p, is_causal=False
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(attn_out), present_kv


class SwiGLUFeedForward(nn.Module):
    """SwiGLU gated feed-forward network."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_dim, config.intermediate_dim, bias=False)
        self.up_proj = nn.Linear(config.hidden_dim, config.intermediate_dim, bias=False)
        self.down_proj = nn.Linear(config.intermediate_dim, config.hidden_dim, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(hidden))


class TransformerBlock(nn.Module):
    """Single Pre-RMSNorm decoder block with residual skip connections."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.mlp_norm = RMSNorm(config.hidden_dim, eps=config.rms_norm_eps)
        self.mlp = SwiGLUFeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, present_kv = self.attn(
            self.attn_norm(x), cos, sin, past_kv=past_kv, use_cache=use_cache
        )
        x = x + self.resid_dropout(attn_out)
        x = x + self.mlp(self.mlp_norm(x))
        return x, present_kv


class AffectiveConditioningBridge(nn.Module):
    """Maps 8-receptor affective vector into residual stream steering shift.

    Zero-gated at initialization (`affect_gate = 0`) so unconditioned pre-training
    is unaffected until affective fine-tuning / LoRA conditioning activates it.
    """

    def __init__(self, affect_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(affect_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.affect_gate = nn.Parameter(torch.zeros(1))

    def forward(self, h_affect: torch.Tensor) -> torch.Tensor:
        return self.proj(h_affect) * self.affect_gate


class TransformerLanguageModel(nn.Module):
    """Causal Decoder-Only Transformer with built-in LoRA and affective steering."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config.validate()
        c = self.config

        self.token_embedding = nn.Embedding(c.vocab_size, c.hidden_dim, padding_idx=0)
        self.emb_dropout = nn.Dropout(c.dropout)
        self.layers = nn.ModuleList([TransformerBlock(c) for _ in range(c.num_layers)])
        self.affect_bridge = AffectiveConditioningBridge(c.affect_dim, c.hidden_dim)
        self.final_norm = RMSNorm(c.hidden_dim, eps=c.rms_norm_eps)
        self.lm_head = nn.Linear(c.hidden_dim, c.vocab_size, bias=False)
        if c.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        head_dim = c.hidden_dim // c.n_heads
        cos, sin = precompute_rope_freqs(head_dim, c.max_seq_len, theta=c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.lora_config: Optional[Dict[str, Any]] = None
        self.gradient_checkpointing: bool = False
        self._init_weights()

    def gradient_checkpointing_enable(self) -> None:
        """Enable activation checkpointing over Transformer blocks to reduce VRAM."""
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        """Disable activation checkpointing."""
        self.gradient_checkpointing = False

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2 * self.config.num_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].fill_(0)
            elif isinstance(module, nn.Linear):
                if name.endswith(("o_proj", "down_proj")):
                    nn.init.normal_(module.weight, mean=0.0, std=resid_std)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _get_device(self) -> torch.device:
        for p in self.parameters():
            return p.device
        return torch.device("cpu")

    def _get_rope_slice(
        self, start_pos: int, seq_len: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        needed = start_pos + seq_len
        if needed > self.rope_cos.size(0):
            head_dim = self.config.hidden_dim // self.config.n_heads
            cos, sin = precompute_rope_freqs(head_dim, needed, theta=self.config.rope_theta)
            self.rope_cos = cos.to(device=device)
            self.rope_sin = sin.to(device=device)
        return (
            self.rope_cos[start_pos:needed].to(device=device),
            self.rope_sin[start_pos:needed].to(device=device),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        h_affect: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        x = self.emb_dropout(self.token_embedding(input_ids))

        if h_affect is not None:
            aff = h_affect.to(device=x.device, dtype=self.affect_bridge.affect_gate.dtype)
            if aff.ndim == 1:
                aff = aff.unsqueeze(0)
            steer = self.affect_bridge(aff).to(dtype=x.dtype)
            x = x + steer.unsqueeze(1)

        start_pos = 0
        if past_key_values is not None and len(past_key_values) > 0 and past_key_values[0] is not None:
            start_pos = past_key_values[0][0].size(2)

        cos, sin = self._get_rope_slice(start_pos, input_ids.size(1), x.device)

        use_ckpt = self.gradient_checkpointing and self.training and not use_cache
        if use_ckpt and not x.requires_grad:
            x = x.detach().requires_grad_(True)

        present_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.layers):
            if use_ckpt:
                x, layer_present = grad_checkpoint(
                    block, x, cos, sin, None, False, use_reentrant=False
                )
            else:
                layer_past = past_key_values[idx] if past_key_values is not None else None
                x, layer_present = block(x, cos, sin, past_kv=layer_past, use_cache=use_cache)
            if use_cache and layer_present is not None:
                present_kvs.append(layer_present)

        logits = self.lm_head(self.final_norm(x))
        return logits, (present_kvs if use_cache else None)

    # ------------------------------------------------------------------
    # Built-in LoRA Fine-Tuning API
    # ------------------------------------------------------------------

    def enable_lora(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        target_modules: Sequence[str] = (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        train_affect_bridge: bool = True,
    ) -> Dict[str, Any]:
        """Freeze base weights and inject trainable LoRA adapters into target linear layers."""
        if self.lora_config is not None:
            raise RuntimeError("LoRA is already enabled. Call merge_lora() before re-enabling.")

        for p in self.parameters():
            p.requires_grad_(False)

        target_set = set(target_modules)
        wrapped_count = 0
        for block in self.layers:
            for container in (block.attn, block.mlp):
                for attr_name in list(vars(container).get("_modules", {}).keys()):
                    if attr_name not in target_set:
                        continue
                    child = getattr(container, attr_name)
                    if isinstance(child, nn.Linear):
                        setattr(
                            container,
                            attr_name,
                            LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout),
                        )
                        wrapped_count += 1

        if wrapped_count == 0:
            raise ValueError(f"No matching nn.Linear modules found for target_modules={target_modules}")

        if train_affect_bridge:
            for p in self.affect_bridge.parameters():
                p.requires_grad_(True)

        self.lora_config = {
            "rank": int(rank),
            "alpha": float(alpha),
            "dropout": float(dropout),
            "target_modules": list(target_modules),
            "train_affect_bridge": bool(train_affect_bridge),
            "wrapped_layers": wrapped_count,
        }
        return self.get_parameter_counts()

    def merge_lora(self) -> Dict[str, Any]:
        """Merge active LoRA adapters into base weights and restore standard nn.Linear layers."""
        if self.lora_config is None:
            return self.get_parameter_counts()

        for block in self.layers:
            for container in (block.attn, block.mlp):
                for attr_name in list(vars(container).get("_modules", {}).keys()):
                    child = getattr(container, attr_name)
                    if isinstance(child, LoRALinear):
                        setattr(container, attr_name, child.merge_to_linear())

        self.lora_config = None
        for p in self.parameters():
            p.requires_grad_(True)
        return self.get_parameter_counts()

    def get_lora_state_dict(self) -> Dict[str, torch.Tensor]:
        """Extract only LoRA adapter tensors (and affect_bridge if trainable)."""
        sd: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if ".lora_A" in k or ".lora_B" in k or k.startswith("affect_bridge."):
                sd[k] = v.detach().cpu().clone()
        return sd

    def save_lora_adapters(
        self, path: Union[str, Path], extra: Optional[Dict[str, Any]] = None
    ) -> Path:
        """Save lightweight LoRA adapter weights and config atomically."""
        if self.lora_config is None:
            raise RuntimeError("Cannot save LoRA adapters when LoRA is not enabled.")
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "format": LORA_FORMAT,
            "lora_config": dict(self.lora_config),
            "base_config": self.config.to_dict(),
            "adapters": self.get_lora_state_dict(),
        }
        if extra:
            payload.update(extra)
        tmp = dest.with_name(dest.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, dest)
        return dest

    def load_lora_adapters(
        self, path: Union[str, Path], device: Optional[Union[str, torch.device]] = None
    ) -> Dict[str, Any]:
        """Load LoRA adapters from disk, enabling LoRA from saved config if needed."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"LoRA adapter file not found: {src}")
        payload = torch.load(src, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("format") != LORA_FORMAT:
            raise ValueError(f"Unsupported LoRA adapter format in {src}")

        lcfg = payload["lora_config"]
        if self.lora_config is None:
            self.enable_lora(
                rank=int(lcfg["rank"]),
                alpha=float(lcfg["alpha"]),
                dropout=float(lcfg.get("dropout", 0.05)),
                target_modules=lcfg["target_modules"],
                train_affect_bridge=bool(lcfg.get("train_affect_bridge", True)),
            )

        target_dev = torch.device(device) if device is not None else self._get_device()
        self.to(target_dev)
        adapters = {
            k: v.to(device=target_dev) for k, v in payload["adapters"].items()
        }
        missing, unexpected = self.load_state_dict(adapters, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected LoRA keys: {unexpected}")
        expected_lora = {
            k
            for k in self.state_dict().keys()
            if ".lora_A" in k or ".lora_B" in k or k.startswith("affect_bridge.")
        }
        missing_lora = expected_lora.intersection(missing)
        if missing_lora:
            raise ValueError(f"Missing LoRA keys in adapter file: {sorted(missing_lora)}")
        return lcfg

    # ------------------------------------------------------------------
    # Parameter Introspection & Checkpoints
    # ------------------------------------------------------------------

    def get_parameter_counts(self) -> Dict[str, Any]:
        """Return exact parameter counts, LoRA status, and memory estimates."""
        c = self.config
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        lora_params = sum(
            p.numel()
            for n, p in self.named_parameters()
            if ".lora_A" in n or ".lora_B" in n
        )
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "frozen_parameters": frozen,
            "lora_parameters": lora_params,
            "trainable_percent": round((trainable / max(1, total)) * 100.0, 2),
            "vocab_size": c.vocab_size,
            "hidden_dim": c.hidden_dim,
            "dimensions": c.hidden_dim,
            "intermediate_dim": c.intermediate_dim,
            "num_layers": c.num_layers,
            "n_heads": c.n_heads,
            "n_kv_heads": c.n_kv_heads,
            "max_seq_len": c.max_seq_len,
            "is_lora_enabled": self.lora_config is not None,
            "lora_config": dict(self.lora_config) if self.lora_config else None,
            "memory_fp32_mb": round((total * 4) / (1024 ** 2), 2),
            "memory_fp16_mb": round((total * 2) / (1024 ** 2), 2),
        }

    def save_checkpoint(
        self,
        path: Union[str, Path],
        tokenizer_file: str = "tokenizer.json",
        extra: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Atomically save a standalone Transformer checkpoint."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "format": CHECKPOINT_FORMAT,
            "model": self.state_dict(),
            "config": self.config.to_dict(),
            "tokenizer_file": tokenizer_file,
            "lora_config": dict(self.lora_config) if self.lora_config else None,
            "parameter_counts": self.get_parameter_counts(),
        }
        if extra:
            payload.update(extra)
        tmp = dest.with_name(dest.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, dest)
        return dest

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        device: Union[str, torch.device] = "cpu",
        lora_path: Optional[Union[str, Path]] = None,
    ) -> Tuple["TransformerLanguageModel", Optional[BPETokenizer], Dict[str, Any]]:
        """Load a Transformer checkpoint (and optional LoRA adapter file)."""
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or ck.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(
                f"Unsupported checkpoint format {ck.get('format') if isinstance(ck, dict) else type(ck)}"
            )

        cfg = TransformerConfig.from_dict(ck["config"])
        model = cls(cfg)
        if ck.get("lora_config"):
            lcfg = ck["lora_config"]
            model.enable_lora(
                rank=int(lcfg["rank"]),
                alpha=float(lcfg["alpha"]),
                dropout=float(lcfg.get("dropout", 0.05)),
                target_modules=lcfg["target_modules"],
                train_affect_bridge=bool(lcfg.get("train_affect_bridge", True)),
            )
        model.load_state_dict(ck["model"], strict=True)
        model = model.to(device)

        if lora_path is not None:
            model.load_lora_adapters(lora_path, device=device)

        tokenizer: Optional[BPETokenizer] = None
        tok_name = ck.get("tokenizer_file") or "tokenizer.json"
        tok_candidate = ckpt_path.parent / tok_name
        if not tok_candidate.exists() and lora_path is not None:
            alt = Path(lora_path).parent / tok_name
            if alt.exists():
                tok_candidate = alt
        if tok_candidate.exists():
            tokenizer = BPETokenizer.from_file(tok_candidate)

        model.eval()
        return model, tokenizer, ck

    # ------------------------------------------------------------------
    # Autoregressive KV-Cached Generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        eos_id: int = EOS_ID,
        max_new_tokens: int = 120,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.92,
        repetition_penalty: float = 1.08,
        repetition_window: int = 64,
        no_repeat_penalty_ids: Optional[Set[int]] = None,
        h_affect: Optional[torch.Tensor] = None,
    ) -> List[int]:
        """Generate token IDs using KV-cached autoregressive decoding."""
        self.eval()
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Generation expects input_ids shaped [1, sequence_length]")

        device = self._get_device()
        max_prompt = max(1, self.config.max_seq_len - 1)
        if input_ids.size(1) > max_prompt:
            input_ids = input_ids[:, -max_prompt:]
        input_ids = input_ids.to(device)

        logits, past_kv = self(input_ids, use_cache=True, h_affect=h_affect)
        generated: List[int] = []
        exempt = set(no_repeat_penalty_ids) if no_repeat_penalty_ids else set()
        total_len = input_ids.size(1)

        for _ in range(max_new_tokens):
            if total_len >= self.config.max_seq_len:
                break

            scores = logits[:, -1, :].float().squeeze(0)

            if repetition_penalty > 1.0 and generated:
                window_ids = set(generated[-repetition_window:]) - exempt
                for tid in window_ids:
                    if 0 <= tid < scores.numel():
                        if scores[tid] > 0:
                            scores[tid] /= repetition_penalty
                        else:
                            scores[tid] *= repetition_penalty

            scores = scores / max(0.1, float(temperature))

            for forbidden_id in FORBIDDEN_GEN_IDS:
                if forbidden_id < scores.numel():
                    scores[forbidden_id] = -float("inf")

            if 0 < top_k < scores.numel():
                cutoff = torch.topk(scores, top_k).values[-1]
                scores[scores < cutoff] = -float("inf")

            probs = torch.softmax(scores, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_probs, sorted_ids = torch.sort(probs, descending=True)
                cumulative = sorted_probs.cumsum(0)
                remove = (cumulative - sorted_probs) >= top_p
                sorted_probs[remove] = 0.0
                probs = torch.zeros_like(probs).scatter(0, sorted_ids, sorted_probs)
                probs = probs / probs.sum().clamp_min(1e-12)

            if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
                probs = torch.softmax(
                    torch.nan_to_num(scores, nan=-1e9, neginf=-1e9, posinf=1e4), dim=-1
                )

            next_id = torch.multinomial(probs, 1)
            token = int(next_id.item())
            if token == eos_id:
                break
            generated.append(token)
            total_len += 1
            if total_len >= self.config.max_seq_len:
                break
            logits, past_kv = self(
                next_id.view(1, 1),
                past_key_values=past_kv,
                use_cache=True,
                h_affect=h_affect,
            )

        return generated
