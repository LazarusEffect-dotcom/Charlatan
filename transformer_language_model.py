"""Modern Decoder-Only Causal Transformer Language Model with Built-in LoRA.

Architecture highlights:
- Pre-RMSNorm residual blocks (eliminates vanishing/exploding gradient path)
- Rotary Position Embeddings (RoPE) with KV-cache offset support
- Grouped-Query / Multi-Head Causal Self-Attention via scaled_dot_product_attention
- SwiGLU Feed-Forward Network
- Built-in Parameter-Efficient Fine-Tuning (LoRALinear, enable_lora, merge_lora, save/load adapters)
- Native 8-receptor AffectiveConditioningBridge (zero-gated at init for clean pre-training)
- Sized for the 1-2 day Colab GPU sweet spot (~65.9M params default; also ~4.2M tiny, ~28.3M small, ~101.9M large)
"""
from __future__ import annotations

import math
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from bpe_tokenizer import BPETokenizer, EOS_ID, FORBIDDEN_GEN_IDS, PAD_ID

CHECKPOINT_FORMAT = "trying_agi_transformer_lm_v1"
LORA_FORMAT = "trying_agi_transformer_lora_v1"
BRIDGE_LAYOUT_VERSION = 2

_ALLOWED_BRIDGE_UPGRADE_KEYS = frozenset(
    {
        "affect_bridge.scale_proj.weight",
        "affect_bridge.scale_proj.bias",
        "affect_bridge.layer_weights",
    }
)


def _normalize_primitive_key(key: Any, _path: str) -> Any:
    """Preserve supported primitive dictionary keys (including integer optimizer keys) as exact builtins."""
    if key is None:
        return None
    if isinstance(key, bool):
        return bool(key)
    if isinstance(key, int):
        return int(key)
    if isinstance(key, float):
        return float(key)
    if isinstance(key, str):
        return str(key)
    if isinstance(key, bytes):
        return bytes(key)
    if isinstance(key, Path):
        return str(key)
    raise TypeError(f"Unsupported dict key type {type(key).__name__} at {_path!r}")


def _normalize_restricted_metadata(value: Any, _path: str = "extra") -> Any:
    """Recursively normalize metadata to exact builtins/Tensors safe for `weights_only=True`."""
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, bytes):
        return bytes(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, dict):
        return {
            _normalize_primitive_key(k, f"{_path}.<key>"): _normalize_restricted_metadata(v, f"{_path}.{k}")
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_restricted_metadata(v, f"{_path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, set):
        return [_normalize_restricted_metadata(v, f"{_path}[]") for v in value]
    raise TypeError(
        f"Unsupported metadata type {type(value).__name__} at {_path!r}; "
        "checkpoints must contain only primitive, Path, container, or Tensor values "
        "for restricted weights_only=True loading."
    )


def _load_restricted_torch_artifact(src: Path, kind: str) -> Any:
    """Load an artifact strictly with `weights_only=True`, guiding legacy trusted conversion on error."""
    try:
        return torch.load(src, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"Restricted weights_only=True load failed for {kind} {src}: {exc}. "
            "If this is a pre-upgrade trusted artifact containing legacy pickled metadata "
            "(such as pathlib.Path), run `convert_legacy_transformer_artifact(src, dst)` "
            "offline ONLY on trusted files."
        ) from exc


def convert_legacy_transformer_artifact(
    src_path: Union[str, Path], dst_path: Union[str, Path]
) -> Path:
    """Explicit offline migration converting a legacy pickle artifact to `weights_only=True` format."""
    src = Path(src_path)
    if not src.exists():
        raise FileNotFoundError(f"Artifact not found: {src}")
    raw = torch.load(src, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict) or raw.get("format") not in (CHECKPOINT_FORMAT, LORA_FORMAT):
        raise ValueError(f"Unsupported legacy artifact format in {src}")
    cleaned = _normalize_restricted_metadata(raw, _path="artifact")
    dest = Path(dst_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".migrated_", suffix=".tmp", dir=str(dest.parent))
    os.close(fd)
    try:
        torch.save(cleaned, tmp_name)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
        raise
    return dest


def _detect_sdpa_gqa_support() -> bool:
    """Probe whether PyTorch's scaled_dot_product_attention supports native `enable_gqa`."""
    try:
        q = torch.zeros((1, 2, 1, 2), dtype=torch.float32)
        k = torch.zeros((1, 1, 1, 2), dtype=torch.float32)
        v = torch.zeros((1, 1, 1, 2), dtype=torch.float32)
        F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_SUPPORTS_GQA = _detect_sdpa_gqa_support()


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
            + (self.hidden_dim * self.hidden_dim + self.hidden_dim)
            + self.num_layers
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
        """Lightweight ~4.2M parameter preset for CPU/smoke testing."""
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
        """~28.3M parameter compact GPU preset."""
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
        """Default ~65.9M parameter Colab 1-2 day sweet-spot preset."""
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
        """Alias for the ~65.9M parameter sweet-spot preset."""
        return cls.config_sweet_spot(vocab_size=vocab_size, max_seq_len=max_seq_len)

    @classmethod
    def config_large(
        cls, vocab_size: int = 16384, max_seq_len: int = 1024
    ) -> "TransformerConfig":
        """~101.9M parameter preset for multi-day Colab/L4 training."""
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
    if cos.ndim == 2:
        cos_b = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, S, D//2]
        sin_b = sin.unsqueeze(0).unsqueeze(0)
    elif cos.ndim == 3:
        cos_b = cos.unsqueeze(1)  # [B, 1, S, D//2]
        sin_b = sin.unsqueeze(1)
    else:
        raise ValueError(f"Unsupported RoPE cos/sin ndim={cos.ndim}; expected 2 or 3")
    q_out = _rotate_tensor(q.float(), cos_b, sin_b).to(orig_q_dtype)
    k_out = _rotate_tensor(k.float(), cos_b, sin_b).to(orig_k_dtype)
    return q_out, k_out


def _validate_lora_hyperparams(
    rank: Any, alpha: Any, dropout: Any
) -> Tuple[int, float, float]:
    """Validate LoRA rank, alpha, and dropout strictly before mutating model state."""
    if isinstance(rank, bool):
        raise ValueError(f"LoRA rank must be an integer >= 1, got {rank!r}")
    try:
        r_int = int(rank)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"LoRA rank must be an integer >= 1, got {rank!r}") from exc
    if r_int < 1:
        raise ValueError(f"LoRA rank must be >= 1, got {r_int}")

    if isinstance(alpha, bool):
        raise ValueError(f"LoRA alpha must be a finite number, got {alpha!r}")
    try:
        a_float = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"LoRA alpha must be a finite number, got {alpha!r}") from exc
    if not math.isfinite(a_float):
        raise ValueError(f"LoRA alpha must be finite, got {alpha!r}")

    if isinstance(dropout, bool):
        raise ValueError(f"LoRA dropout must be a finite float in [0.0, 1.0], got {dropout!r}")
    try:
        d_float = float(dropout)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"LoRA dropout must be a finite float in [0.0, 1.0], got {dropout!r}") from exc
    if not math.isfinite(d_float) or not (0.0 <= d_float <= 1.0):
        raise ValueError(f"LoRA dropout must be finite and in [0.0, 1.0], got {dropout!r}")

    return r_int, a_float, d_float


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
        r_int, a_float, d_float = _validate_lora_hyperparams(rank, alpha, dropout)
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = r_int
        self.alpha = a_float
        self.scaling = self.alpha / self.rank
        self.lora_dropout = nn.Dropout(d_float) if d_float > 0.0 else nn.Identity()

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


class StaticKVCache:
    """Pre-allocated per-layer KV cache avoiding O(T^2) tensor concatenations during decoding."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.seq_len = 0
        self.k_cache: List[torch.Tensor] = [
            torch.empty((batch_size, n_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.v_cache: List[torch.Tensor] = [
            torch.empty((batch_size, n_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]

    def update(
        self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = k_new.size(2)
        end = self.seq_len + n
        if end > self.max_seq_len:
            raise ValueError(
                f"StaticKVCache overflow: tried to write position {end} > max_seq_len={self.max_seq_len}"
            )
        k_buf = self.k_cache[layer_idx]
        v_buf = self.v_cache[layer_idx]
        k_buf[:, :, self.seq_len : end, :] = k_new.to(dtype=k_buf.dtype)
        v_buf[:, :, self.seq_len : end, :] = v_new.to(dtype=v_buf.dtype)
        return k_buf[:, :, :end, :], v_buf[:, :, :end, :]

    def advance(self, n: int) -> None:
        self.seq_len += n


class CausalSelfAttention(nn.Module):
    """Multi-head / grouped-query causal self-attention with RoPE, attention_mask, and KV-cache."""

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
        attn_mask: Optional[torch.Tensor] = None,
        zero_attn_rows: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        kv_cache: Optional[StaticKVCache] = None,
        layer_idx: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        has_past = False
        if kv_cache is not None:
            has_past = kv_cache.seq_len > 0
            k, v = kv_cache.update(layer_idx, k, v)
            present_kv = None
        else:
            if past_kv is not None:
                has_past = True
                past_k, past_v = past_kv
                k = torch.cat([past_k, k], dim=2)
                v = torch.cat([past_v, v], dim=2)
            present_kv = (k, v) if use_cache else None

        if k.dtype != q.dtype:
            k = k.to(dtype=q.dtype)
            v = v.to(dtype=q.dtype)

        use_native_gqa = _SDPA_SUPPORTS_GQA and (self.n_rep > 1)
        if self.n_rep > 1 and not use_native_gqa:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn = k
            v_attn = v

        dropout_p = self.attn_dropout if self.training else 0.0

        def _sdpa(
            q_t: torch.Tensor,
            k_t: torch.Tensor,
            v_t: torch.Tensor,
            mask_t: Optional[torch.Tensor],
            is_causal_flag: bool,
        ) -> torch.Tensor:
            if use_native_gqa:
                try:
                    return F.scaled_dot_product_attention(
                        q_t,
                        k_t,
                        v_t,
                        attn_mask=mask_t,
                        is_causal=is_causal_flag,
                        dropout_p=dropout_p,
                        enable_gqa=True,
                    )
                except (RuntimeError, TypeError):
                    k_rep = k_t.repeat_interleave(self.n_rep, dim=1)
                    v_rep = v_t.repeat_interleave(self.n_rep, dim=1)
                    return F.scaled_dot_product_attention(
                        q_t,
                        k_rep,
                        v_rep,
                        attn_mask=mask_t,
                        is_causal=is_causal_flag,
                        dropout_p=dropout_p,
                    )
            return F.scaled_dot_product_attention(
                q_t,
                k_t,
                v_t,
                attn_mask=mask_t,
                is_causal=is_causal_flag,
                dropout_p=dropout_p,
            )

        if attn_mask is not None:
            attn_out = _sdpa(q, k_attn, v_attn, attn_mask, False)
            if zero_attn_rows is not None:
                attn_out = attn_out.masked_fill(zero_attn_rows, 0.0)
        elif not has_past and seq_len > 1:
            attn_out = _sdpa(q, k_attn, v_attn, None, True)
        elif has_past and seq_len > 1:
            total_len = k_attn.size(2)
            past_len = total_len - seq_len
            causal_mask = torch.tril(
                torch.ones((seq_len, total_len), dtype=torch.bool, device=x.device),
                diagonal=past_len,
            )
            attn_out = _sdpa(q, k_attn, v_attn, causal_mask, False)
        else:
            attn_out = _sdpa(q, k_attn, v_attn, None, False)

        attn_out = (
            attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        )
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
    """Single Pre-RMSNorm decoder block with AdaLN-Zero affective modulation and residual skips."""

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
        attn_mask: Optional[torch.Tensor] = None,
        zero_attn_rows: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        kv_cache: Optional[StaticKVCache] = None,
        layer_idx: int = 0,
        affect_shift: Optional[torch.Tensor] = None,
        affect_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        normed_attn = self.attn_norm(x)
        if affect_shift is not None and affect_scale is not None:
            normed_attn = normed_attn * (1.0 + affect_scale) + affect_shift
        attn_out, present_kv = self.attn(
            normed_attn,
            cos,
            sin,
            attn_mask=attn_mask,
            zero_attn_rows=zero_attn_rows,
            past_kv=past_kv,
            use_cache=use_cache,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
        )
        x = x + self.resid_dropout(attn_out)

        normed_mlp = self.mlp_norm(x)
        if affect_shift is not None and affect_scale is not None:
            normed_mlp = normed_mlp * (1.0 + affect_scale) + affect_shift
        x = x + self.mlp(normed_mlp)
        return x, present_kv


class AffectiveConditioningBridge(nn.Module):
    """Maps 8-receptor affective vector into multi-layer AdaLN-Zero scale/shift modulation.

    Zero-gated at initialization (`affect_gate = 0`) so unconditioned pre-training
    is unaffected until affective fine-tuning / LoRA conditioning activates it.
    Modulates normalized activations inside every Transformer block rather than
    injecting a single Layer-0 bias that RMSNorm would dilute.
    """

    def __init__(self, affect_dim: int, hidden_dim: int, num_layers: int = 12) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(affect_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.scale_proj = nn.Linear(hidden_dim, hidden_dim)
        self.layer_weights = nn.Parameter(
            torch.full((max(1, int(num_layers)),), 1.0 / math.sqrt(max(1, int(num_layers))))
        )
        self.affect_gate = nn.Parameter(torch.zeros(1))

    def forward(self, h_affect: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        base = self.proj(h_affect)
        gate = self.affect_gate
        shift = base * gate
        scale = self.scale_proj(base) * gate
        return shift, scale


class TransformerLanguageModel(nn.Module):
    """Causal Decoder-Only Transformer with built-in LoRA and affective steering."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config.validate()
        c = self.config

        self.token_embedding = nn.Embedding(c.vocab_size, c.hidden_dim, padding_idx=0)
        self.emb_dropout = nn.Dropout(c.dropout)
        self.layers = nn.ModuleList([TransformerBlock(c) for _ in range(c.num_layers)])
        self.affect_bridge = AffectiveConditioningBridge(
            c.affect_dim, c.hidden_dim, num_layers=c.num_layers
        )
        self.final_norm = RMSNorm(c.hidden_dim, eps=c.rms_norm_eps)
        self.lm_head = nn.Linear(c.hidden_dim, c.vocab_size, bias=False)
        if c.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        head_dim = c.hidden_dim // c.n_heads
        cos, sin = precompute_rope_freqs(head_dim, c.max_seq_len, theta=c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.lora_config: Optional[Dict[str, Any]] = None
        self._base_affect_bridge_state: Optional[Dict[str, torch.Tensor]] = None
        self.gradient_checkpointing: bool = False
        self._init_weights()

    def _reset_legacy_bridge_upgrade_params(self) -> None:
        """Deterministically initialize v2 bridge params when migrating legacy v1 artifacts."""
        with torch.no_grad():
            self.affect_bridge.scale_proj.weight.zero_()
            self.affect_bridge.scale_proj.bias.zero_()
            self.affect_bridge.layer_weights.fill_(
                1.0 / math.sqrt(max(1, int(self.config.num_layers)))
            )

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
                if self.config.tie_weights and module is self.lm_head:
                    continue
                if name.endswith(("o_proj", "down_proj")):
                    nn.init.normal_(module.weight, mean=0.0, std=resid_std)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        if self.token_embedding.padding_idx is not None:
            with torch.no_grad():
                self.token_embedding.weight[self.token_embedding.padding_idx].fill_(0)

    def _get_device(self) -> torch.device:
        for p in self.parameters():
            return p.device
        return torch.device("cpu")

    def _ensure_rope_capacity(self, needed: int, device: torch.device) -> None:
        if needed > self.rope_cos.size(0):
            head_dim = self.config.hidden_dim // self.config.n_heads
            cos, sin = precompute_rope_freqs(head_dim, needed, theta=self.config.rope_theta)
            self.rope_cos = cos.to(device=device)
            self.rope_sin = sin.to(device=device)
        elif self.rope_cos.device != device:
            self.rope_cos = self.rope_cos.to(device=device)
            self.rope_sin = self.rope_sin.to(device=device)

    def _get_rope_slice(
        self, start_pos: int, seq_len: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        needed = start_pos + seq_len
        self._ensure_rope_capacity(needed, device)
        return self.rope_cos[start_pos:needed], self.rope_sin[start_pos:needed]

    def _get_rope_for_positions(
        self, position_ids: torch.Tensor, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = position_ids.to(device=device, dtype=torch.long).clamp_min(0)
        needed = int(pos.max().item()) + 1 if pos.numel() > 0 else 1
        self._ensure_rope_capacity(needed, device)
        return self.rope_cos[pos], self.rope_sin[pos]

    @staticmethod
    def _build_sdpa_mask_with_empty_rows(
        attention_mask: Optional[torch.Tensor],
        seq_len: int,
        past_len: int,
        device: torch.device,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Build a strictly causal 4D SDPA mask plus a boolean mask of all-excluded query rows."""
        if attention_mask is None:
            return None, None
        total_len = past_len + seq_len
        causal = torch.tril(
            torch.ones((seq_len, total_len), dtype=torch.bool, device=device),
            diagonal=past_len,
        ).unsqueeze(0).unsqueeze(0)  # [1, 1, S, K]

        if attention_mask.ndim == 4:
            if attention_mask.size(-2) != seq_len or attention_mask.size(-1) != total_len:
                raise ValueError(
                    f"4D attention_mask spatial shape {tuple(attention_mask.shape[-2:])} "
                    f"must match (seq_len={seq_len}, total_len={total_len})"
                )
            combined = attention_mask.to(device=device, dtype=torch.bool) & causal
        elif attention_mask.ndim == 3:
            if attention_mask.size(-2) != seq_len or attention_mask.size(-1) != total_len:
                raise ValueError(
                    f"3D attention_mask spatial shape {tuple(attention_mask.shape[-2:])} "
                    f"must match (seq_len={seq_len}, total_len={total_len})"
                )
            combined = attention_mask.unsqueeze(1).to(device=device, dtype=torch.bool) & causal
        elif attention_mask.ndim == 2:
            if attention_mask.size(1) < total_len:
                raise ValueError(
                    f"2D attention_mask width ({attention_mask.size(1)}) is smaller than "
                    f"required total_len ({total_len} = past_len {past_len} + seq_len {seq_len})"
                )
            key_valid = attention_mask[:, :total_len].to(device=device, dtype=torch.bool)
            combined = causal & key_valid.unsqueeze(1).unsqueeze(2)
        else:
            raise ValueError(f"Unsupported attention_mask ndim={attention_mask.ndim}; expected 2, 3, or 4")

        # Keep softmax finite via a temporary placeholder key while returning all_masked
        # so CausalSelfAttention zeroes out those query rows before o_proj.
        all_masked = ~combined.any(dim=-1, keepdim=True)  # [B, 1 or H, S, 1]
        if all_masked.any():
            eye_fallback = torch.zeros_like(combined)
            eye_fallback[..., 0] = True
            combined = torch.where(all_masked, eye_fallback, combined)
            return combined, all_masked
        return combined, None

    @staticmethod
    def _build_sdpa_mask(
        attention_mask: Optional[torch.Tensor],
        seq_len: int,
        past_len: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Convert a 2D [B, total_len] padding mask or 3D/4D boolean mask into a strictly causal 4D SDPA mask."""
        mask, _ = TransformerLanguageModel._build_sdpa_mask_with_empty_rows(
            attention_mask, seq_len=seq_len, past_len=past_len, device=device
        )
        return mask

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        h_affect: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[StaticKVCache] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        x = self.emb_dropout(self.token_embedding(input_ids))

        base_shift: Optional[torch.Tensor] = None
        base_scale: Optional[torch.Tensor] = None
        if h_affect is not None:
            aff = h_affect.to(device=x.device, dtype=self.affect_bridge.affect_gate.dtype)
            if aff.ndim == 1:
                aff = aff.unsqueeze(0)
            shift, scale = self.affect_bridge(aff)
            base_shift = shift.to(dtype=x.dtype).unsqueeze(1)
            base_scale = scale.to(dtype=x.dtype).unsqueeze(1)

        start_pos = 0
        if kv_cache is not None:
            start_pos = kv_cache.seq_len
        elif past_key_values is not None and len(past_key_values) > 0 and past_key_values[0] is not None:
            start_pos = past_key_values[0][0].size(2)

        seq_len = input_ids.size(1)
        sdpa_mask, zero_attn_rows = self._build_sdpa_mask_with_empty_rows(
            attention_mask, seq_len=seq_len, past_len=start_pos, device=x.device
        )

        if position_ids is not None:
            cos, sin = self._get_rope_for_positions(position_ids, x.device)
        elif attention_mask is not None and attention_mask.ndim == 2:
            total_len = start_pos + seq_len
            mask_bool = attention_mask[:, :total_len].to(device=x.device, dtype=torch.bool)
            if not bool(mask_bool.all().item()):
                pos_all = (mask_bool.long().cumsum(dim=1) - 1).clamp_min(0)
                cos, sin = self._get_rope_for_positions(pos_all[:, start_pos:total_len], x.device)
            else:
                cos, sin = self._get_rope_slice(start_pos, seq_len, x.device)
        else:
            cos, sin = self._get_rope_slice(start_pos, seq_len, x.device)

        use_ckpt = self.gradient_checkpointing and self.training and not use_cache and kv_cache is None
        if use_ckpt and not x.requires_grad:
            x = x.detach().requires_grad_(True)

        present_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.layers):
            layer_shift: Optional[torch.Tensor] = None
            layer_scale: Optional[torch.Tensor] = None
            if base_shift is not None and base_scale is not None:
                lw = self.affect_bridge.layer_weights[idx].to(dtype=x.dtype)
                layer_shift = base_shift * lw
                layer_scale = base_scale * lw

            if use_ckpt:
                x, layer_present = grad_checkpoint(
                    block,
                    x,
                    cos,
                    sin,
                    sdpa_mask,
                    zero_attn_rows,
                    None,
                    False,
                    None,
                    idx,
                    layer_shift,
                    layer_scale,
                    use_reentrant=False,
                )
            else:
                layer_past = past_key_values[idx] if past_key_values is not None else None
                x, layer_present = block(
                    x,
                    cos,
                    sin,
                    attn_mask=sdpa_mask,
                    zero_attn_rows=zero_attn_rows,
                    past_kv=layer_past,
                    use_cache=use_cache,
                    kv_cache=kv_cache,
                    layer_idx=idx,
                    affect_shift=layer_shift,
                    affect_scale=layer_scale,
                )
            if use_cache and kv_cache is None and layer_present is not None:
                present_kvs.append(layer_present)

        logits = self.lm_head(self.final_norm(x))
        if kv_cache is not None:
            kv_cache.advance(seq_len)
        return logits, (present_kvs if (use_cache and kv_cache is None) else None)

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

        rank, alpha, dropout = _validate_lora_hyperparams(rank, alpha, dropout)

        target_set = set(target_modules)
        targets: List[Tuple[nn.Module, str, nn.Linear]] = []
        for block in self.layers:
            for container in (block.attn, block.mlp):
                for attr_name in list(vars(container).get("_modules", {}).keys()):
                    if attr_name not in target_set:
                        continue
                    child = getattr(container, attr_name)
                    if isinstance(child, nn.Linear):
                        targets.append((container, attr_name, child))

        if not targets:
            raise ValueError(f"No matching nn.Linear modules found for target_modules={target_modules}")

        self._base_affect_bridge_state = {
            k: v.detach().cpu().clone() for k, v in self.affect_bridge.state_dict().items()
        }

        for p in self.parameters():
            p.requires_grad_(False)

        for container, attr_name, child in targets:
            setattr(
                container,
                attr_name,
                LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout),
            )
        wrapped_count = len(targets)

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
        self._base_affect_bridge_state = None
        for p in self.parameters():
            p.requires_grad_(True)
        return self.get_parameter_counts()

    def get_lora_state_dict(self) -> Dict[str, torch.Tensor]:
        """Extract only LoRA adapter tensors (and affect_bridge if trainable)."""
        include_bridge = bool((self.lora_config or {}).get("train_affect_bridge", True))
        sd: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if ".lora_A" in k or ".lora_B" in k or (include_bridge and k.startswith("affect_bridge.")):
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
            "bridge_layout_version": BRIDGE_LAYOUT_VERSION,
            "lora_config": dict(self.lora_config),
            "base_config": self.config.to_dict(),
            "adapters": self.get_lora_state_dict(),
        }
        if extra:
            payload.update(_normalize_restricted_metadata(extra, _path="extra"))
        fd, tmp_name = tempfile.mkstemp(prefix=".lora_", suffix=".tmp", dir=str(dest.parent))
        os.close(fd)
        try:
            torch.save(payload, tmp_name)
            os.replace(tmp_name, dest)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass
            raise
        return dest

    def load_lora_adapters(
        self, path: Union[str, Path], device: Optional[Union[str, torch.device]] = None
    ) -> Dict[str, Any]:
        """Atomically validate and load LoRA adapters from disk, enabling LoRA if needed."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"LoRA adapter file not found: {src}")
        payload = _load_restricted_torch_artifact(src, "LoRA adapter")
        if not isinstance(payload, dict) or payload.get("format") != LORA_FORMAT:
            raise ValueError(f"Unsupported LoRA adapter format in {src}")

        base_cfg = payload.get("base_config")
        if not isinstance(base_cfg, dict):
            raise ValueError(f"LoRA adapter {src} is missing valid 'base_config' metadata.")
        arch_fields = (
            "vocab_size",
            "hidden_dim",
            "num_layers",
            "n_heads",
            "n_kv_heads",
            "intermediate_dim",
            "rope_theta",
            "rms_norm_eps",
            "affect_dim",
        )
        mismatches: List[str] = []
        for field_name in arch_fields:
            if field_name not in base_cfg:
                mismatches.append(f"{field_name}: missing in adapter base_config")
                continue
            expected_val = getattr(self.config, field_name)
            actual_val = base_cfg[field_name]
            if isinstance(expected_val, float):
                try:
                    if not math.isclose(
                        float(actual_val), expected_val, rel_tol=1e-6, abs_tol=1e-12
                    ):
                        mismatches.append(
                            f"{field_name}: model={expected_val}, adapter={actual_val}"
                        )
                except (TypeError, ValueError):
                    mismatches.append(
                        f"{field_name}: model={expected_val}, adapter={actual_val!r}"
                    )
            else:
                try:
                    if int(actual_val) != int(expected_val):
                        mismatches.append(
                            f"{field_name}: model={expected_val}, adapter={actual_val}"
                        )
                except (TypeError, ValueError):
                    mismatches.append(
                        f"{field_name}: model={expected_val}, adapter={actual_val!r}"
                    )
        if mismatches:
            raise ValueError(
                f"LoRA adapter base_config mismatch for {src}: " + "; ".join(mismatches)
            )

        lcfg = payload.get("lora_config")
        if not isinstance(lcfg, dict):
            raise ValueError(f"LoRA adapter {src} is missing valid 'lora_config'.")
        raw_adapters = payload.get("adapters")
        if not isinstance(raw_adapters, dict):
            raise ValueError(f"LoRA adapter {src} is missing valid 'adapters' state dict.")

        saved_rank, saved_alpha, saved_dropout = _validate_lora_hyperparams(
            lcfg["rank"], lcfg["alpha"], lcfg.get("dropout", 0.05)
        )
        saved_targets = list(lcfg["target_modules"])
        saved_bridge = bool(lcfg.get("train_affect_bridge", True))
        if not saved_targets:
            raise ValueError("LoRA adapter file specifies empty target_modules.")

        if self.lora_config is not None:
            if int(self.lora_config["rank"]) != saved_rank or set(
                self.lora_config["target_modules"]
            ) != set(saved_targets):
                raise ValueError(
                    "Existing LoRA configuration does not match adapter file "
                    f"(current rank={self.lora_config['rank']} targets={self.lora_config['target_modules']}, "
                    f"saved rank={saved_rank} targets={saved_targets}). Call merge_lora() or load into a fresh base model."
                )

        # Pre-compute exact allowed adapter keys, shapes, and dtypes BEFORE mutating self or calling enable_lora().
        target_set = set(saved_targets)
        expected_shapes: Dict[str, Tuple[int, ...]] = {}
        expected_dtypes: Dict[str, torch.dtype] = {}
        matched_targets = 0
        for layer_idx, block in enumerate(self.layers):
            for container_name, container in (("attn", block.attn), ("mlp", block.mlp)):
                for attr_name in list(vars(container).get("_modules", {}).keys()):
                    if attr_name not in target_set:
                        continue
                    child = getattr(container, attr_name)
                    if isinstance(child, (nn.Linear, LoRALinear)):
                        matched_targets += 1
                        base_dtype = (
                            child.base_layer.weight.dtype
                            if isinstance(child, LoRALinear)
                            else child.weight.dtype
                        )
                        k_a = f"layers.{layer_idx}.{container_name}.{attr_name}.lora_A"
                        k_b = f"layers.{layer_idx}.{container_name}.{attr_name}.lora_B"
                        expected_shapes[k_a] = (saved_rank, child.in_features)
                        expected_shapes[k_b] = (child.out_features, saved_rank)
                        expected_dtypes[k_a] = base_dtype
                        expected_dtypes[k_b] = base_dtype
        if matched_targets == 0:
            raise ValueError(
                f"No matching nn.Linear modules found for target_modules={saved_targets}"
            )

        if saved_bridge:
            for k, v in self.affect_bridge.state_dict().items():
                expected_shapes[f"affect_bridge.{k}"] = tuple(v.shape)
                expected_dtypes[f"affect_bridge.{k}"] = v.dtype

        provided_keys = set(raw_adapters.keys())
        expected_keys = set(expected_shapes.keys())
        unexpected_keys = sorted(provided_keys - expected_keys)
        if unexpected_keys:
            raise ValueError(f"Unexpected LoRA keys: {unexpected_keys}")

        missing_lora = expected_keys - provided_keys
        is_legacy_bridge = int(payload.get("bridge_layout_version", 1)) < BRIDGE_LAYOUT_VERSION
        legacy_bridge_migrated = (
            saved_bridge
            and is_legacy_bridge
            and _ALLOWED_BRIDGE_UPGRADE_KEYS.issubset(missing_lora)
        )
        if legacy_bridge_migrated:
            missing_lora = missing_lora - _ALLOWED_BRIDGE_UPGRADE_KEYS
        if missing_lora:
            raise ValueError(f"Missing LoRA keys in adapter file: {sorted(missing_lora)}")

        target_dev = torch.device(device) if device is not None else self._get_device()
        staged_adapters: Dict[str, torch.Tensor] = {}
        for k, tensor in raw_adapters.items():
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.is_sparse
                or tensor.is_quantized
                or tensor.layout != torch.strided
                or not tensor.is_floating_point()
            ):
                raise ValueError(
                    f"LoRA adapter key {k!r} must be a dense, strided, non-quantized floating-point torch.Tensor."
                )
            exp_shape = expected_shapes[k]
            if tuple(tensor.shape) != exp_shape:
                raise ValueError(
                    f"Shape mismatch for LoRA adapter key {k!r}: "
                    f"expected {exp_shape}, got {tuple(tensor.shape)}"
                )
            staged_adapters[k] = tensor.detach().to(device=target_dev, dtype=expected_dtypes[k])

        restored_bridge: Optional[Dict[str, torch.Tensor]] = None
        if not saved_bridge and self._base_affect_bridge_state is not None:
            cur_bridge_sd = self.affect_bridge.state_dict()
            restored_bridge = {
                k: v.detach().to(device=target_dev, dtype=cur_bridge_sd[k].dtype)
                for k, v in self._base_affect_bridge_state.items()
            }

        # Validation and tensor staging succeeded completely; now safely mutate live model state.
        if self.lora_config is None:
            self.enable_lora(
                rank=saved_rank,
                alpha=saved_alpha,
                dropout=saved_dropout,
                target_modules=saved_targets,
                train_affect_bridge=saved_bridge,
            )
        else:
            for block in self.layers:
                for container in (block.attn, block.mlp):
                    for child in container.children():
                        if isinstance(child, LoRALinear):
                            child.alpha = saved_alpha
                            child.scaling = saved_alpha / child.rank
                            child.lora_dropout = (
                                nn.Dropout(saved_dropout)
                                if saved_dropout > 0.0
                                else nn.Identity()
                            )
            for p in self.affect_bridge.parameters():
                p.requires_grad_(saved_bridge)
            self.lora_config["alpha"] = saved_alpha
            self.lora_config["dropout"] = saved_dropout
            self.lora_config["train_affect_bridge"] = saved_bridge

        self.to(target_dev)
        if restored_bridge is not None:
            self.affect_bridge.load_state_dict(restored_bridge, strict=True)

        self.load_state_dict(staged_adapters, strict=False)
        if legacy_bridge_migrated:
            self._reset_legacy_bridge_upgrade_params()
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
            "bridge_layout_version": BRIDGE_LAYOUT_VERSION,
            "model": self.state_dict(),
            "config": self.config.to_dict(),
            "tokenizer_file": tokenizer_file,
            "lora_config": dict(self.lora_config) if self.lora_config else None,
            "parameter_counts": self.get_parameter_counts(),
        }
        if self.lora_config is not None and self._base_affect_bridge_state is not None:
            payload["base_affect_bridge_state"] = {
                k: v.detach().cpu().clone() for k, v in self._base_affect_bridge_state.items()
            }
        if extra:
            payload.update(_normalize_restricted_metadata(extra, _path="extra"))
        fd, tmp_name = tempfile.mkstemp(prefix=".ckpt_", suffix=".tmp", dir=str(dest.parent))
        os.close(fd)
        try:
            torch.save(payload, tmp_name)
            os.replace(tmp_name, dest)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass
            raise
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

        ck = _load_restricted_torch_artifact(ckpt_path, "checkpoint")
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
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        if unexpected:
            raise ValueError(f"Unexpected checkpoint keys in {ckpt_path}: {unexpected}")
        missing_set = set(missing)
        is_legacy_bridge = int(ck.get("bridge_layout_version", 1)) < BRIDGE_LAYOUT_VERSION
        legacy_bridge_migrated = is_legacy_bridge and _ALLOWED_BRIDGE_UPGRADE_KEYS.issubset(missing_set)
        if legacy_bridge_migrated:
            disallowed_missing = missing_set - _ALLOWED_BRIDGE_UPGRADE_KEYS
        else:
            disallowed_missing = missing_set
        if disallowed_missing:
            raise ValueError(f"Missing checkpoint keys in {ckpt_path}: {sorted(disallowed_missing)}")
        if legacy_bridge_migrated:
            model._reset_legacy_bridge_upgrade_params()
        if ck.get("lora_config"):
            saved_base_bridge = ck.get("base_affect_bridge_state")
            cur_bridge_sd = model.affect_bridge.state_dict()
            if (
                isinstance(saved_base_bridge, dict)
                and set(saved_base_bridge.keys()) == set(cur_bridge_sd.keys())
                and all(
                    isinstance(saved_base_bridge[k], torch.Tensor)
                    and not saved_base_bridge[k].is_sparse
                    and not saved_base_bridge[k].is_quantized
                    and saved_base_bridge[k].layout == torch.strided
                    and saved_base_bridge[k].is_floating_point()
                    and tuple(saved_base_bridge[k].shape) == tuple(cur_bridge_sd[k].shape)
                    for k in cur_bridge_sd
                )
            ):
                model._base_affect_bridge_state = {
                    k: saved_base_bridge[k].detach().cpu().clone() for k in cur_bridge_sd
                }
            else:
                model._base_affect_bridge_state = {
                    k: v.detach().cpu().clone() for k, v in cur_bridge_sd.items()
                }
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
    # Autoregressive KV-Cached Generation (Pre-allocated Cache, Batched & Streaming)
    # ------------------------------------------------------------------

    @staticmethod
    def _sample_next_token(
        scores: torch.Tensor,
        generated_history: Sequence[int],
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        repetition_window: int,
        exempt: Set[int],
    ) -> int:
        """Apply repetition penalty, forbidden token masking, and greedy/top-k/top-p sampling."""
        scores = scores.clone()
        if repetition_penalty > 1.0 and repetition_window > 0 and generated_history:
            window_ids = set(generated_history[-repetition_window:]) - exempt
            for tid in window_ids:
                if 0 <= tid < scores.numel():
                    if scores[tid] > 0:
                        scores[tid] /= repetition_penalty
                    else:
                        scores[tid] *= repetition_penalty

        allowed_mask = torch.ones(scores.numel(), dtype=torch.bool, device=scores.device)
        for forbidden_id in FORBIDDEN_GEN_IDS:
            if forbidden_id < scores.numel():
                allowed_mask[forbidden_id] = False
                scores[forbidden_id] = -float("inf")

        allowed_indices = allowed_mask.nonzero(as_tuple=False).squeeze(-1)
        if allowed_indices.numel() == 0:
            raise ValueError("Vocabulary contains no allowed generation token IDs.")

        # Deterministic greedy decoding when temperature <= 0
        if float(temperature) <= 0.0:
            clean_scores = torch.nan_to_num(scores, nan=-float("inf"), neginf=-float("inf"), posinf=1e4)
            clean_scores = clean_scores.masked_fill(~allowed_mask, -float("inf"))
            if not torch.isfinite(clean_scores[allowed_mask]).any():
                return int(allowed_indices[0].item())
            return int(torch.argmax(clean_scores).item())

        scores = scores / max(1e-5, float(temperature))

        if 0 < top_k < scores.numel():
            cutoff = torch.topk(scores, top_k).values[-1]
            scores[scores < cutoff] = -float("inf")
            scores = scores.masked_fill(~allowed_mask, -float("inf"))

        probs = torch.softmax(scores, dim=-1)
        probs = probs.masked_fill(~allowed_mask, 0.0)
        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_ids = torch.sort(probs, descending=True)
            cumulative = sorted_probs.cumsum(0)
            remove = (cumulative - sorted_probs) >= top_p
            sorted_probs[remove] = 0.0
            probs = torch.zeros_like(probs).scatter(0, sorted_ids, sorted_probs)
            probs = probs / probs.sum().clamp_min(1e-12)

        if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
            fallback_scores = torch.nan_to_num(scores, nan=-1e9, neginf=-1e9, posinf=1e4)
            fallback_scores = fallback_scores.masked_fill(~allowed_mask, -float("inf"))
            probs = torch.softmax(fallback_scores, dim=-1)
            probs = probs.masked_fill(~allowed_mask, 0.0)
            if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
                probs = allowed_mask.float() / float(allowed_indices.numel())

        return int(torch.multinomial(probs, 1).item())

    @torch.no_grad()
    def generate_stream(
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
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Iterator[int]:
        """Yield generated token IDs one-by-one for a single sequence using a StaticKVCache."""
        self.eval()
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("generate_stream expects input_ids shaped [1, sequence_length]")
        if input_ids.shape[1] < 1:
            raise ValueError("Prompt must contain at least one token.")
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape != input_ids.shape:
                raise ValueError(
                    "generate_stream expects 2D attention_mask matching input_ids shape "
                    f"{tuple(input_ids.shape)}, got {tuple(attention_mask.shape)}"
                )

        device = self._get_device()
        input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
            valid_pos = attention_mask[0].bool().nonzero(as_tuple=False).squeeze(-1)
            if valid_pos.numel() == 0:
                raise ValueError("attention_mask contains no valid prompt tokens.")
            first_valid = int(valid_pos[0].item())
            last_valid = int(valid_pos[-1].item())
            # Trim both leading left-padding and trailing right-padding BEFORE max_prompt
            # truncation so padding never consumes StaticKVCache context budget.
            if first_valid > 0 or last_valid < input_ids.size(1) - 1:
                input_ids = input_ids[:, first_valid : last_valid + 1]
                attention_mask = attention_mask[:, first_valid : last_valid + 1]

        if max_new_tokens <= 0:
            return

        max_prompt = max(1, self.config.max_seq_len - 1)
        if input_ids.size(1) > max_prompt:
            input_ids = input_ids[:, -max_prompt:]
            if attention_mask is not None:
                attention_mask = attention_mask[:, -max_prompt:]
                if not attention_mask[0].bool().any():
                    raise ValueError("attention_mask contains no valid prompt tokens after truncation.")

        if attention_mask is not None and bool(attention_mask.bool().all().item()):
            attention_mask = None

        head_dim = self.config.hidden_dim // self.config.n_heads
        cache_dtype = self.token_embedding.weight.dtype
        kv_cache = StaticKVCache(
            num_layers=self.config.num_layers,
            batch_size=1,
            n_kv_heads=self.config.n_kv_heads,
            max_seq_len=self.config.max_seq_len,
            head_dim=head_dim,
            device=device,
            dtype=cache_dtype,
        )

        logits, _ = self(
            input_ids,
            use_cache=True,
            h_affect=h_affect,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
        )
        generated: List[int] = []
        exempt = set(no_repeat_penalty_ids) if no_repeat_penalty_ids else set()
        cur_mask = attention_mask

        for step_idx in range(max_new_tokens):
            token = self._sample_next_token(
                logits[0, -1, :].float(),
                generated,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                repetition_window=repetition_window,
                exempt=exempt,
            )
            if token == eos_id:
                break
            generated.append(token)
            yield token
            if step_idx + 1 >= max_new_tokens or kv_cache.seq_len >= self.config.max_seq_len:
                break
            if cur_mask is not None:
                cur_mask = torch.cat(
                    [cur_mask, torch.ones((1, 1), dtype=cur_mask.dtype, device=device)], dim=1
                )
            next_tensor = torch.tensor([[token]], dtype=torch.long, device=device)
            logits, _ = self(
                next_tensor,
                use_cache=True,
                h_affect=h_affect,
                attention_mask=cur_mask,
                kv_cache=kv_cache,
            )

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
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Union[List[int], List[List[int]]]:
        """Generate token IDs using pre-allocated StaticKVCache decoding.

        Returns `List[int]` when `batch_size == 1` (backward compatible), or
        `List[List[int]]` when `batch_size > 1` (grouping by post-trim prompt length
        so padding never reduces shorter rows' generation budget).
        """
        self.eval()
        if input_ids.ndim != 2 or input_ids.shape[0] < 1:
            raise ValueError("Generation expects input_ids shaped [batch_size, sequence_length]")
        if input_ids.shape[1] < 1:
            raise ValueError("Prompt must contain at least one token.")
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape != input_ids.shape:
                raise ValueError(
                    "Generation expects 2D attention_mask matching input_ids shape "
                    f"{tuple(input_ids.shape)}, got {tuple(attention_mask.shape)}"
                )

        bsz = input_ids.shape[0]
        if bsz == 1:
            return list(
                self.generate_stream(
                    input_ids,
                    eos_id=eos_id,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    repetition_window=repetition_window,
                    no_repeat_penalty_ids=no_repeat_penalty_ids,
                    h_affect=h_affect,
                    attention_mask=attention_mask,
                )
            )

        if h_affect is not None and h_affect.ndim == 2 and h_affect.shape[0] not in (1, bsz):
            raise ValueError(
                f"Batched h_affect leading dimension ({h_affect.shape[0]}) must be 1 or match batch_size ({bsz})."
            )

        device = self._get_device()
        max_prompt = max(1, self.config.max_seq_len - 1)
        input_ids = input_ids.to(device)
        if attention_mask is None:
            raw_mask = input_ids.ne(PAD_ID).long()
        else:
            raw_mask = attention_mask.to(device)

        # Normalize each row by trimming both leading left-padding and trailing
        # right-padding before applying max_prompt truncation, then group rows by
        # their exact post-trim length so longer rows never consume shorter rows'
        # StaticKVCache budget.
        trimmed_ids: List[torch.Tensor] = []
        trimmed_masks: List[torch.Tensor] = []
        length_groups: Dict[int, List[int]] = {}
        for row_idx in range(bsz):
            valid_pos = raw_mask[row_idx].bool().nonzero(as_tuple=False).squeeze(-1)
            if valid_pos.numel() == 0:
                raise ValueError(f"Prompt row {row_idx} has no valid tokens.")
            first_valid = int(valid_pos[0].item())
            last_valid = int(valid_pos[-1].item())
            row_ids = input_ids[row_idx, first_valid : last_valid + 1]
            row_mask = raw_mask[row_idx, first_valid : last_valid + 1]
            if row_ids.numel() > max_prompt:
                row_ids = row_ids[-max_prompt:]
                row_mask = row_mask[-max_prompt:]
                if not bool(row_mask.bool().any().item()):
                    raise ValueError(f"Prompt row {row_idx} has no valid tokens after truncation.")
            trimmed_ids.append(row_ids)
            trimmed_masks.append(row_mask)
            length_groups.setdefault(int(row_ids.numel()), []).append(row_idx)

        generated_batch: List[List[int]] = [[] for _ in range(bsz)]
        if max_new_tokens <= 0:
            return generated_batch

        head_dim = self.config.hidden_dim // self.config.n_heads
        cache_dtype = self.token_embedding.weight.dtype
        exempt = set(no_repeat_penalty_ids) if no_repeat_penalty_ids else set()

        for _, group_indices in length_groups.items():
            if h_affect is not None and h_affect.ndim == 2 and h_affect.shape[0] == bsz:
                idx_t = torch.tensor(group_indices, dtype=torch.long, device=h_affect.device)
                group_h: Optional[torch.Tensor] = h_affect.index_select(0, idx_t)
            else:
                group_h = h_affect

            if len(group_indices) == 1:
                row_idx = group_indices[0]
                row_m = trimmed_masks[row_idx]
                row_mask_2d = None if bool(row_m.bool().all().item()) else row_m.unsqueeze(0)
                generated_batch[row_idx] = list(
                    self.generate_stream(
                        trimmed_ids[row_idx].unsqueeze(0),
                        eos_id=eos_id,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        repetition_window=repetition_window,
                        no_repeat_penalty_ids=no_repeat_penalty_ids,
                        h_affect=group_h,
                        attention_mask=row_mask_2d,
                    )
                )
                continue

            g_bsz = len(group_indices)
            group_ids = torch.stack([trimmed_ids[r] for r in group_indices], dim=0)
            group_mask = torch.stack([trimmed_masks[r] for r in group_indices], dim=0)
            cur_mask: Optional[torch.Tensor] = (
                None if bool(group_mask.bool().all().item()) else group_mask
            )

            kv_cache = StaticKVCache(
                num_layers=self.config.num_layers,
                batch_size=g_bsz,
                n_kv_heads=self.config.n_kv_heads,
                max_seq_len=self.config.max_seq_len,
                head_dim=head_dim,
                device=device,
                dtype=cache_dtype,
            )

            logits, _ = self(
                group_ids,
                use_cache=True,
                h_affect=group_h,
                attention_mask=cur_mask,
                kv_cache=kv_cache,
            )
            group_generated: List[List[int]] = [[] for _ in range(g_bsz)]
            finished = [False] * g_bsz

            for step_idx in range(max_new_tokens):
                if all(finished):
                    break
                next_tokens: List[int] = []
                for b in range(g_bsz):
                    if finished[b]:
                        next_tokens.append(PAD_ID)
                        continue
                    tok = self._sample_next_token(
                        logits[b, -1, :].float(),
                        group_generated[b],
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        repetition_window=repetition_window,
                        exempt=exempt,
                    )
                    if tok == eos_id:
                        finished[b] = True
                        next_tokens.append(PAD_ID)
                    else:
                        group_generated[b].append(tok)
                        next_tokens.append(tok)

                if all(finished) or step_idx + 1 >= max_new_tokens or kv_cache.seq_len >= self.config.max_seq_len:
                    break

                if cur_mask is None and any(finished):
                    cur_mask = torch.ones((g_bsz, kv_cache.seq_len), dtype=raw_mask.dtype, device=device)
                if cur_mask is not None:
                    step_mask = torch.tensor(
                        [[0 if finished[b] else 1] for b in range(g_bsz)],
                        dtype=cur_mask.dtype,
                        device=device,
                    )
                    cur_mask = torch.cat([cur_mask, step_mask], dim=1)
                next_ids = torch.tensor(next_tokens, dtype=torch.long, device=device).unsqueeze(1)
                logits, _ = self(
                    next_ids,
                    use_cache=True,
                    h_affect=group_h,
                    attention_mask=cur_mask,
                    kv_cache=kv_cache,
                )

            for local_b, row_idx in enumerate(group_indices):
                generated_batch[row_idx] = group_generated[local_b]

        return generated_batch
