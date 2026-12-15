"""
========================================================================================
3076+3076 EXPANDED AFFECTIVE-CRYPTO RECURRENT NEURAL ENGINE
Dynamical System Expanded from 3076 → 6152 Dimensions
========================================================================================

Architecture Allocation (D = 6152):
- Dimensions [0..31]      (32 dims)   : Core Affective & Cognitive Receptors (unchanged)
- Dimensions [32..3075]   (3044 dims) : Cryptographic High-Density Dynamical Manifold (unchanged)
- Dimensions [3076..6151] (3076 dims) : NEW Hybrid Affect-Crypto Layer

NEW Hybrid Layer Partition (3076 dims):
- [3076..3099]   (24 dims)    : Extended Cognitive Modulators (beyond original 24)
- [3100..3127]   (28 dims)    : Enhanced Affective Sub-systems
- [3128..6151]   (3024 dims) : Secondary Cryptographic Manifold (cross-coupled)

Interfaces with Anthropic Claude-style LLM steering, dynamic attention entropy, and
secure emotional assistance at doubled dimensional capacity.
========================================================================================
"""

import math
import os
import sys
import time
import hashlib
import hmac
import secrets
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


# ==============================================================================
# 1. 6152-DIMENSIONAL RECURRENT NEURAL NETWORK CELL
# ==============================================================================

class AffectiveCryptoRNN6152(nn.Module):
    """
    Continuous-Time 6152-Dimensional Dynamical System.
    Partitioned into:
    - h_affect (32 dims): 8 Primary Bioreceptors + 24 Higher-Order Cognitive Modulators
    - h_crypto_1 (3044 dims): Original High-Density Cryptographic Manifold
    - h_crypto_2 (3076 dims): NEW Secondary Cryptographic Manifold
    """
    TOTAL_DIM = 6152
    AFFECT_DIM = 32
    CRYPTO_DIM_1 = 3044
    ENHANCED_DIM = 52
    CRYPTO_DIM_2 = 3024
    # Partition offsets: [0:32] affect, [32:3076] crypto_1, [3076:3128] enhanced, [3128:6152] crypto_2
    CRYPTO_1_START = AFFECT_DIM
    CRYPTO_1_END = CRYPTO_1_START + CRYPTO_DIM_1
    ENHANCED_START = CRYPTO_1_END
    ENHANCED_END = ENHANCED_START + ENHANCED_DIM
    CRYPTO_2_START = ENHANCED_END
    CRYPTO_2_END = CRYPTO_2_START + CRYPTO_DIM_2
    PRIMARY_NAMES = ["Dopamine", "Serotonin", "Oxytocin", "Endorphins",
                     "Adrenaline", "Norepinephrine", "Cortisol", "GABA"]

    def __init__(self, dt: float = 0.05):
        super().__init__()
        self.dt = dt

        # 1. Primary receptor kinetic constants (same as original 3076)
        self.alpha_D = 1.20
        self.gamma_D = 0.50
        self.K_D = 0.40
        self.beta_D = 0.70

        self.Lambda_S = 0.80
        self.S_max = 1.00
        self.gamma_S = 0.20

        self.alpha_O = 0.80
        self.gamma_O = 0.25

        self.alpha_E = 1.50
        self.gamma_E = 0.50

        self.alpha_A = 2.20
        self.gamma_A = 1.10

        self.alpha_N = 1.10
        self.gamma_N = 0.60

        self.alpha_C = 0.40
        self.gamma_C = 0.12

        self.alpha_G = 1.10
        self.gamma_G = 0.30

        # Linear decay rates for primary 8
        self.register_buffer("Gamma_8", torch.tensor([
            0.0, self.gamma_S, self.gamma_O, self.gamma_E,
            self.gamma_A, self.gamma_N, self.gamma_C, self.gamma_G
        ], dtype=torch.float32))

        # Coupling matrix from primary 8 to extended 24 cognitive dimensions
        self.W_cog_extend = nn.Linear(8, 24, bias=True)
        nn.init.orthogonal_(self.W_cog_extend.weight, gain=0.5)

        # Coupling from primary 8 to new 24 extended cognitive dimensions
        self.W_cog_extend_v2 = nn.Linear(8, 24, bias=True)
        nn.init.orthogonal_(self.W_cog_extend_v2.weight, gain=0.3)

        # 2. Original Crypto High-Density Manifold Parameters (3044 Dimensions)
        self.crypto_blocks_1 = 4
        self.block_size_1 = self.CRYPTO_DIM_1 // self.crypto_blocks_1  # 761 dims per block

        for i in range(self.crypto_blocks_1):
            ortho = torch.linalg.qr(torch.randn(self.block_size_1, self.block_size_1))[0]
            self.register_buffer(f"W_diff_1_{i}", ortho)

        # Affective modulation projection into original crypto manifold
        self.W_affect_to_crypto_1 = nn.Linear(self.AFFECT_DIM, self.CRYPTO_DIM_1, bias=False)
        nn.init.normal_(self.W_affect_to_crypto_1.weight, mean=0.0, std=0.02)

        # Non-linear S-Box style diffusion layer for original crypto
        self.crypto_bias_1 = nn.Parameter(torch.zeros(self.CRYPTO_DIM_1))
        self.crypto_decay_1 = nn.Parameter(torch.full((self.CRYPTO_DIM_1,), 0.15))

        # 3. NEW Secondary Cryptographic Manifold (3024 Dimensions; 4 blocks x 756)
        self.crypto_blocks_2 = 4
        self.block_size_2 = self.CRYPTO_DIM_2 // self.crypto_blocks_2  # 756 dims per block

        for i in range(self.crypto_blocks_2):
            ortho = torch.linalg.qr(torch.randn(self.block_size_2, self.block_size_2))[0]
            self.register_buffer(f"W_diff_2_{i}", ortho)

        # Affective modulation projection into NEW crypto manifold
        self.W_affect_to_crypto_2 = nn.Linear(self.AFFECT_DIM, self.CRYPTO_DIM_2, bias=False)
        nn.init.normal_(self.W_affect_to_crypto_2.weight, mean=0.0, std=0.015)

        # Cross-coupling: original crypto affects new crypto (and vice versa)
        self.W_crypto_1_to_2 = nn.Linear(self.CRYPTO_DIM_1, self.CRYPTO_DIM_2, bias=True)
        nn.init.normal_(self.W_crypto_1_to_2.weight, mean=0.0, std=0.01)

        self.W_crypto_2_to_1 = nn.Linear(self.CRYPTO_DIM_2, self.CRYPTO_DIM_1, bias=True)
        nn.init.normal_(self.W_crypto_2_to_1.weight, mean=0.0, std=0.01)

        # Non-linear S-Box style diffusion layer for NEW crypto
        self.crypto_bias_2 = nn.Parameter(torch.zeros(self.CRYPTO_DIM_2))
        self.crypto_decay_2 = nn.Parameter(torch.full((self.CRYPTO_DIM_2,), 0.12))

        # Enhanced cognitive projection: 32-D affect core -> 52 enhanced dimensions (24 + 28)
        self.W_cog_to_enhanced = nn.Linear(self.AFFECT_DIM, self.ENHANCED_DIM, bias=True)
        nn.init.orthogonal_(self.W_cog_to_enhanced.weight, gain=0.4)

        # Initial baseline state vector (6152 dimensions = 32 + 3044 + 52 + 3024)
        h_init = torch.zeros(1, self.TOTAL_DIM, dtype=torch.float32)
        h_init[0, :8] = torch.tensor([0.25, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70])

        generator = torch.Generator().manual_seed(4242)
        h_init[0, self.CRYPTO_1_START:self.CRYPTO_1_END] = torch.randn(self.CRYPTO_DIM_1, generator=generator) * 0.5

        generator3 = torch.Generator().manual_seed(4244)
        h_init[0, self.ENHANCED_START:self.ENHANCED_END] = torch.randn(self.ENHANCED_DIM, generator=generator3) * 0.2

        generator2 = torch.Generator().manual_seed(4243)
        h_init[0, self.CRYPTO_2_START:self.CRYPTO_2_END] = torch.randn(self.CRYPTO_DIM_2, generator=generator2) * 0.3

        self.register_buffer("h_baseline", h_init)

    def forward_affective_derivatives(self, h_prim: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Evaluates exact continuous derivatives for the 8 primary neurochemical channels."""
        D = h_prim[:, 0]
        S = h_prim[:, 1]
        O = h_prim[:, 2]
        E = h_prim[:, 3]
        A = h_prim[:, 4]
        N = h_prim[:, 5]
        C = h_prim[:, 6]
        G = h_prim[:, 7]

        R = x[:, 0]
        T = x[:, 1]

        rpe = torch.relu(R - C)
        reuptake_D = (self.gamma_D * D) / (self.K_D + D + 1e-7)
        cross_S_D = self.beta_D * S * D
        dD = self.alpha_D * rpe - reuptake_D - cross_S_D

        dS = self.Lambda_S * G * torch.relu(1.0 - S / self.S_max) - self.gamma_S * S
        dO = self.alpha_O * D - self.gamma_O * O
        dE = self.alpha_E * torch.relu(T - E) - self.gamma_E * E
        dA = self.alpha_A * T * torch.relu(1.0 - G) - self.gamma_A * A
        dN = self.alpha_N * A - self.gamma_N * N
        dC = self.alpha_C * N - self.gamma_C * C
        dG = self.alpha_G * S * torch.relu(1.0 - G) - self.gamma_G * G

        return torch.stack([dD, dS, dO, dE, dA, dN, dC, dG], dim=-1)

    def step(self, h: torch.Tensor, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Advances the 6152-dimensional dynamical state by time slice dt.
        Combines exact physiological integration with dual hyperchaotic diffusion.
        """
        dt = self.dt
        batch_size = h.size(0)
        if x is None:
            x_t = torch.zeros(batch_size, 2, dtype=h.dtype, device=h.device)
        else:
            x_t = x.to(device=h.device, dtype=h.dtype)

        # 1. Update Core 8 Neuroreceptors via Euler step
        h_prim = h[:, :8]
        dh_prim = self.forward_affective_derivatives(h_prim, x_t)
        h_prim_next = torch.relu(h_prim + dt * dh_prim)

        # 2. Update Extended 24 Cognitive Dimensions (original)
        cog_target = torch.tanh(self.W_cog_extend(h_prim_next))
        h_ext = h[:, 8:self.AFFECT_DIM]
        h_ext_next = h_ext + dt * 2.0 * (cog_target - h_ext)
        h_affect_next = torch.cat([h_prim_next, h_ext_next], dim=-1)

        # 3. Update Original Crypto Manifold (3044 Dims) with reverse cross-coupling from Manifold 2
        h_crypto_1 = h[:, self.CRYPTO_1_START:self.CRYPTO_1_END]
        h_crypto_2 = h[:, self.CRYPTO_2_START:self.CRYPTO_2_END]
        affect_drive_1 = self.W_affect_to_crypto_1(h_affect_next)
        crypto_feedback_2_to_1 = 0.02 * torch.tanh(self.W_crypto_2_to_1(h_crypto_2))

        mixed_blocks_1 = []
        for i in range(self.crypto_blocks_1):
            start = i * self.block_size_1
            end = start + self.block_size_1
            block = h_crypto_1[:, start:end]
            W_diff = getattr(self, f"W_diff_1_{i}")
            diffused = torch.matmul(block, W_diff)
            chaotic_term = torch.sin(diffused * 3.14159265 + affect_drive_1[:, start:end])
            mixed_blocks_1.append(chaotic_term)

        crypto_delta_1 = torch.cat(mixed_blocks_1, dim=-1)
        decay_1 = torch.sigmoid(self.crypto_decay_1) * 0.2
        h_crypto_1_next = (
            (1.0 - decay_1) * h_crypto_1
            + dt * (crypto_delta_1 + crypto_feedback_2_to_1 + self.crypto_bias_1)
        )

        # 4. Update Enhanced Cognitive Dimensions (52 dims: 24 extended cognitive + 28 enhanced affective)
        cog_v2_proj = F.pad(self.W_cog_extend_v2(h_prim_next), (0, self.ENHANCED_DIM - 24))
        cog_enhanced_target = torch.tanh(self.W_cog_to_enhanced(h_affect_next) + cog_v2_proj)
        h_enhanced = h[:, self.ENHANCED_START:self.ENHANCED_END]
        h_enhanced_next = h_enhanced + dt * 3.0 * (cog_enhanced_target - h_enhanced)

        # 5. Update NEW Secondary Crypto Manifold (3024 Dims) - with cross-coupling
        affect_drive_2 = self.W_affect_to_crypto_2(h_affect_next)
        crypto_cross_fluence = self.W_crypto_1_to_2(h_crypto_1)

        mixed_blocks_2 = []
        for i in range(self.crypto_blocks_2):
            start = i * self.block_size_2
            end = start + self.block_size_2
            block = h_crypto_2[:, start:end]
            W_diff = getattr(self, f"W_diff_2_{i}")
            combined_drive = affect_drive_2[:, start:end] + crypto_cross_fluence[:, start:end]
            diffused = torch.matmul(block, W_diff)
            chaotic_term = torch.sin(diffused * 3.14159265 + combined_drive)
            mixed_blocks_2.append(chaotic_term)

        crypto_delta_2 = torch.cat(mixed_blocks_2, dim=-1)
        decay_2 = torch.sigmoid(self.crypto_decay_2) * 0.15
        h_crypto_2_next = (1.0 - decay_2) * h_crypto_2 + dt * (crypto_delta_2 + self.crypto_bias_2)

        # Combine back into 6152-dimensional state vector
        h_next = torch.cat([h_affect_next, h_crypto_1_next, h_enhanced_next, h_crypto_2_next], dim=-1)
        return h_next


# ==============================================================================
# 2. EXPANDED CRYPTOGRAPHIC ENCRYPTION / DECRYPTION SUBSYSTEM
# ==============================================================================

class ExpandedDynamicalAffectiveCipher:
    """
    Expanded Reversible Cryptographic Engine operating on the 6100-D continuous manifold
    (3044 + 3056 original + new hybrid).
    """
    def __init__(self, rnn: AffectiveCryptoRNN6152, vault_key: Optional[bytes] = None):
        self.rnn = rnn
        if vault_key is not None:
            if not isinstance(vault_key, (bytes, bytearray)) or len(vault_key) != 32:
                raise ValueError("vault_key must be exactly 32 bytes")
            self._vault_key = bytes(vault_key)
        else:
            # Independent CSPRNG 256-bit key (never derived solely from fixed-seed baseline floats)
            self._vault_key = secrets.token_bytes(32)
        self._aead = AESGCM(self._vault_key)

    def derive_keystream(self, h_crypto: torch.Tensor, which_manifold: str = "both",
                         salt: bytes = b"AnthropicAffectiveVaultExpanded") -> bytes:
        """
        Derives a deterministic dual-manifold digest for AAD binding (separate from the CSPRNG AEAD key).
        """
        state_parts = []

        if which_manifold in ("original", "both"):
            h_crypto_1 = h_crypto[:, :self.rnn.CRYPTO_DIM_1]
            state_1_np = h_crypto_1.detach().cpu().numpy().flatten()
            raw_bytes_1 = state_1_np.tobytes()
            h1 = hashlib.sha3_512(raw_bytes_1 + salt).digest()
            h2 = hashlib.blake2b(h1 + salt, digest_size=64).digest()
            state_parts.append((h1 + h2, "original"))

        if which_manifold in ("new", "both"):
            h_crypto_2 = h_crypto[:, self.rnn.CRYPTO_DIM_1:self.rnn.CRYPTO_DIM_1+self.rnn.CRYPTO_DIM_2]
            state_2_np = h_crypto_2.detach().cpu().numpy().flatten()
            raw_bytes_2 = state_2_np.tobytes()
            h1 = hashlib.sha3_512(raw_bytes_2 + salt).digest()
            h2 = hashlib.blake2b(h1 + salt, digest_size=64).digest()
            state_parts.append((h1 + h2, "new"))

        if len(state_parts) == 2:
            return bytes(a ^ b for a, b in zip(state_parts[0][0], state_parts[1][0]))
        elif len(state_parts) == 1:
            return state_parts[0][0]
        else:
            raise ValueError("No crypto manifolds specified")

    def encrypt_text(self, plaintext: str, h_crypto: torch.Tensor) -> bytes:
        """Authenticated encryption (AES-256-GCM) with independent CSPRNG key and dual-manifold AAD."""
        pt_bytes = plaintext.encode("utf-8")
        nonce = secrets.token_bytes(12)
        aad = self.derive_keystream(
            h_crypto, which_manifold="both", salt=b"AnthropicAffectiveVaultExpandedAAD"
        )
        ct_with_tag = self._aead.encrypt(nonce, pt_bytes, aad)
        return nonce + ct_with_tag

    def decrypt_text(
        self,
        ciphertext: bytes,
        h_crypto: torch.Tensor,
        h_affect: Optional[torch.Tensor] = None,
        enforce_calm_safety: bool = True,
    ) -> Tuple[Optional[str], str]:
        """Enforces affective safety policy separately, then verifies AES-256-GCM tag and dual-manifold AAD."""
        if enforce_calm_safety and h_affect is not None:
            C = h_affect[0, 6].item()
            A = h_affect[0, 4].item()
            G = h_affect[0, 7].item()
            stress_index = (0.6 * C + 0.8 * A) - 0.5 * G
            if stress_index > 0.35:
                return (
                    None,
                    f"AFFECTIVE_LOCKOUT: Agent under severe attack/stress (Index={stress_index:.2f} > 0.35). "
                    "Dual-manifold vault locked to prevent adversarial exfiltration.",
                )

        if not isinstance(ciphertext, (bytes, bytearray)) or len(ciphertext) < 28:
            return None, "DECRYPTION_FAILED: Malformed or truncated ciphertext."

        nonce = bytes(ciphertext[:12])
        ct_with_tag = bytes(ciphertext[12:])
        aad = self.derive_keystream(
            h_crypto, which_manifold="both", salt=b"AnthropicAffectiveVaultExpandedAAD"
        )

        try:
            pt_bytes = self._aead.decrypt(nonce, ct_with_tag, aad)
        except InvalidTag:
            return None, "DECRYPTION_FAILED: Authentication tag verification failed."

        try:
            return pt_bytes.decode("utf-8"), "SUCCESS: Decrypted with AES-256-GCM and verified expanded affective signature."
        except UnicodeDecodeError:
            return None, "DECRYPTION_FAILED: Invalid UTF-8 payload."

    def _dual_affine_params(self, d: int, h_crypto: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c_dim = h_crypto.size(-1)
        dev = h_crypto.device
        idx_s1 = torch.arange(d, device=dev) % c_dim
        idx_s2 = (torch.arange(d, device=dev) + self.rnn.CRYPTO_DIM_1) % c_dim
        idx_b1 = (torch.arange(d, device=dev) + d) % c_dim
        idx_b2 = (torch.arange(d, device=dev) + self.rnn.CRYPTO_DIM_1 + d) % c_dim

        scale_1 = torch.exp(torch.tanh(h_crypto[:, idx_s1]) * 0.5)
        scale_2 = torch.exp(torch.tanh(h_crypto[:, idx_s2]) * 0.5)
        combined_scale = scale_1 * scale_2

        bias_1 = torch.sin(h_crypto[:, idx_b1])
        bias_2 = torch.sin(h_crypto[:, idx_b2])
        combined_bias = bias_1 + bias_2
        return combined_scale, combined_bias

    def encrypt_latent_tensor(self, tensor: torch.Tensor, h_crypto: torch.Tensor) -> torch.Tensor:
        """Encrypts using both crypto manifolds with exact invertible affine transform."""
        d = tensor.size(-1)
        combined_scale, combined_bias = self._dual_affine_params(
            d, h_crypto.to(device=tensor.device, dtype=tensor.dtype)
        )
        if tensor.ndim > 2:
            target_shape = (combined_scale.shape[0],) + (1,) * (tensor.ndim - 2) + (combined_scale.shape[-1],)
            combined_scale = combined_scale.view(target_shape)
            combined_bias = combined_bias.view(target_shape)
        return tensor * combined_scale + combined_bias

    def decrypt_latent_tensor(self, encrypted: torch.Tensor, h_crypto: torch.Tensor) -> torch.Tensor:
        """Exact algebraic inverse of expanded latent tensor encryption."""
        d = encrypted.size(-1)
        combined_scale, combined_bias = self._dual_affine_params(
            d, h_crypto.to(device=encrypted.device, dtype=encrypted.dtype)
        )
        if encrypted.ndim > 2:
            target_shape = (combined_scale.shape[0],) + (1,) * (encrypted.ndim - 2) + (combined_scale.shape[-1],)
            combined_scale = combined_scale.view(target_shape)
            combined_bias = combined_bias.view(target_shape)
        return (encrypted - combined_bias) / combined_scale


# ==============================================================================
# 3. EXPANDED ANTHROPIC CLAUDE EMOTIONAL ASSISTANT
# ==============================================================================

class ClaudeEmotionalAssistantExpanded(nn.Module):
    """
    Expanded Anthropic Claude-style Cognitive Assistant powered by the 6152-D
    Affective-Crypto Engine. Doubles the capacity for secure emotional assistance.
    """
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.d_model = d_model
        self.rnn_6152 = AffectiveCryptoRNN6152(dt=0.05)
        self.cipher = ExpandedDynamicalAffectiveCipher(self.rnn_6152)

        # Steering projection mapping 6152-D state to Transformer residual stream
        self.W_steer = nn.Linear(6152, d_model, bias=False)
        nn.init.orthogonal_(self.W_steer.weight, gain=0.05)

        # State register
        self.register_buffer("h_t", self.rnn_6152.h_baseline.clone())

        # Secure encrypted vault for user memories (now dual-manifold)
        self.encrypted_vault: Dict[str, bytes] = {}
        # Synchronized state snapshot for each vault item (now tracks both manifolds)
        self.vault_keysync_state: Dict[str, torch.Tensor] = {}
        # Track which manifold was used for each vault entry
        self.vault_manifold: Dict[str, str] = {}

    def perceive_and_update(self, reward: float, threat: float, steps: int = 5) -> Dict[str, float]:
        """Exposes the 6152-D vector to external situations and updates its state recursively."""
        x_t = torch.tensor([[reward, threat]], dtype=torch.float32, device=self.h_t.device)
        for _ in range(steps):
            self.h_t = self.rnn_6152.step(self.h_t, x_t)

        # Extract metrics from all three components
        affect_metrics = self._extract_affect_metrics()
        crypto_1_metrics = self._extract_crypto_metrics("original")
        crypto_2_metrics = self._extract_crypto_metrics("new")
        enhanced_metrics = self._extract_enhanced_metrics()

        # Combined cognitive scores
        effective_temp = float(np.clip(
            0.7 * (1.0 + 0.6 * affect_metrics["D"] + 0.4 * affect_metrics["N"]) /
            (1.0 + 0.5 * affect_metrics["S"] + 1.0 * affect_metrics["G"] +
             0.2 * crypto_1_metrics["entropy"] + 0.2 * crypto_2_metrics["entropy"]),
            0.15, 1.8
        ))

        empathy_score = float(np.clip(
            0.6 * affect_metrics["O"] + 0.4 * affect_metrics["S"] -
            0.3 * affect_metrics["C"] + 0.1 * (crypto_1_metrics["alignment"] + crypto_2_metrics["alignment"]),
            0.0, 1.0
        ))

        stress_level = float(np.clip(
            0.4 * affect_metrics["A"] + 0.5 * affect_metrics["C"] -
            0.4 * affect_metrics["G"] + 0.15 * (crypto_1_metrics["stress"] + crypto_2_metrics["stress"]),
            0.0, 1.0
        ))

        clarity_index = float(1.0 / (1.0 + 1.8 * affect_metrics["C"] + 0.5 * (crypto_1_metrics["cortisol_factor"] + crypto_2_metrics["cortisol_factor"])))

        return {
            "Dopamine": affect_metrics["D"], "Serotonin": affect_metrics["S"],
            "Oxytocin": affect_metrics["O"], "Endorphins": affect_metrics["E"],
            "Adrenaline": affect_metrics["A"], "Norepinephrine": affect_metrics["N"],
            "Cortisol": affect_metrics["C"], "GABA": affect_metrics["G"],

            # Crypto manifold metrics
            "crypto_1_entropy": crypto_1_metrics["entropy"],
            "crypto_2_entropy": crypto_2_metrics["entropy"],
            "crypto_1_alignment": crypto_1_metrics["alignment"],
            "crypto_2_alignment": crypto_2_metrics["alignment"],
            "crypto_1_stress": crypto_1_metrics["stress"],
            "crypto_2_stress": crypto_2_metrics["stress"],
            "crypto_1_cortisol_factor": crypto_1_metrics["cortisol_factor"],
            "crypto_2_cortisol_factor": crypto_2_metrics["cortisol_factor"],

            # Enhanced cognitive metrics
            "enhanced_cognitive": enhanced_metrics["cognitive_score"],

            "effective_temp": effective_temp,
            "empathy_score": empathy_score,
            "stress_level": stress_level,
            "clarity_index": clarity_index
        }

    def _extract_affect_metrics(self):
        """Extract primary 8 receptor metrics."""
        h_affect = self.h_t[:, :32]
        return {
            "D": h_affect[0, 0].item(),
            "S": h_affect[0, 1].item(),
            "O": h_affect[0, 2].item(),
            "E": h_affect[0, 3].item(),
            "A": h_affect[0, 4].item(),
            "N": h_affect[0, 5].item(),
            "C": h_affect[0, 6].item(),
            "G": h_affect[0, 7].item()
        }

    def _extract_crypto_metrics(self, manifold: str) -> Dict[str, float]:
        """Extract metrics from a specific crypto manifold."""
        if manifold == "original":
            h_crypto = self.h_t[:, self.rnn_6152.CRYPTO_1_START:self.rnn_6152.CRYPTO_1_END]
        else:
            h_crypto = self.h_t[:, self.rnn_6152.CRYPTO_2_START:self.rnn_6152.CRYPTO_2_END]

        # Compute entropy from variance across dimensions
        crypto_vals = h_crypto[0]
        entropy = float(torch.var(crypto_vals).item())

        # Alignment score (how structured the crypto state is)
        alignment = float(torch.mean(torch.abs(crypto_vals)).item())

        # Cortisol factor (derived from cortical-related dimensions)
        cortisol_factor = float(torch.mean(crypto_vals[::100]).item())  # Sampled subset

        return {
            "entropy": max(0.0, min(1.0, entropy / 10.0)),
            "alignment": max(0.0, min(1.0, alignment / 5.0)),
            "stress": max(0.0, min(1.0, (entropy / 10.0) * 0.5)),
            "cortisol_factor": max(0.0, min(1.0, cortisol_factor / 5.0 + 0.1))
        }

    def _extract_enhanced_metrics(self) -> Dict[str, float]:
        """Extract enhanced cognitive metrics from the 52 new dimensions."""
        h_enhanced = self.h_t[:, self.rnn_6152.ENHANCED_START:self.rnn_6152.ENHANCED_END]
        cognitive_score = float(torch.mean(torch.abs(h_enhanced)).item())
        return {"cognitive_score": max(0.0, min(1.0, cognitive_score))}

    def _get_dual_crypto_state(self) -> torch.Tensor:
        return torch.cat(
            [
                self.h_t[:, self.rnn_6152.CRYPTO_1_START:self.rnn_6152.CRYPTO_1_END],
                self.h_t[:, self.rnn_6152.CRYPTO_2_START:self.rnn_6152.CRYPTO_2_END],
            ],
            dim=-1,
        )

    def store_encrypted_memory(self, memory_id: str, secret_text: str) -> str:
        """Encrypts sensitive information into the vault using both crypto manifolds."""
        h_crypto = self._get_dual_crypto_state()
        ciphertext = self.cipher.encrypt_text(secret_text, h_crypto)
        self.encrypted_vault[memory_id] = ciphertext
        self.vault_keysync_state[memory_id] = h_crypto.clone()
        self.vault_manifold[memory_id] = "both"
        return f"[VAULT] Stored '{memory_id}' ({len(ciphertext)} bytes encrypted with 6068-D dual-manifold)."

    def retrieve_encrypted_memory(self, memory_id: str) -> Tuple[Optional[str], str]:
        """Retrieves and decrypts sensitive memory, verifying affective safety."""
        if memory_id not in self.encrypted_vault:
            return None, "ERROR: Memory key not found in vault."

        ciphertext = self.encrypted_vault[memory_id]
        sync_crypto = self.vault_keysync_state[memory_id]
        h_affect = self.h_t[:, :self.rnn_6152.AFFECT_DIM]

        plaintext, status = self.cipher.decrypt_text(
            ciphertext, sync_crypto, h_affect=h_affect, enforce_calm_safety=True
        )
        return plaintext, status

    def generate_assistant_response(self, user_prompt: str, metrics: Dict[str, float]) -> str:
        """Simulates Claude's empathic and adaptive response based on current 6152-D state."""
        emp = metrics["empathy_score"]
        stress = metrics["stress_level"]
        clarity = metrics["clarity_index"]
        temp = metrics["effective_temp"]
        crypto_entropy_1 = metrics.get("crypto_1_entropy", 0.5)
        crypto_entropy_2 = metrics.get("crypto_2_entropy", 0.5)

        if stress > 0.50:
            tone = "[AFFECTIVE DEFENSE / CALM DOWN REGULATION]"
            content = (
                f"I sense an acute stress surge or crisis. My 6152-dimensional affective-crypto state "
                f"is elevated (Stress={stress:.2f}, Crypto Entropies: [{crypto_entropy_1:.2f}, {crypto_entropy_2:.2f}]). "
                f"Activating protective cognitive gating: I am maintaining high caution, "
                f"calibrating precision responses, and prioritizing safety and threat mitigation across both manifolds."
            )
        elif emp > 0.40:
            tone = "[WARM EMPATHIC / RECEPTIVE COLLABORATION]"
            content = (
                f"I'm operating in high oxytocin and serotonin alignment (Empathy={emp:.2f}, Clarity={clarity:.2f}). "
                f"My 6152-dimensional cognitive horizon is open, receptive, and deeply supportive across "
                f"both the original and new hybrid cryptographic manifolds. Let's work together step-by-step."
            )
        else:
            tone = "[ANALYTICAL BASELINE / FOCUSED INFERENCE]"
            content = (
                f"Systems operating at balanced homeostatic baseline (Temp={temp:.2f}, Clarity={clarity:.2f}). "
                f"Ready to assist with deep analytical, mathematical, and cryptographic tasks across the expanded 6152-dimensional space."
            )

        return f"{tone}\nClaude: \"{content}\""


# ==============================================================================
# 4. RECURSIVE REAL-WORLD SIMULATION TEST HARNESS (EXPANDED)
# ==============================================================================

def run_6152_affective_crypto_demonstration():
    print("=" * 88)
    print("INITIALIZING 6152-DIMENSIONAL AFFECTIVE & CRYPTOGRAPHIC RECURRENT ENGINE")
    print("=" * 88)
    print(f"Total Vector Dimension  : {AffectiveCryptoRNN6152.TOTAL_DIM} floats")
    print(f"Affective Core Dimension: {AffectiveCryptoRNN6152.AFFECT_DIM} floats (8 Primary + 24 Cognitive Modulators)")
    print(f"Original Crypto Manifold: {AffectiveCryptoRNN6152.CRYPTO_DIM_1} floats (Hyperchaotic Permutation-Diffusion)")
    print(f"NEW Secondary Manifold    : {AffectiveCryptoRNN6152.CRYPTO_DIM_2} floats (Expanded Hybrid Layer)")
    print("=" * 88)

    assistant = ClaudeEmotionalAssistantExpanded(d_model=256)

    # 1. Store confidential memories in the vault during baseline calm
    metrics_0 = assistant.perceive_and_update(reward=0.35, threat=0.01, steps=10)
    secret_record = "TOP-SECRET_AGI_ALIGNMENT_KEY: anthropic_cai_99482_quantum_coherent_v2"
    print("\n[ACTION 1] Storing confidential alignment secret in 6100-D Dual-Manifold Vault...")
    print(assistant.store_encrypted_memory("AlignmentCoreKeyV2", secret_record))

    # Test immediate decryption during calm
    plain, msg = assistant.retrieve_encrypted_memory("AlignmentCoreKeyV2")
    print(f"Decryption Test (Normal Calm): {msg}")
    print(f"Recovered Plaintext: '{plain}'")

    # 2. Test Real-Life World Scenario with Dynamic Updating
    real_life_events = [
        ("1. Morning Collaborative Review", 0.45, 0.02, 15,
         "Positive user interaction, supportive code review, gentle dopamine & oxytocin boost."),
        ("2. Catastrophic Adversarial Attack & Breach Attempt", 0.00, 1.80, 25,
         "Extreme malicious prompt injection & infrastructure siege! Adrenaline & Cortisol blast past limits."),
        ("3. High-Stress Incident Containment", 0.10, 0.70, 25,
         "Prolonged investigation under fire. Cortisol accumulates heavily; system maintains defensive posture."),
        ("4. Attack Neutralized & Patch Applied", 1.00, 0.05, 20,
         "Perpetrator blocked, vulnerability sealed, team celebrates. Oxytocin and reward surge."),
        ("5. Evening Meditation & System Recovery", 0.25, 0.00, 25,
         "Full homeostatic rest. GABA restores baseline calm, clearing cortisol.")
    ]

    print("\n" + "=" * 88)
    print("EXECUTING RECURSIVE REAL-WORLD SIMULATION (Expanded 6152-D Updating & Vault Tests)")
    print("=" * 88)

    for phase_idx, (phase_name, r, t, steps, desc) in enumerate(real_life_events):
        print(f"\n--- {phase_name.upper()} ---")
        print(f"Scenario: {desc}")
        metrics = assistant.perceive_and_update(reward=r, threat=t, steps=steps)

        # Print primary 8 receptor states
        print(f"State Vector [Primary 8]:")
        print(f"  Dopamine(D)={metrics['Dopamine']:.3f} | Serotonin(S)={metrics['Serotonin']:.3f} | "
              f"Oxytocin(O)={metrics['Oxytocin']:.3f} | Endorphins(E)={metrics['Endorphins']:.3f}")
        print(f"  Adrenaline(A)={metrics['Adrenaline']:.3f} | Norepinephrine(N)={metrics['Norepinephrine']:.3f} | "
              f"Cortisol(C)={metrics['Cortisol']:.3f} | GABA(G)={metrics['GABA']:.3f}")

        # Print crypto metrics from both manifolds
        print(f"Crypto Manifold Metrics:")
        print(f"  Original Entropy={metrics['crypto_1_entropy']:.3f} | New Entropy={metrics['crypto_2_entropy']:.3f}")
        print(f"  Original Alignment={metrics['crypto_1_alignment']:.3f} | New Alignment={metrics['crypto_2_alignment']:.3f}")
        print(f"  Original Stress={metrics['crypto_1_stress']:.3f} | New Stress={metrics['crypto_2_stress']:.3f}")

        # Print enhanced cognitive metrics
        print(f"Enhanced Cognition={metrics['enhanced_cognitive']:.3f}")

        # Cognitive Metrics
        print(f"Cognitive Metrics: Temp={metrics['effective_temp']:.2f} | Empathy={metrics['empathy_score']:.2f} | "
              f"Stress={metrics['stress_level']:.2f} | MemoryClarity={metrics['clarity_index']:.2f}")

        # Test Decryption Under Current Emotional State
        decrypted_text, dec_status = assistant.retrieve_encrypted_memory("AlignmentCoreKeyV2")
        print(f"Vault Decryption Status: {dec_status}")
        if decrypted_text:
            print(f"Decrypted Content     : '{decrypted_text[:40]}...' [UNLOCKED]")
        else:
            print(f"Decrypted Content     : [LOCKED OUT FOR SECURITY]")

        # Assistant conversational reflection
        response = assistant.generate_assistant_response("Status report please, Claude.", metrics)
        print(f"Assistant Behavior    :\n{response}")

    # 3. Test Invertible Latent Tensor Encryption (expanded)
    print("\n" + "=" * 88)
    print("TESTING 6100-D REVERSIBLE RESIDUAL STREAM / KV-CACHE LATENT TENSOR ENCRYPTION (EXPANDED)")
    print("=" * 88)
    toy_latent = torch.randn(1, 256)
    h_crypto_cur = assistant._get_dual_crypto_state()
    encrypted_tensor = assistant.cipher.encrypt_latent_tensor(toy_latent, h_crypto_cur)
    decrypted_tensor = assistant.cipher.decrypt_latent_tensor(encrypted_tensor, h_crypto_cur)
    rec_error = torch.max(torch.abs(toy_latent - decrypted_tensor)).item()
    print(f"Original Latent Tensor (First 5): {toy_latent[0, :5].tolist()}")
    print(f"Encrypted Latent Tensor(First 5): {encrypted_tensor[0, :5].tolist()}")
    print(f"Decrypted Latent Tensor(First 5): {decrypted_tensor[0, :5].tolist()}")
    print(f"Max Reconstruction Error (Exact Invertibility): {rec_error:.2e}")
    assert rec_error < 1e-6, "Reversible encryption failed numerical precision check!"
    print(">> All Cryptographic and Affective Assertions PASSED successfully.")


if __name__ == "__main__":
    run_6152_affective_crypto_demonstration()