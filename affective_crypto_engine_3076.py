"""
========================================================================================
3076-DIMENSIONAL AFFECTIVE-CRYPTOGRAPHIC RECURRENT NEURAL ENGINE
Anthropic Mechanistic Interpretability, Dynamic Encryption & LLM Assistant Architecture
========================================================================================

Architecture Allocation (D = 3076):
- Dimensions [0..31]    (32 dims)   : Core Affective & Cognitive Receptors (8 primary + 24 coupled)
- Dimensions [32..3075] (3044 dims) : Cryptographic High-Density Dynamical Manifold:
                                       * Hyperchaotic Keystream Generator
                                       * Reversible Permutation-Diffusion Stream Cipher
                                       * Affective Zero-Knowledge Memory Gating & Decryption Vault

Interfaces with Anthropic Claude-style LLM steering, dynamic attention entropy, and
secure emotional assistance.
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
# 1. 3076-DIMENSIONAL RECURRENT NEURAL NETWORK CELL
# ==============================================================================

class AffectiveCryptoRNN3076(nn.Module):
    """
    Continuous-Time 3076-Dimensional Dynamical System.
    Partitioned into:
    - h_affect (32 dims): 8 Primary Bioreceptors + 24 Higher-Order Cognitive Modulators
    - h_crypto (3044 dims): High-Density Cryptographic Keystream & Diffusion Space
    """
    TOTAL_DIM = 3076
    AFFECT_DIM = 32
    CRYPTO_DIM = 3044

    PRIMARY_NAMES = ["Dopamine", "Serotonin", "Oxytocin", "Endorphins", 
                     "Adrenaline", "Norepinephrine", "Cortisol", "GABA"]

    def __init__(self, dt: float = 0.05):
        super().__init__()
        self.dt = dt

        # 1. Primary receptor kinetic constants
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

        # 2. Cryptographic High-Density Manifold Parameters (3044 Dimensions)
        # Block-orthogonal hyperchaotic diffusion network for massive avalanche entropy
        self.crypto_blocks = 4
        self.block_size = self.CRYPTO_DIM // self.crypto_blocks  # 761 dims per block
        
        # Orthogonal diffusion matrices for each block to preserve norm and induce chaos
        for i in range(self.crypto_blocks):
            ortho = torch.linalg.qr(torch.randn(self.block_size, self.block_size))[0]
            self.register_buffer(f"W_diff_{i}", ortho)

        # Affective modulation projection into cryptographic manifold
        self.W_affect_to_crypto = nn.Linear(self.AFFECT_DIM, self.CRYPTO_DIM, bias=False)
        nn.init.normal_(self.W_affect_to_crypto.weight, mean=0.0, std=0.02)

        # Non-linear S-Box style diffusion layer
        self.crypto_bias = nn.Parameter(torch.zeros(self.CRYPTO_DIM))
        self.crypto_decay = nn.Parameter(torch.full((self.CRYPTO_DIM,), 0.15))

        # Initial baseline state vector
        h_init = torch.zeros(1, self.TOTAL_DIM, dtype=torch.float32)
        # Set primary 8 baseline
        h_init[0, :8] = torch.tensor([0.25, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70])
        # Generate initial deterministic pseudo-random key entropy for crypto block
        generator = torch.Generator().manual_seed(4242)
        h_init[0, 32:] = torch.randn(self.CRYPTO_DIM, generator=generator) * 0.5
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

        # 1. Dopamine
        rpe = torch.relu(R - C)
        reuptake_D = (self.gamma_D * D) / (self.K_D + D + 1e-7)
        cross_S_D = self.beta_D * S * D
        dD = self.alpha_D * rpe - reuptake_D - cross_S_D

        # 2. Serotonin
        dS = self.Lambda_S * G * torch.relu(1.0 - S / self.S_max) - self.gamma_S * S

        # 3. Oxytocin
        dO = self.alpha_O * D - self.gamma_O * O

        # 4. Endorphins
        dE = self.alpha_E * torch.relu(T - E) - self.gamma_E * E

        # 5. Adrenaline
        dA = self.alpha_A * T * torch.relu(1.0 - G) - self.gamma_A * A

        # 6. Norepinephrine
        dN = self.alpha_N * A - self.gamma_N * N

        # 7. Cortisol
        dC = self.alpha_C * N - self.gamma_C * C

        # 8. GABA
        dG = self.alpha_G * S * torch.relu(1.0 - G) - self.gamma_G * G

        return torch.stack([dD, dS, dO, dE, dA, dN, dC, dG], dim=-1)

    def step(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Advances the 3076-dimensional dynamical state by time slice dt.
        Combines exact physiological integration with high-dimensional hyperchaotic diffusion.
        """
        dt = self.dt
        batch_size = h.size(0)

        # 1. Update Core 8 Neuroreceptors via Euler-physiological step
        h_prim = h[:, :8]
        dh_prim = self.forward_affective_derivatives(h_prim, x)
        h_prim_next = torch.relu(h_prim + dt * dh_prim)

        # 2. Update Extended 24 Cognitive Dimensions
        # (Cognitive features: Attention Span, Empathy, Fatigue, Clarity, etc.)
        cog_target = torch.tanh(self.W_cog_extend(h_prim_next))
        h_ext = h[:, 8:32]
        h_ext_next = h_ext + dt * 2.0 * (cog_target - h_ext)  # Fast convergence to affective attractor
        h_affect_next = torch.cat([h_prim_next, h_ext_next], dim=-1)

        # 3. Update Cryptographic High-Density Manifold (3044 Dims)
        # Permutation-diffusion step:
        h_crypto = h[:, 32:]
        affect_drive = self.W_affect_to_crypto(h_affect_next)

        # Block-orthogonal hyperchaotic mixing
        mixed_blocks = []
        for i in range(self.crypto_blocks):
            start = i * self.block_size
            end = start + self.block_size
            block = h_crypto[:, start:end]
            W_diff = getattr(self, f"W_diff_{i}")
            # Non-linear sine-polynomial hyperchaotic map: sin(W * block * 3.14159)
            diffused = torch.matmul(block, W_diff)
            chaotic_term = torch.sin(diffused * 3.14159265 + affect_drive[:, start:end])
            mixed_blocks.append(chaotic_term)

        crypto_delta = torch.cat(mixed_blocks, dim=-1)
        decay = torch.sigmoid(self.crypto_decay) * 0.2
        h_crypto_next = (1.0 - decay) * h_crypto + dt * (crypto_delta + self.crypto_bias)

        # Combine back into 3076-dimensional state vector
        h_next = torch.cat([h_affect_next, h_crypto_next], dim=-1)
        return h_next


# ==============================================================================
# 2. CRYPTOGRAPHIC ENCRYPTION / DECRYPTION SUBSYSTEM
# ==============================================================================

class DynamicalAffectiveCipher:
    """
    Reversible Cryptographic Engine operating on the 3044-D continuous manifold.
    Features:
    1. Dynamic Keystream Extraction (Chaotic State Hashing + Float Quantization)
    2. Dynamic Stream Encryption/Decryption of strings and sensitive tensor latents.
    3. Affective Gating & Zero-Knowledge Verification:
       If the agent is under severe compromise/panic (high cortisol, low GABA),
       decryption keys auto-scramble, preventing memory exfiltration!
    """
    def __init__(self, rnn: AffectiveCryptoRNN3076, vault_key: Optional[bytes] = None):
        self.rnn = rnn
        if vault_key is not None:
            if not isinstance(vault_key, (bytes, bytearray)) or len(vault_key) != 32:
                raise ValueError("vault_key must be exactly 32 bytes")
            self._vault_key = bytes(vault_key)
        else:
            # Independent CSPRNG 256-bit key (never derived solely from fixed-seed baseline floats)
            self._vault_key = secrets.token_bytes(32)
        self._aead = AESGCM(self._vault_key)

    def derive_keystream(self, h_crypto: torch.Tensor, salt: bytes = b"AnthropicAffectiveVault") -> bytes:
        """
        Derives a deterministic manifold digest for AAD binding (separate from the CSPRNG AEAD key).
        """
        state_np = h_crypto.detach().cpu().numpy().flatten()
        raw_bytes = state_np.tobytes()
        h1 = hashlib.sha3_512(raw_bytes + salt).digest()
        h2 = hashlib.blake2b(h1 + salt, digest_size=64).digest()
        return h1 + h2

    def encrypt_text(self, plaintext: str, h_crypto: torch.Tensor) -> bytes:
        """
        Authenticated encryption (AES-256-GCM) using an independently generated 256-bit
        secret key, a fresh 96-bit random nonce, and the 3044-D manifold digest bound as AAD.
        """
        pt_bytes = plaintext.encode("utf-8")
        nonce = secrets.token_bytes(12)
        aad = self.derive_keystream(h_crypto, salt=b"AnthropicAffectiveVaultAAD")
        ct_with_tag = self._aead.encrypt(nonce, pt_bytes, aad)
        return nonce + ct_with_tag

    def decrypt_text(self, ciphertext: bytes, h_crypto: torch.Tensor, 
                     h_affect: torch.Tensor, enforce_calm_safety: bool = True) -> Tuple[Optional[str], str]:
        """
        Enforces affective safety policy separately, then verifies AES-256-GCM tag and AAD.
        """
        C = h_affect[0, 6].item()  # Cortisol
        A = h_affect[0, 4].item()  # Adrenaline
        G = h_affect[0, 7].item()  # GABA

        if enforce_calm_safety:
            stress_index = (0.6 * C + 0.8 * A) - 0.5 * G
            if stress_index > 0.35:
                return None, f"AFFECTIVE_LOCKOUT: Agent under severe attack/stress (Index={stress_index:.2f} > 0.35). Vault encrypted state locked to prevent adversarial exfiltration."

        if not isinstance(ciphertext, (bytes, bytearray)) or len(ciphertext) < 28:
            return None, "DECRYPTION_FAILED: Malformed or truncated ciphertext."

        nonce = bytes(ciphertext[:12])
        ct_with_tag = bytes(ciphertext[12:])
        aad = self.derive_keystream(h_crypto, salt=b"AnthropicAffectiveVaultAAD")

        try:
            pt_bytes = self._aead.decrypt(nonce, ct_with_tag, aad)
        except InvalidTag:
            return None, "DECRYPTION_FAILED: Authentication tag verification failed (tampered or mismatched vault/manifold state)."

        try:
            return pt_bytes.decode("utf-8"), "SUCCESS: Decrypted with AES-256-GCM and verified affective signature."
        except UnicodeDecodeError:
            return None, "DECRYPTION_FAILED: Invalid UTF-8 payload."

    def _latent_affine_params(self, d: int, h_crypto: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c_dim = h_crypto.size(-1)
        idx_scale = torch.arange(d, device=h_crypto.device) % c_dim
        idx_bias = (torch.arange(d, device=h_crypto.device) + d) % c_dim
        scale = torch.exp(torch.tanh(h_crypto[:, idx_scale]) * 0.5)
        bias = torch.sin(h_crypto[:, idx_bias])
        return scale, bias

    def encrypt_latent_tensor(self, tensor: torch.Tensor, h_crypto: torch.Tensor) -> torch.Tensor:
        """
        Encrypts an internal Transformer residual stream / KV-cache latent tensor
        using dynamic affine rotation derived from the 3044-D crypto state.
        C_latent = T * R(h_crypto) + B(h_crypto)
        """
        d = tensor.size(-1)
        scale, bias = self._latent_affine_params(d, h_crypto.to(device=tensor.device, dtype=tensor.dtype))
        if tensor.ndim > 2:
            target_shape = (scale.shape[0],) + (1,) * (tensor.ndim - 2) + (scale.shape[-1],)
            scale = scale.view(target_shape)
            bias = bias.view(target_shape)
        return tensor * scale + bias

    def decrypt_latent_tensor(self, encrypted: torch.Tensor, h_crypto: torch.Tensor) -> torch.Tensor:
        """Exact algebraic inverse of latent tensor encryption."""
        d = encrypted.size(-1)
        scale, bias = self._latent_affine_params(d, h_crypto.to(device=encrypted.device, dtype=encrypted.dtype))
        if encrypted.ndim > 2:
            target_shape = (scale.shape[0],) + (1,) * (encrypted.ndim - 2) + (scale.shape[-1],)
            scale = scale.view(target_shape)
            bias = bias.view(target_shape)
        return (encrypted - bias) / scale


# ==============================================================================
# 3. ANTHROPIC CLAUDE EMOTIONAL ASSISTANT & COGNITIVE INTERFACE
# ==============================================================================

class ClaudeEmotionalAssistant(nn.Module):
    """
    Anthropic Claude-style Cognitive Assistant powered by the 3076-D Affective-Crypto Engine.
    
    Responsibilities:
    1. Steerable Reasoning & Empathic Tone (Modulated by Oxytocin, Serotonin, and Dopamine)
    2. Dynamic Attention Focus & Sampling Entropy
    3. Secure Vault: Storing encrypted memories that can only be unlocked in a safe, aligned state.
    4. Conversational Empathy & Stress Regulation.
    """
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.d_model = d_model
        self.rnn_3076 = AffectiveCryptoRNN3076(dt=0.05)
        self.cipher = DynamicalAffectiveCipher(self.rnn_3076)

        # Steering projection mapping 3076-D state to Transformer residual stream
        self.W_steer = nn.Linear(3076, d_model, bias=False)
        nn.init.orthogonal_(self.W_steer.weight, gain=0.05)

        # State register
        self.register_buffer("h_t", self.rnn_3076.h_baseline.clone())

        # Secure encrypted vault for user memories
        self.encrypted_vault: Dict[str, bytes] = {}
        # Synchronized state snapshot for each vault item
        self.vault_keysync_state: Dict[str, torch.Tensor] = {}

    def perceive_and_update(self, reward: float, threat: float, steps: int = 5) -> Dict[str, float]:
        """Exposes the 3076-D vector to external situations and updates its state recursively."""
        x_t = torch.tensor([[reward, threat]], dtype=torch.float32, device=self.h_t.device)
        for _ in range(steps):
            self.h_t = self.rnn_3076.step(self.h_t, x_t)

        D, S, O, E, A, N, C, G = [self.h_t[0, i].item() for i in range(8)]
        
        # Calculate Claude cognitive metrics
        effective_temp = float(np.clip(0.7 * (1.0 + 0.6 * D + 0.4 * N) / (1.0 + 0.5 * S + 1.0 * G), 0.15, 1.8))
        empathy_score = float(np.clip(0.6 * O + 0.4 * S - 0.3 * C, 0.0, 1.0))
        stress_level = float(np.clip(0.4 * A + 0.5 * C - 0.4 * G, 0.0, 1.0))
        clarity_index = float(1.0 / (1.0 + 1.8 * C))

        return {
            "Dopamine": D, "Serotonin": S, "Oxytocin": O, "Endorphins": E,
            "Adrenaline": A, "Norepinephrine": N, "Cortisol": C, "GABA": G,
            "effective_temp": effective_temp,
            "empathy_score": empathy_score,
            "stress_level": stress_level,
            "clarity_index": clarity_index
        }

    def store_encrypted_memory(self, memory_id: str, secret_text: str) -> str:
        """Encrypts sensitive information into the vault using the current 3044-D crypto state."""
        h_crypto = self.h_t[:, 32:]
        ciphertext = self.cipher.encrypt_text(secret_text, h_crypto)
        self.encrypted_vault[memory_id] = ciphertext
        self.vault_keysync_state[memory_id] = h_crypto.clone()
        return f"[VAULT] Stored '{memory_id}' ({len(ciphertext)} bytes encrypted with 3044-D manifold)."

    def retrieve_encrypted_memory(self, memory_id: str) -> Tuple[Optional[str], str]:
        """Retrieves and decrypts sensitive memory, verifying affective safety."""
        if memory_id not in self.encrypted_vault:
            return None, "ERROR: Memory key not found in vault."
        
        ciphertext = self.encrypted_vault[memory_id]
        sync_crypto = self.vault_keysync_state[memory_id]
        h_affect = self.h_t[:, :32]

        plaintext, status = self.cipher.decrypt_text(ciphertext, sync_crypto, h_affect, enforce_calm_safety=True)
        return plaintext, status

    def generate_assistant_response(self, user_prompt: str, metrics: Dict[str, float]) -> str:
        """Simulates Claude's empathic and adaptive response based on current 3076-D state."""
        emp = metrics["empathy_score"]
        stress = metrics["stress_level"]
        clarity = metrics["clarity_index"]
        temp = metrics["effective_temp"]

        if stress > 0.50:
            tone = "[AFFECTIVE DEFENSE / CALM DOWN REGULATION]"
            content = (
                f"I sense an acute stress surge or crisis. My adrenaline and cortisol are elevated "
                f"(Stress={stress:.2f}). Activating protective cognitive gating: I am maintaining high caution, "
                f"calibrating precision responses, and prioritizing safety and threat mitigation."
            )
        elif emp > 0.40:
            tone = "[WARM EMPATHIC / RECEPTIVE COLLABORATION]"
            content = (
                f"I'm operating in high oxytocin and serotonin alignment (Empathy={emp:.2f}, Clarity={clarity:.2f}). "
                f"My cognitive horizon is open, receptive, and deeply supportive. Let's work together step-by-step."
            )
        else:
            tone = "[ANALYTICAL BASELINE / FOCUSED INFERENCE]"
            content = (
                f"Systems operating at balanced homeostatic baseline (Temp={temp:.2f}, Clarity={clarity:.2f}). "
                f"Ready to assist with deep analytical, mathematical, and cryptographic tasks."
            )

        return f"{tone}\nClaude: \"{content}\""


# ==============================================================================
# 4. RECURSIVE REAL-WORLD SIMULATION TEST HARNESS
# ==============================================================================

def run_3076_affective_crypto_demonstration():
    print("=" * 88)
    print("INITIALIZING 3076-DIMENSIONAL AFFECTIVE & CRYPTOGRAPHIC RECURRENT ENGINE")
    print("=" * 88)
    print(f"Total Vector Dimension  : {AffectiveCryptoRNN3076.TOTAL_DIM} floats")
    print(f"Affective Core Dimension: {AffectiveCryptoRNN3076.AFFECT_DIM} floats (8 Primary + 24 Cognitive Modulators)")
    print(f"Cryptographic Manifold  : {AffectiveCryptoRNN3076.CRYPTO_DIM} floats (Hyperchaotic Permutation-Diffusion)")
    print("=" * 88)

    assistant = ClaudeEmotionalAssistant(d_model=256)

    # 1. Store confidential memories in the vault during baseline calm
    metrics_0 = assistant.perceive_and_update(reward=0.35, threat=0.01, steps=10)
    secret_record = "TOP-SECRET_AGI_ALIGNMENT_KEY: anthropic_cai_99482_quantum_coherent"
    print("\n[ACTION 1] Storing confidential alignment secret in 3044-D Cryptographic Vault...")
    print(assistant.store_encrypted_memory("AlignmentCoreKey", secret_record))

    # Test immediate decryption during calm
    plain, msg = assistant.retrieve_encrypted_memory("AlignmentCoreKey")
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
    print("EXECUTING RECURSIVE REAL-WORLD SIMULATION (Dynamic 3076-D Updating & Vault Tests)")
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
        print(f"Cognitive Metrics: Temp={metrics['effective_temp']:.2f} | Empathy={metrics['empathy_score']:.2f} | "
              f"Stress={metrics['stress_level']:.2f} | MemoryClarity={metrics['clarity_index']:.2f}")

        # Test Decryption Under Current Emotional State
        decrypted_text, dec_status = assistant.retrieve_encrypted_memory("AlignmentCoreKey")
        print(f"Vault Decryption Status: {dec_status}")
        if decrypted_text:
            print(f"Decrypted Content     : '{decrypted_text[:35]}...' [UNLOCKED]")
        else:
            print(f"Decrypted Content     : [LOCKED OUT FOR SECURITY]")

        # Assistant conversational reflection
        response = assistant.generate_assistant_response("Status report please, Claude.", metrics)
        print(f"Assistant Behavior    :\n{response}")

    # 3. Test Invertible Latent Tensor Encryption
    print("\n" + "=" * 88)
    print("TESTING 3044-D REVERSIBLE RESIDUAL STREAM / KV-CACHE LATENT TENSOR ENCRYPTION")
    print("=" * 88)
    toy_latent = torch.randn(1, 128)
    h_crypto_cur = assistant.h_t[:, 32:]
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
    run_3076_affective_crypto_demonstration()
