"""
Assembly x86-64 SIMD Engine Bridge
Provides high-performance C-types interface to neural_core.dll compiled from neural.s.
Supports single-step updates and batched vector sequence processing.
"""

import os
import ctypes
import numpy as np
import torch
from typing import Optional, Tuple

class AssemblyReceptorEngine:
    _instance: Optional['AssemblyReceptorEngine'] = None

    def __init__(self, dll_path: Optional[str] = None, use_native_dll: bool = False):
        if dll_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            dll_path = os.path.join(base_dir, "neural_core.dll")
        
        self.lib = None
        self.backend = "python"
        self.dll_path = dll_path

        # Default 16-element weight vector matching the mathematical parameters
        self.default_weights = np.array([
            1.20, 0.70,   # alpha_D, beta_D
            0.80, 0.20,   # Lambda_S, gamma_S
            0.80, 0.25,   # alpha_O, gamma_O
            1.50, 0.50,   # alpha_E, gamma_E
            2.20, 1.10,   # alpha_A, gamma_A
            1.10, 0.60,   # alpha_N, gamma_N
            0.40, 0.12,   # alpha_C, gamma_C
            1.10, 0.30    # alpha_G, gamma_G
        ], dtype=np.float64)

        # Portable RK4 integration is the default so Windows/Linux/macOS, CPU/GPU,
        # and differentiable autograd all execute the exact same 8-receptor ODE
        # (including Michaelis-Menten dopamine reuptake). The legacy Windows DLL
        # remains opt-in via use_native_dll=True.
        if use_native_dll and os.path.exists(dll_path):
            try:
                self.lib = ctypes.CDLL(dll_path)
                self.backend = "native"
            except (OSError, AttributeError) as exc:
                print(f"[NeuralAssembly] Native core unavailable; using Python ODE fallback: {exc}")

        if self.lib is None:
            return

        # void update_all_receptors_cell(double* h_t, const double* weights, const double* x_t, double dt);
        self.lib.update_all_receptors_cell.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double
        ]
        self.lib.update_all_receptors_cell.restype = None

        # void update_all_receptors_sequence(double* h_state, const double* weights, const double* x_seq, int steps, double dt);
        self.lib.update_all_receptors_sequence.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_double
        ]
        self.lib.update_all_receptors_sequence.restype = None

    @classmethod
    def get_instance(cls) -> 'AssemblyReceptorEngine':
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def step(self, h: np.ndarray, x: np.ndarray, dt: float = 0.05, weights: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Executes a single continuous step via x86-64 SSE SIMD assembly.
        h: array of shape (8,) [D, S, O, E, A, N, C, G]
        x: array of shape (2,) [R, T]
        """
        h_arr = np.ascontiguousarray(h, dtype=np.float64).copy()
        x_arr = np.ascontiguousarray(x, dtype=np.float64)
        w_arr = np.ascontiguousarray(weights if weights is not None else self.default_weights, dtype=np.float64)
        if h_arr.shape != (8,):
            raise ValueError(f"Expected h shape (8,), got {h_arr.shape}")
        if x_arr.shape != (2,):
            raise ValueError(f"Expected x shape (2,), got {x_arr.shape}")
        if w_arr.shape != (16,):
            raise ValueError(f"Expected weights shape (16,), got {w_arr.shape}")

        if self.lib is None:
            # RK4 integration of the project's documented eight-receptor ODE.
            # Weight pairs are [gain, decay/cross-coupling] in D,S,O,E,A,N,C,G order.
            def derivative(state):
                D, S, O, E, A, N, C, G = state
                D = max(0.0, float(D))
                R, T = x_arr[:2]
                aD, bD, lS, gS, aO, gO, aE, gE, aA, gA, aN, gN, aC, gC, aG, gG = w_arr
                dD = aD * max(0.0, R - C) - (0.50 * D) / (0.40 + D + 1e-7) - bD * S * D
                dS = lS * G * max(0.0, 1.0 - S) - gS * S
                dO = aO * D - gO * O
                dE = aE * max(0.0, T - E) - gE * E
                dA = aA * T * max(0.0, 1.0 - G) - gA * A
                dN = aN * A - gN * N
                dC = aC * N - gC * C
                dG = aG * S * max(0.0, 1.0 - G) - gG * G
                return np.asarray([dD, dS, dO, dE, dA, dN, dC, dG], dtype=np.float64)

            k1 = derivative(h_arr)
            k2 = derivative(h_arr + 0.5 * dt * k1)
            k3 = derivative(h_arr + 0.5 * dt * k2)
            k4 = derivative(h_arr + dt * k3)
            return np.maximum(h_arr + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4), 0.0)

        self.lib.update_all_receptors_cell(
            h_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(dt)
        )
        return h_arr

    def step_sequence(self, h_init: np.ndarray, x_sequence: np.ndarray, dt: float = 0.05, weights: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Executes an entire sequence of inputs via native SIMD DLL or portable Python RK4 fallback.
        Returns (final_state, trajectory)
        """
        steps = len(x_sequence)
        h_state = np.ascontiguousarray(h_init.copy(), dtype=np.float64)
        x_seq = np.ascontiguousarray(x_sequence, dtype=np.float64)
        w_arr = np.ascontiguousarray(weights if weights is not None else self.default_weights, dtype=np.float64)

        trajectory = np.zeros((steps, 8), dtype=np.float64)
        for i in range(steps):
            h_state = self.step(h_state, x_seq[i], dt=dt, weights=w_arr)
            trajectory[i] = h_state.copy()

        return h_state, trajectory

    def step_torch_differentiable(
        self,
        h_tensor: torch.Tensor,
        x_tensor: torch.Tensor,
        dt: float = 0.05,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pure-PyTorch differentiable RK4 ODE integrator supporting CPU/GPU and autograd."""
        squeeze = h_tensor.ndim == 1
        h = h_tensor.unsqueeze(0) if squeeze else h_tensor
        x = x_tensor.unsqueeze(0) if x_tensor.ndim == 1 else x_tensor
        if x.size(0) == 1 and h.size(0) > 1:
            x = x.expand(h.size(0), -1)
        elif x.size(0) != h.size(0):
            raise ValueError(f"Mismatched batch sizes: h has {h.size(0)}, x has {x.size(0)}")
        orig_dtype = h.dtype
        h_f = h.float()
        x_f = x.float()
        if weights is None:
            w = torch.as_tensor(self.default_weights, dtype=torch.float32, device=h.device)
        else:
            w = weights.to(device=h.device, dtype=torch.float32)
        if w.shape != (16,):
            raise ValueError(f"Expected weights shape (16,), got {tuple(w.shape)}")

        aD, bD, lS, gS, aO, gO, aE, gE, aA, gA, aN, gN, aC, gC, aG, gG = torch.unbind(w, dim=0)
        R = x_f[:, 0]
        T = x_f[:, 1]

        def derivative(state: torch.Tensor) -> torch.Tensor:
            D, S, O, E, A, N, C, G = torch.unbind(state, dim=-1)
            D_pos = torch.clamp(D, min=0.0)
            dD = aD * torch.relu(R - C) - (0.50 * D_pos) / (0.40 + D_pos + 1e-7) - bD * S * D_pos
            dS = lS * G * torch.relu(1.0 - S) - gS * S
            dO = aO * D_pos - gO * O
            dE = aE * torch.relu(T - E) - gE * E
            dA = aA * T * torch.relu(1.0 - G) - gA * A
            dN = aN * A - gN * N
            dC = aC * N - gC * C
            dG = aG * S * torch.relu(1.0 - G) - gG * G
            return torch.stack([dD, dS, dO, dE, dA, dN, dC, dG], dim=-1)

        k1 = derivative(h_f)
        k2 = derivative(h_f + 0.5 * dt * k1)
        k3 = derivative(h_f + 0.5 * dt * k2)
        k4 = derivative(h_f + dt * k3)
        out = torch.clamp(h_f + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), min=0.0).to(orig_dtype)
        return out.squeeze(0) if squeeze else out

    def step_torch(
        self,
        h_tensor: torch.Tensor,
        x_tensor: torch.Tensor,
        dt: float = 0.05,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """PyTorch wrapper for receptor ODE step (preserves autograd when gradients are required)."""
        needs_grad = (
            torch.is_grad_enabled()
            and (
                h_tensor.requires_grad
                or x_tensor.requires_grad
                or (weights is not None and weights.requires_grad)
            )
        )
        if needs_grad or h_tensor.is_cuda:
            return self.step_torch_differentiable(h_tensor, x_tensor, dt=dt, weights=weights)

        h_np = h_tensor.detach().cpu().numpy().astype(np.float64)
        x_np = x_tensor.detach().cpu().numpy().astype(np.float64)
        w_np = weights.detach().cpu().numpy().astype(np.float64) if weights is not None else None

        if h_np.ndim == 1:
            x_1d = x_np[0] if x_np.ndim == 2 and x_np.shape[0] == 1 else x_np
            h_out = self.step(h_np, x_1d, dt, weights=w_np)
        else:
            batch_size = h_np.shape[0]
            if x_np.ndim == 1:
                x_batch = np.broadcast_to(x_np, (batch_size, x_np.shape[0]))
            elif x_np.shape[0] == 1 and batch_size > 1:
                x_batch = np.broadcast_to(x_np, (batch_size, x_np.shape[1]))
            elif x_np.shape[0] == batch_size:
                x_batch = x_np
            else:
                raise ValueError(f"Mismatched batch sizes: h has {batch_size}, x has {x_np.shape[0]}")
            h_out = np.zeros_like(h_np)
            for b in range(batch_size):
                h_out[b] = self.step(h_np[b], x_batch[b], dt, weights=w_np)

        return torch.from_numpy(h_out).to(device=h_tensor.device, dtype=h_tensor.dtype)
