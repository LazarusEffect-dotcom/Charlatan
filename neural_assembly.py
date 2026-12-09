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

    def __init__(self, dll_path: Optional[str] = None):
        if dll_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            dll_path = os.path.join(base_dir, "neural_core.dll")
        
        self.lib = None
        self.backend = "python"
        self.dll_path = dll_path

        # The native DLL is an optional acceleration path. It is Windows-only
        # in this distribution, so keep the application functional on Linux,
        # macOS, and Windows installations where the DLL is unavailable.
        if os.path.exists(dll_path):
            try:
                self.lib = ctypes.CDLL(dll_path)
                self.backend = "native"
            except (OSError, AttributeError) as exc:
                print(f"[NeuralAssembly] Native core unavailable; using Python ODE fallback: {exc}")

        if self.lib is None:
            print("[NeuralAssembly] Using portable Python receptor integrator.")
            self.default_weights = np.array([
                1.20, 0.70, 0.80, 0.20, 0.80, 0.25, 1.50, 0.50,
                2.20, 1.10, 1.10, 0.60, 0.40, 0.12, 1.10, 0.30
            ], dtype=np.float64)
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
        h_arr = np.ascontiguousarray(h, dtype=np.float64)
        x_arr = np.ascontiguousarray(x, dtype=np.float64)
        w_arr = np.ascontiguousarray(weights if weights is not None else self.default_weights, dtype=np.float64)

        if self.lib is None:
            # RK4 integration of the project's documented eight-receptor ODE.
            # Weight pairs are [gain, decay/cross-coupling] in D,S,O,E,A,N,C,G order.
            def derivative(state):
                D, S, O, E, A, N, C, G = state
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
        Executes an entire sequence of inputs at native assembly speed.
        Returns (final_state, trajectory)
        """
        steps = len(x_sequence)
        h_state = np.ascontiguousarray(h_init.copy(), dtype=np.float64)
        x_seq = np.ascontiguousarray(x_sequence, dtype=np.float64)
        w_arr = np.ascontiguousarray(weights if weights is not None else self.default_weights, dtype=np.float64)

        # Track trajectory step-by-step
        trajectory = np.zeros((steps, 8), dtype=np.float64)
        for i in range(steps):
            self.lib.update_all_receptors_cell(
                h_state.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                x_seq[i].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_double(dt)
            )
            trajectory[i] = h_state.copy()

        return h_state, trajectory

    def step_torch(self, h_tensor: torch.Tensor, x_tensor: torch.Tensor, dt: float = 0.05) -> torch.Tensor:
        """PyTorch wrapper for assembly step."""
        is_cuda = h_tensor.is_cuda
        h_np = h_tensor.detach().cpu().numpy().astype(np.float64)
        x_np = x_tensor.detach().cpu().numpy().astype(np.float64)

        if h_np.ndim == 1:
            h_out = self.step(h_np, x_np, dt)
        else:
            # Batch update
            batch_size = h_np.shape[0]
            h_out = np.zeros_like(h_np)
            for b in range(batch_size):
                h_out[b] = self.step(h_np[b], x_np[b], dt)

        out_tensor = torch.from_numpy(h_out).to(h_tensor.dtype)
        return out_tensor.cuda() if is_cuda else out_tensor
