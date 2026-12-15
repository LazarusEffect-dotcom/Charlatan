"""
Self-Updating Stateful Emotional Engine
Maintains an active, persistent, non-linear neurochemical state vector.
Updates in real-time based on external words, inputs, and dialogue using the
x86-64 SSE SIMD assembly kernel (neural_core.dll).
Calculates live trajectory shifts, biological homeostatic recovery, and LLM steering.
"""

import os
import sys
import json
import tempfile
import time
import math
import numpy as np
import torch
from typing import Dict, Any, List, Optional, Tuple

from neural_assembly import AssemblyReceptorEngine
from nsfw_constitutional_guard import NSFWConstitutionalGuard
from semantic_affect_parser import SemanticWordUnderstandingParser

STATE_FILE = "live_emotional_state.json"

class SelfUpdatingEmotionalEngine:
    RECEPTOR_NAMES = [
        "Dopamine", "Serotonin", "Oxytocin", "Endorphins",
        "Adrenaline", "Norepinephrine", "Cortisol", "GABA"
    ]
    RECEPTOR_SYMBOLS = ["D", "S", "O", "E", "A", "N", "C", "G"]

    def __init__(self, persistence_file: str = STATE_FILE, dt: float = 0.05):
        self.persistence_file = persistence_file
        self.dt = dt
        self.parser = SemanticWordUnderstandingParser()
        self.assembly_engine = AssemblyReceptorEngine.get_instance()

        # Baseline resting equilibrium (homeostasis in a calm, safe environment)
        self.h_baseline = np.array([0.22, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70], dtype=np.float64)
        
        # Current active state
        self.step_counter = 0
        self.h = self.load_state_or_baseline()

        # Previous state for delta / trajectory momentum tracking
        self.h_prev = self.h.copy()
        self.interaction_history: List[Dict[str, Any]] = []

    def load_state_or_baseline(self) -> np.ndarray:
        """Loads persistent live state from disk if available, otherwise resets to baseline."""
        if os.path.exists(self.persistence_file):
            try:
                with open(self.persistence_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if "h_state" in data and len(data["h_state"]) == 8:
                        self.step_counter = int(data.get("step_counter", data.get("step_count", 0)))
                        return np.array(data["h_state"], dtype=np.float64)
            except Exception:
                pass
        return self.h_baseline.copy()

    def save_state(self):
        """Persists current emotional state to disk atomically."""
        data = {
            "timestamp": time.time(),
            "step_counter": self.step_counter,
            "step_count": self.step_counter,
            "h_state": self.h.tolist(),
            "receptors": {name: float(self.h[i]) for i, name in enumerate(self.RECEPTOR_NAMES)},
            "cognitive_steering": self.get_cognitive_steering()
        }
        dest_dir = os.path.dirname(os.path.abspath(self.persistence_file)) or "."
        os.makedirs(dest_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".state_", suffix=".tmp", dir=dest_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_path, self.persistence_file)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    def reset_to_homeostasis(self):
        """Resets the emotional system to physiological resting equilibrium."""
        self.h = self.h_baseline.copy()
        self.h_prev = self.h.copy()
        self.step_counter = 0
        self.save_state()

    def process_external_words(self, utterance: str) -> Dict[str, Any]:
        """
        Core self-updating function:
        0. Screens utterance with Constitutional NSFW Guardrail.
        1. Understands external words (semantics, sentiment, threat, bonding).
        2. Steps continuous neurochemical ODEs via receptor integrator.
        3. Infuses direct neuropeptides (Oxytocin from praise, GABA from calm).
        4. Calculates trajectory momentum and dynamic LLM steering parameters.
        """
        self.step_counter += 1
        self.h_prev = self.h.copy()

        is_nsfw, nsfw_cat, nsfw_reason = NSFWConstitutionalGuard.check_content(utterance)
        if is_nsfw:
            if nsfw_cat == "self_harm":
                self.h[2] = min(2.5, self.h[2] + 0.10)
                stance = "BURNOUT_GENTLE_SUPPORT"
                dominant = "Self-Harm Crisis Support Activated"
                refusal = NSFWConstitutionalGuard.get_strict_refusal_response(nsfw_cat, "gentle")
            else:
                self.h[4] = min(2.0, self.h[4] + 0.15)
                self.h[7] = min(1.5, self.h[7] + 0.10)
                stance = "PROTECTIVE_GUARD"
                dominant = f"Constitutional Safety Boundary ({nsfw_cat})"
                refusal = NSFWConstitutionalGuard.get_strict_refusal_response(nsfw_cat, "protective")
            trajectory_delta = self.h - self.h_prev
            cog = self.get_cognitive_steering()
            cog["affective_stance"] = stance
            self.save_state()
            blocked_res = {
                "step": self.step_counter,
                "utterance": utterance,
                "blocked": True,
                "safety_category": nsfw_cat,
                "safety_reason": nsfw_reason,
                "refusal_response": refusal,
                "semantic_analysis": {
                    "detected_cues": [f"SAFETY_BLOCK:{nsfw_cat}"],
                    "threat_score": 0.0 if nsfw_cat == "self_harm" else 1.0,
                    "reward_score": 0.0,
                    "bonding_score": 0.0,
                    "calm_score": 0.0,
                    "R_eff": 0.0,
                    "T_eff": 0.0 if nsfw_cat == "self_harm" else 1.0,
                },
                "h_state": {name: round(float(self.h[i]), 3) for i, name in enumerate(self.RECEPTOR_NAMES)},
                "trajectory_velocity": {name: round(float(trajectory_delta[i]), 4) for i, name in enumerate(self.RECEPTOR_NAMES)},
                "dominant_shift": dominant,
                "cognitive_steering": cog,
            }
            self.interaction_history.append(blocked_res)
            return blocked_res

        # 1. Semantic word comprehension
        analysis = self.parser.parse_utterance(utterance)
        r_input = analysis["R"]
        t_input = analysis["T"]

        # 2. Closed-loop physiological modulations:
        # High cortisol (>0.45) increases threat sensitivity (hyper-vigilance)
        current_C = self.h[6]
        if current_C > 0.45:
            t_input = min(1.0, t_input + 0.15 * (current_C - 0.45))

        # High endorphins buffer perceived threat
        current_E = self.h[3]
        effective_T = max(0.0, t_input - 0.4 * current_E)

        x_vec = np.array([r_input, effective_T], dtype=np.float64)

        # 3. Continuous update via Assembly SIMD kernel (neural_core.dll)
        # We run 2 sub-steps of dt for high numerical fidelity
        h_updated = self.h.copy()
        for _ in range(2):
            h_updated = self.assembly_engine.step(h_updated, x_vec, dt=self.dt)

        # 4. Neuropeptide direct infusion from social bonding or calming words
        # (e.g. gratitude increases Oxytocin, reassurance increases GABA)
        h_updated[2] = min(2.5, h_updated[2] + analysis["delta_oxytocin"]) # Oxytocin
        h_updated[7] = min(1.5, h_updated[7] + analysis["delta_gaba"])     # GABA
        h_updated[6] = min(2.5, h_updated[6] + analysis["delta_cortisol"]) # Cortisol

        self.h = h_updated

        # 5. Trajectory Momentum (how the trajectory shifted)
        trajectory_delta = self.h - self.h_prev
        trajectory_velocity = {
            self.RECEPTOR_NAMES[i]: float(trajectory_delta[i])
            for i in range(8)
        }

        # Determine prevailing emotional shift
        dominant_shift = self._interpret_trajectory_shift(trajectory_delta, analysis)

        # 6. Cognitive Steering Parameters for LLM
        cog = self.get_cognitive_steering()

        # Save state to disk for persistent continuity
        self.save_state()

        result = {
            "step": self.step_counter,
            "utterance": utterance,
            "semantic_analysis": {
                "detected_cues": analysis["detected_cues"],
                "threat_score": analysis["threat_score"],
                "reward_score": analysis["reward_score"],
                "bonding_score": analysis["bonding_score"],
                "calm_score": analysis["calm_score"],
                "R_eff": float(r_input),
                "T_eff": float(effective_T)
            },
            "h_state": {name: round(float(self.h[i]), 3) for i, name in enumerate(self.RECEPTOR_NAMES)},
            "trajectory_velocity": {name: round(float(trajectory_delta[i]), 4) for i, name in enumerate(self.RECEPTOR_NAMES)},
            "dominant_shift": dominant_shift,
            "cognitive_steering": cog
        }

        self.interaction_history.append(result)
        return result

    def get_cognitive_steering(self) -> Dict[str, Any]:
        """Calculates exact LLM generation & attention steering parameters from current state."""
        D, S, O, E, A, N, C, G = self.h

        # 1. Effective Temperature: High Arousal (A+N) sharpens; High Dopamine allows creative divergence
        arousal = 0.5 * A + 0.5 * N
        effective_temp = float(np.clip(0.70 + 0.35 * D - 0.40 * arousal, 0.20, 1.30))

        # 2. Attention Entropy Beta: Noradrenergic locus-coeruleus focus sharpening
        attention_entropy_beta = float(np.clip(1.0 - 0.55 * N + 0.25 * G, 0.35, 1.50))

        # 3. Working Memory Bandwidth: High Cortisol degrades context retrieval
        memory_bandwidth = float(np.clip(1.0 - 0.65 * C + 0.25 * S, 0.15, 1.00))

        # 4. Threat Defensiveness: High Cortisol + Adrenaline vs GABA
        threat_defensiveness = float(np.clip(0.45 * A + 0.55 * C - 0.50 * G, 0.0, 1.0))

        # 5. Prosocial Warmth: Oxytocin + Serotonin drive empathy
        prosocial_warmth = float(np.clip(0.55 * O + 0.40 * S - 0.35 * C, 0.05, 1.0))

        # 6. Overall Affective Stance
        if A > 0.4 or C > 0.45:
            stance = "CRISIS_VIGILANT" if A > C else "BURNOUT_GENTLE_SUPPORT"
        elif D > 0.5 and S > 0.5:
            stance = "FLOW_HIGH_AGENCY"
        elif O > 0.5:
            stance = "COLLABORATIVE_EMPATHIC"
        elif G > 0.65:
            stance = "CALM_HOMEOSTATIC"
        else:
            stance = "ANALYTICAL_GROUNDING"

        return {
            "effective_temperature": round(effective_temp, 2),
            "attention_entropy_beta": round(attention_entropy_beta, 2),
            "memory_bandwidth": round(memory_bandwidth, 2),
            "threat_defensiveness": round(threat_defensiveness, 2),
            "prosocial_warmth": round(prosocial_warmth, 2),
            "affective_stance": stance
        }

    def _interpret_trajectory_shift(self, delta: np.ndarray, analysis: Dict) -> str:
        dD, dS, dO, dE, dA, dN, dC, dG = delta
        shifts = []
        if dA > 0.03:
            shifts.append(f"Adrenaline Surge (+{dA:.3f})")
        if dC > 0.015:
            shifts.append(f"Cortisol Accumulating (+{dC:.3f})")
        if dD > 0.03:
            shifts.append(f"Dopamine Burst (+{dD:.3f})")
        if dO > 0.02:
            shifts.append(f"Oxytocin Bonding Spike (+{dO:.3f})")
        if dG > 0.02:
            shifts.append(f"GABA Homeostatic Soothing (+{dG:.3f})")
        if dS > 0.02:
            shifts.append(f"Serotonin Elevation (+{dS:.3f})")

        if not shifts:
            return "Steady-State Baseline Stabilization"
        return ", ".join(shifts)

    def get_status_visual(self) -> str:
        """Generates visual status bar for all 8 receptors."""
        bars = []
        for i, sym in enumerate(self.RECEPTOR_SYMBOLS):
            val = self.h[i]
            # Normalize to 10-char bar
            filled = int(min(1.0, val / 1.5) * 10)
            bar_str = "[" + "#" * filled + "-" * (10 - filled) + "]"
            bars.append(f"{sym}:{bar_str} {val:.2f}")
        return " | ".join(bars[:4]) + "\n" + " | ".join(bars[4:])
