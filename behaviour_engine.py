"""Component 3: Behaviour Engine (with Integrated Affection & Emotions System).

Handles:
1. Safety rules & constitutional boundaries (`NSFWConstitutionalGuard`)
2. Integrated Affection & Emotions engine (`AffectiveANNModel` + 8-receptor ODE state)
3. System instructions & user preference application
4. Dynamic response style resolution (`balanced`, `concise`, `detailed`, `empathetic`, `analytical`, `friendly`)
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from affective_ann_core import (
    EMOTION_NAMES,
    RECEPTOR_NAMES,
    AffectiveANNModel,
    get_device,
    load_checkpoint,
)
from nsfw_constitutional_guard import NSFWConstitutionalGuard

STATE_FILE = "live_emotional_state.json"
CHECKPOINT_FILE = "trained_dynamic_affective_ann.pt"

DEFAULT_BASE_INSTRUCTIONS = (
    "You are a helpful, clear, truthful, and emotionally aware AI assistant. "
    "Respect user preferences, stay grounded in recalled context, and remain strictly safe-for-work."
)

STYLE_PROFILES: Dict[str, Dict[str, Any]] = {
    "balanced": {
        "description": "Clear, helpful, natural conversational tone.",
        "instruction": "Respond clearly and naturally with balanced depth.",
        "temp_delta": 0.0,
        "top_p": 0.92,
        "top_k": 40,
        "max_new_tokens": 120,
    },
    "concise": {
        "description": "Short, direct, low-fluff answers.",
        "instruction": "Be concise, direct, and to the point. Avoid filler.",
        "temp_delta": -0.15,
        "top_p": 0.88,
        "top_k": 32,
        "max_new_tokens": 64,
    },
    "detailed": {
        "description": "Thorough, structured, step-by-step explanations.",
        "instruction": "Provide a thorough, well-structured explanation with clear reasoning.",
        "temp_delta": -0.05,
        "top_p": 0.94,
        "top_k": 50,
        "max_new_tokens": 220,
    },
    "empathetic": {
        "description": "Warm, supportive, attentive to emotional nuance.",
        "instruction": "Respond with warmth, empathy, and supportive clarity.",
        "temp_delta": 0.05,
        "top_p": 0.92,
        "top_k": 40,
        "max_new_tokens": 140,
    },
    "analytical": {
        "description": "Objective, structured, first-principles breakdown.",
        "instruction": "Use structured, objective, first-principles reasoning.",
        "temp_delta": -0.12,
        "top_p": 0.88,
        "top_k": 35,
        "max_new_tokens": 180,
    },
    "friendly": {
        "description": "Approachable, encouraging, collaborative tone.",
        "instruction": "Keep an approachable, friendly, and collaborative tone.",
        "temp_delta": 0.05,
        "top_p": 0.93,
        "top_k": 45,
        "max_new_tokens": 130,
    },
}

STANCE_DIRECTIVES: Dict[str, str] = {
    "CRISIS_VIGILANT": (
        "High urgency detected: be direct, calm, and actionable with clear triage steps."
    ),
    "URGENT_DECISIVE": (
        "Decisive action needed: prioritize immediate clarity and concrete next steps."
    ),
    "BURNOUT_GENTLE_SUPPORT": (
        "User strain/fatigue detected: use a gentle, reassuring, low-stress cadence."
    ),
    "BURNOUT_STRESS": (
        "User strain/fatigue detected: use a gentle, reassuring, low-stress cadence."
    ),
    "FLOW_HIGH_AGENCY": (
        "Positive momentum detected: respond with energetic clarity and constructive momentum."
    ),
    "COLLABORATIVE_EMPATHIC": (
        "Warm collaborative rapport active: be attentive, appreciative, and supportive."
    ),
    "CALM_HOMEOSTATIC": (
        "Balanced equilibrium active: maintain a steady, clear, grounded tone."
    ),
    "ANALYTICAL_GROUNDING": (
        "Analytical focus active: evaluate mechanics cleanly and systematically."
    ),
    "PROTECTIVE_GUARD": (
        "Tension/conflict detected: de-escalate calmly while holding firm, constructive boundaries."
    ),
}


class BehaviourEngine:
    """Component 3: System instructions, preferences, response styles, safety, and Affection/Emotions."""

    def __init__(
        self,
        affective_model: Optional[AffectiveANNModel] = None,
        state_file: str = STATE_FILE,
        checkpoint_file: str = CHECKPOINT_FILE,
        default_style: str = "balanced",
        base_instructions: Optional[str] = None,
    ) -> None:
        self.state_file = str(state_file)
        self.checkpoint_file = str(checkpoint_file)
        self.default_style = default_style if default_style in STYLE_PROFILES else "balanced"
        self.base_instructions = (base_instructions or DEFAULT_BASE_INSTRUCTIONS).strip()

        if affective_model is not None:
            self.model = affective_model
            self.device = next(self.model.parameters()).device
        else:
            self.device = get_device()
            self.model = AffectiveANNModel(vocab_size=8192, embed_dim=128, hidden_dim=128).to(
                self.device
            )
            if os.path.exists(self.checkpoint_file):
                try:
                    load_checkpoint(self.model, self.checkpoint_file, device=self.device)
                    self.model.eval()
                except Exception as exc:
                    print(f"[BehaviourEngine] Notice: using fresh AffectiveANNModel ({exc}).")

        self.h_baseline = np.array(
            [0.22, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70], dtype=np.float64
        )
        self.h = self._load_state_or_baseline()
        self.h_prev = self.h.copy()
        self.step_count = 0
        self.last_emotion = "CALM_EQUILIBRIUM"

    def _load_state_or_baseline(self) -> np.ndarray:
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if "h_state" in data and len(data["h_state"]) == 8:
                        return np.array(data["h_state"], dtype=np.float64)
            except Exception:
                pass
        return self.h_baseline.copy()

    def _save_state(self) -> None:
        parent = os.path.dirname(os.path.abspath(self.state_file))
        if parent:
            os.makedirs(parent, exist_ok=True)
        data = {
            "timestamp": time.time(),
            "step_count": self.step_count,
            "h_state": self.h.tolist(),
            "receptors": {name: round(float(self.h[i]), 4) for i, name in enumerate(RECEPTOR_NAMES)},
        }
        with open(self.state_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    # ------------------------------------------------------------------
    # Safety Rules
    # ------------------------------------------------------------------

    def screen_input(self, user_message: str) -> Dict[str, Any]:
        """Run pre-screen constitutional safety rules on user input."""
        is_nsfw, category, confidence = NSFWConstitutionalGuard.check_content(user_message)
        if is_nsfw:
            self.h_prev = self.h.copy()
            self.h[6] = min(1.5, float(self.h[6]) + 0.10)  # Cortisol boundary elevation
            self._save_state()
            return {
                "is_safe": False,
                "category": category,
                "confidence": float(confidence),
                "refusal_response": NSFWConstitutionalGuard.get_strict_refusal_response(category),
                "status": "NSFW_INPUT_STRICTLY_BLOCKED",
            }
        return {
            "is_safe": True,
            "category": "clean",
            "confidence": 0.0,
            "refusal_response": None,
            "status": "SAFE_FOR_WORK_VERIFIED",
        }

    def audit_output(self, response_text: str) -> Tuple[str, bool]:
        """Run post-generation constitutional safety audit."""
        return NSFWConstitutionalGuard.sanitize_and_audit_response(response_text)

    # ------------------------------------------------------------------
    # Affection & Emotions Integration
    # ------------------------------------------------------------------

    @staticmethod
    def _interpret_shift(delta_h: Dict[str, float]) -> str:
        shifts = []
        if delta_h.get("Adrenaline", 0.0) > 0.02:
            shifts.append(f"Adrenaline Surge (+{delta_h['Adrenaline']:.3f})")
        if delta_h.get("Cortisol", 0.0) > 0.01:
            shifts.append(f"Cortisol Accumulation (+{delta_h['Cortisol']:.3f})")
        if delta_h.get("Dopamine", 0.0) > 0.02:
            shifts.append(f"Dopamine Burst (+{delta_h['Dopamine']:.3f})")
        if delta_h.get("Oxytocin", 0.0) > 0.015:
            shifts.append(f"Oxytocin Bonding Spike (+{delta_h['Oxytocin']:.3f})")
        if delta_h.get("GABA", 0.0) > 0.015:
            shifts.append(f"GABA Equilibrium Soothing (+{delta_h['GABA']:.3f})")
        if delta_h.get("Serotonin", 0.0) > 0.015:
            shifts.append(f"Serotonin Elevation (+{delta_h['Serotonin']:.3f})")
        return ", ".join(shifts) if shifts else "Homeostatic Stabilization"

    def evaluate_affect(self, user_message: str) -> Dict[str, Any]:
        """Evaluate emotion, drives, 8-receptor ODE trajectory, and cognitive steering."""
        self.step_count += 1
        self.h_prev = self.h.copy()
        turn_result = self.model.process_text_turn(user_message, self.h)
        self.h = turn_result["h_raw"]
        self.last_emotion = turn_result["detected_emotion"]
        self._save_state()

        delta_h = turn_result["trajectory_velocity"]
        return {
            "detected_emotion": turn_result["detected_emotion"],
            "confidence": turn_result["confidence"],
            "emotion_probabilities": turn_result["emotion_probabilities"],
            "effective_drives": turn_result["effective_drives"],
            "h_state": turn_result["h_state"],
            "h_raw": self.h.copy(),
            "h_affect_vector": [float(self.h[i]) for i in range(8)],
            "trajectory_velocity": delta_h,
            "dominant_shift": self._interpret_shift(delta_h),
            "cognitive_steering": turn_result["cognitive_steering"],
        }

    def reset_affect_to_homeostasis(self) -> Dict[str, Any]:
        self.h = self.h_baseline.copy()
        self.h_prev = self.h.copy()
        self._save_state()
        return self.get_affective_telemetry()

    def inject_affect_stimulus(self, deltas: Dict[str, float]) -> Dict[str, Any]:
        self.h_prev = self.h.copy()
        for idx, name in enumerate(RECEPTOR_NAMES):
            if name in deltas:
                self.h[idx] = float(np.clip(self.h[idx] + float(deltas[name]), 0.0, 2.5))
        self._save_state()
        return self.get_affective_telemetry()

    def get_affective_telemetry(self) -> Dict[str, Any]:
        h_dict = {name: round(float(self.h[i]), 4) for i, name in enumerate(RECEPTOR_NAMES)}
        delta_h = {
            name: round(float(self.h[i] - self.h_prev[i]), 4) for i, name in enumerate(RECEPTOR_NAMES)
        }
        try:
            h_t = torch.tensor(self.h, dtype=torch.float32, device=self.device).unsqueeze(0)
            sem_dim = self.model.encoder.out_proj[0].out_features if hasattr(self.model, "encoder") else 256
            sem_dummy = torch.zeros(1, sem_dim, dtype=torch.float32, device=self.device)
            steering = self.model.predict_steering(sem_dummy, h_t, detected_emotion=self.last_emotion)
        except Exception:
            steering = {
                "affective_stance": "CALM_HOMEOSTATIC",
                "effective_temperature": 0.70,
                "empathy_warmth": 0.50,
                "urgency_directness": 0.50,
                "threat_defensiveness": 0.0,
            }
        return {
            "step_count": self.step_count,
            "last_emotion": self.last_emotion,
            "h_state": h_dict,
            "h_affect_vector": [float(self.h[i]) for i in range(8)],
            "trajectory_velocity": delta_h,
            "dominant_shift": self._interpret_shift(delta_h),
            "cognitive_steering": steering,
        }

    # ------------------------------------------------------------------
    # Style, Instructions & Unified Behaviour Plan
    # ------------------------------------------------------------------

    def set_style(self, style_name: str) -> str:
        key = str(style_name or "").strip().lower()
        if key not in STYLE_PROFILES:
            raise ValueError(f"Unknown style {style_name!r}; choose from {list(STYLE_PROFILES)}")
        self.default_style = key
        return self.default_style

    def set_base_instructions(self, instructions: str) -> None:
        cleaned = str(instructions or "").strip()
        if not cleaned:
            raise ValueError("base_instructions cannot be empty")
        self.base_instructions = cleaned

    def resolve_style(
        self,
        memory_preferences: Optional[Dict[str, str]],
        affective_stance: str,
        style_override: Optional[str] = None,
    ) -> str:
        if style_override:
            ov = str(style_override).strip().lower()
            if ov in STYLE_PROFILES:
                return ov

        if memory_preferences:
            pref_style = str(memory_preferences.get("response_style", "")).strip().lower()
            if pref_style in STYLE_PROFILES:
                return pref_style

        stance_map = {
            "COLLABORATIVE_EMPATHIC": "empathetic",
            "BURNOUT_GENTLE_SUPPORT": "empathetic",
            "BURNOUT_STRESS": "empathetic",
            "CRISIS_VIGILANT": "concise",
            "URGENT_DECISIVE": "concise",
            "ANALYTICAL_GROUNDING": "analytical",
            "FLOW_HIGH_AGENCY": "friendly",
        }
        return stance_map.get(affective_stance, self.default_style)

    def build_behaviour_plan(
        self,
        user_message: str,
        memory_context: Optional[Dict[str, Any]] = None,
        style_override: Optional[str] = None,
        custom_instructions: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Screen safety, step Affection/Emotions, apply preferences/style, and build plan."""
        safety = self.screen_input(user_message)
        if not safety["is_safe"]:
            return {
                "blocked": True,
                "refusal_response": safety["refusal_response"],
                "safety_audit": safety,
                "active_style": "protective",
                "h_affect_vector": [float(self.h[i]) for i in range(8)],
                "affect": {
                    "detected_emotion": "SAFETY_BOUNDARY_VIOLATION",
                    "confidence": 1.0,
                    "h_state": {
                        name: round(float(self.h[i]), 3) for i, name in enumerate(RECEPTOR_NAMES)
                    },
                    "cognitive_steering": {
                        "affective_stance": "PROTECTIVE_GUARD",
                        "threat_defensiveness": 1.0,
                        "effective_temperature": 0.20,
                    },
                },
                "generation_params": {
                    "temperature": 0.2,
                    "top_p": 0.85,
                    "top_k": 20,
                    "max_new_tokens": 96,
                },
                "system_prompt": "",
            }

        affect = self.evaluate_affect(user_message)
        steering = affect["cognitive_steering"]
        stance = steering.get("affective_stance", "CALM_HOMEOSTATIC")

        prefs = (memory_context or {}).get("preferences") or {}
        active_style = self.resolve_style(prefs, stance, style_override=style_override)
        profile = STYLE_PROFILES[active_style]

        base_temp = float(steering.get("effective_temperature", 0.75))
        final_temp = float(np.clip(base_temp + profile["temp_delta"], 0.15, 1.35))
        generation_params = {
            "temperature": round(final_temp, 2),
            "top_p": float(profile["top_p"]),
            "top_k": int(profile["top_k"]),
            "max_new_tokens": int(profile["max_new_tokens"]),
        }

        sections: List[str] = [custom_instructions.strip() if custom_instructions else self.base_instructions]
        sections.append(f"Response Style [{active_style}]: {profile['instruction']}")

        stance_dir = STANCE_DIRECTIVES.get(stance, STANCE_DIRECTIVES["CALM_HOMEOSTATIC"])
        h_s = affect["h_state"]
        sections.append(
            f"Affective Context: User emotion={affect['detected_emotion']} | Stance={stance} | "
            f"Empathy={steering.get('empathy_warmth', 0.5):.2f} | "
            f"Urgency={steering.get('urgency_directness', 0.5):.2f} | "
            f"Receptors(D={h_s['Dopamine']:.2f}, S={h_s['Serotonin']:.2f}, O={h_s['Oxytocin']:.2f}, "
            f"C={h_s['Cortisol']:.2f}, G={h_s['GABA']:.2f}). {stance_dir}"
        )

        if prefs.get("language_level") == "simple":
            sections.append("Language Preference: Use plain, simple words easy to understand.")
        if prefs.get("user_name"):
            sections.append(f"User Name: Address or remember the user's name is {prefs['user_name']}.")

        mem_summary = str((memory_context or {}).get("context_summary") or "").strip()
        if mem_summary:
            sections.append(mem_summary)

        return {
            "blocked": False,
            "refusal_response": None,
            "safety_audit": safety,
            "active_style": active_style,
            "h_affect_vector": affect["h_affect_vector"],
            "affect": affect,
            "generation_params": generation_params,
            "system_prompt": "\n\n".join(sections),
        }

    def get_status(self) -> Dict[str, Any]:
        return {
            "default_style": self.default_style,
            "available_styles": list(STYLE_PROFILES.keys()),
            "base_instructions": self.base_instructions,
            "safety_guard": "NSFWConstitutionalGuard (active)",
            "affective_integration": "AffectiveANNModel + 8-Receptor ODE",
            "affect_telemetry": self.get_affective_telemetry(),
        }
