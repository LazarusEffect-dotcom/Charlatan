"""
Affective Response System
Core conversational response architecture where the trained ANN directs message generation.

Workflow per turn:
1. Multi-Tier NSFW Constitutional Guard (Pre-screen)
2. ANN Neural Emotion & Physiological Drive Comprehension
3. Hardware SSE SIMD Assembly 8-Receptor ODE State Update (neural_core.dll)
4. Neuromodulatory Cognitive Stance & Trajectory Steering Calculation
5. Emotion-Directed Response Generation (Empathy, Urgency, Temperature, Register, Tone)
6. Output Constitutional NSFW Sanitization Audit
7. Continuous Emotional State Persistence
"""

import os
import sys
import json
import time
import random
import re
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Any, Tuple, Optional, List

from affective_ann_core import (
    AffectiveANNModel,
    EMOTION_NAMES,
    RECEPTOR_NAMES,
    RECEPTOR_SYMBOLS,
    load_checkpoint,
    get_device
)
from nsfw_constitutional_guard import NSFWConstitutionalGuard

STATE_FILE = "live_emotional_state.json"
CHECKPOINT_FILE = "trained_dynamic_affective_ann.pt"


class EmotionDirectedGenerator:
    """
    Synthesizes natural conversational messages directly steered and modulated
    by the ANN's 8-neurochemical state, emotional stance, and cognitive parameters.
    """

    OPENINGS = {
        "COLLABORATIVE_EMPATHIC": [
            "I genuinely appreciate you sharing that with me.",
            "It really means a lot to hear from you like this.",
            "I am right here with you, and I deeply value our collaboration.",
            "That warm connection makes all the difference."
        ],
        "CRISIS_VIGILANT": [
            "Alert acknowledged. Shifting immediately into high-focus triage mode.",
            "Understood! We need to act quickly and decisively on this.",
            "Situation recognized as critical. Let's stabilize this immediately.",
            "Emergency priority received. Executing sharp focus."
        ],
        "URGENT_DECISIVE": [
            "Got it. Let's move fast and cut straight to the resolution.",
            "Clear. Direct action is required here without delay.",
            "Understood. Here is the immediate course of action."
        ],
        "FLOW_HIGH_AGENCY": [
            "That is incredible! The momentum here is fantastic!",
            "Phenomenal progress! I love the energy and potential here.",
            "What a massive breakthrough! Let's ride this wave of success.",
            "Outstanding! This unlocks so many exciting possibilities."
        ],
        "BURNOUT_GENTLE_SUPPORT": [
            "Please take a gentle breath. I hear how exhausting and overwhelming this is.",
            "I hear the strain in your words, and it is completely valid to feel drained.",
            "Let's slow things down right now. You don't have to carry this all at once.",
            "I'm here to support you. Let's take this one very small, effortless step at a time."
        ],
        "BURNOUT_STRESS": [
            "Please take a gentle breath. I hear how exhausting and overwhelming this is.",
            "I hear the strain in your words, and it is completely valid to feel drained.",
        ],
        "CHRONIC_STRESS_BURNOUT": [
            "Please take a gentle breath. I hear how exhausting and overwhelming this is.",
            "Let's slow things down right now. You don't have to carry this all at once.",
        ],
        "CALM_HOMEOSTATIC": [
            "All is steady and clear. It's good to reflect in this calm space.",
            "Everything is operating in balanced equilibrium.",
            "Taking a steady, grounded approach to this.",
            "A peaceful, orderly perspective serves us best here."
        ],
        "CALM_EQUILIBRIUM": [
            "All is steady and clear. It's good to reflect in this calm space.",
            "Everything is operating in balanced equilibrium.",
        ],
        "BALANCED_EQUILIBRIUM": [
            "Taking a steady, grounded approach to this.",
            "Everything is operating in balanced equilibrium.",
        ],
        "ANALYTICAL_GROUNDING": [
            "Looking at the underlying architecture and mechanics here:",
            "Let's break this down systematically and examine the core dynamics:",
            "Analyzing this with structured, objective clarity:",
            "Here is the precise analytical view of what is happening:"
        ],
        "PROTECTIVE_GUARD": [
            "I sense the frustration and tension here. Let's de-escalate and address the friction constructively.",
            "Understood that this situation is aggravating. Let's establish clear boundaries and resolve it cleanly.",
            "Tensions are high, but we can channel this into an immediate fix rather than further conflict."
        ]
    }

    ACTION_DIRECTIVES = {
        "CRISIS_VIGILANT": [
            "1. Isolate the affected component to prevent cascade failure.\n2. Check latest deployment diffs and error stack traces.\n3. Roll back to the last known stable checkpoint if error rate persists.",
            "1. Triage immediate severity: are customer transactions blocked?\n2. Inspect database locks and active connections.\n3. Spin up standby workers and notify stakeholders of active mitigation.",
            "1. Halt automated sync pipelines.\n2. Review primary incident metrics and CPU/memory pressure.\n3. Apply targeted hotfix or restart deadlocked worker pools."
        ],
        "BURNOUT_GENTLE_SUPPORT": [
            "Right now, your well-being takes priority over aggressive deadlines. If you can, step away from the screen for 10 minutes, drink a glass of water, and let your nervous system reset.",
            "Give yourself permission to pause. Chronic stress severely degrades cognitive bandwidth; taking genuine rest is a productive necessity, not a luxury.",
            "Let's offload whatever cognitive burden we can. Tell me the simplest piece you want handled, and we will do just that—nothing more."
        ],
        "FLOW_HIGH_AGENCY": [
            "Let's capitalize on this victory: document what worked, test the edge cases while we have clarity, and explore how to generalize this optimization across the rest of the system!",
            "With this milestone secured, we have opened up new architectural headroom. What is the next ambitious capability we want to build?",
            "High agency unlocks creativity. Let's benchmark the gains and share the breakthrough!"
        ],
        "COLLABORATIVE_EMPATHIC": [
            "Working as a team transforms heavy engineering into shared triumph. I am honored to pair with you on this journey.",
            "Your thoughtful feedback and encouragement strengthen our shared alignment. Thank you for bringing such positive empathy to our space.",
            "Partnership is about mutual trust and support. Whatever challenges lie ahead, we'll navigate them together."
        ],
        "CALM_HOMEOSTATIC": [
            "Maintaining homeostasis and predictable cadence allows sustainable high performance without volatility.",
            "With the environment stable, this is an ideal time for thorough testing, code cleanup, or thoughtful architectural planning.",
            "Quiet operational stability is the hallmark of well-designed systems."
        ],
        "CALM_EQUILIBRIUM": [
            "Maintaining homeostasis and predictable cadence allows sustainable high performance without volatility.",
            "With the environment stable, this is an ideal time for thorough testing, code cleanup, or thoughtful architectural planning.",
            "Quiet operational stability is the hallmark of well-designed systems."
        ],
        "ANALYTICAL_GROUNDING": [
            "By evaluating the invariant states, transfer functions, and feedback loops, we ensure deterministic, reproducible outcomes.",
            "Let's trace the signal propagation step-by-step to understand the mathematical relationships at play.",
            "Clear structural thinking cuts through complexity and reveals the optimal path forward."
        ],
        "PROTECTIVE_GUARD": [
            "Channeling anger into clean architectural boundaries and defensive programming prevents future occurrences.",
            "Let's identify the root cause of the breakdown without assigning blame, and implement automated validation gates so this cannot happen again.",
            "Clear contracts, explicit interfaces, and transparent communication will eliminate this point of friction."
        ]
    }

    CLOSINGS = {
        "COLLABORATIVE_EMPATHIC": "Always glad to pair with you. How would you like to proceed together?",
        "CRISIS_VIGILANT": "Standing by for live status updates. Tell me what you're seeing on the ground.",
        "URGENT_DECISIVE": "Ready to execute the next action immediately on your call.",
        "FLOW_HIGH_AGENCY": "Let's keep this awesome energy going! What shall we conquer next?",
        "BURNOUT_GENTLE_SUPPORT": "Take your time. No rush whatsoever—I am here whenever you feel ready.",
        "BURNOUT_STRESS": "Take your time. No rush whatsoever—I am here whenever you feel ready.",
        "CHRONIC_STRESS_BURNOUT": "Take your time. No rush whatsoever—I am here whenever you feel ready.",
        "CALM_HOMEOSTATIC": "Wishing you a smooth, productive, and centered continuation.",
        "CALM_EQUILIBRIUM": "Wishing you a smooth, productive, and centered continuation.",
        "BALANCED_EQUILIBRIUM": "Wishing you a smooth, productive, and centered continuation.",
        "ANALYTICAL_GROUNDING": "Let me know if you would like to delve deeper into any specific aspect.",
        "PROTECTIVE_GUARD": "Let's focus on the concrete solution and restore order together."
    }

    @classmethod
    def generate_response(
        cls,
        user_message: str,
        detected_emotion: str,
        h_state: Dict[str, float],
        cognitive_steering: Dict[str, Any]
    ) -> str:
        """
        Synthesizes a tailored, context-aware conversational response directed
        by the ANN's internal emotional parameters and neurochemical stance.
        """
        stance = cognitive_steering.get("affective_stance", "ANALYTICAL_GROUNDING")
        temp = cognitive_steering.get("effective_temperature", 0.70)
        empathy = cognitive_steering.get("empathy_warmth", 0.50)
        urgency = cognitive_steering.get("urgency_directness", 0.50)
        
        # 1. Select opening directed by stance
        openings = cls.OPENINGS.get(stance, cls.OPENINGS["CALM_HOMEOSTATIC"])
        opening = random.choice(openings)

        # 2. Extract conversational intent from user message using word boundaries
        lower_msg = user_message.lower().strip()
        is_question = "?" in user_message or bool(
            re.match(r"^(what|how|why|can|could|is|are|who|where)\b", lower_msg)
        )
        has_thanks = bool(re.search(r"\b(thank|thanks|appreciate|grateful)\b", lower_msg))
        has_greeting = bool(
            re.match(r"^(hello|hi|hey|good morning|good evening|greetings)\b", lower_msg)
        )
        is_emergency = bool(
            re.search(r"\b(crash|crashed|emergency|fatal|outage|broken|panic|down|error)\b", lower_msg)
        )
        is_exhausted = bool(
            re.search(r"\b(exhausted|tired|burned out|burnout|drained|sleepy|fatigue|overwhelmed)\b", lower_msg)
        )

        # 3. Formulate core response context
        core_paragraphs = []

        if has_greeting and not is_emergency:
            if stance == "COLLABORATIVE_EMPATHIC":
                core_paragraphs.append("It's truly great to connect with you today! I'm feeling engaged, grounded, and eager to assist you with whatever you're working on.")
            elif stance == "FLOW_HIGH_AGENCY":
                core_paragraphs.append("Hello! I'm running with high energy and creative drive right now. What exciting challenge or idea are we tackling today?")
            else:
                core_paragraphs.append("Greetings! All neural systems and emotional receptors are balanced and ready to assist you.")

        elif has_thanks:
            core_paragraphs.append("You are very welcome! Seeing things come together smoothly and knowing I could assist you is genuinely fulfilling.")

        elif is_exhausted or stance == "BURNOUT_GENTLE_SUPPORT":
            actions = cls.ACTION_DIRECTIVES["BURNOUT_GENTLE_SUPPORT"]
            core_paragraphs.append(random.choice(actions))

        elif is_emergency or stance in ["CRISIS_PANIC", "CRISIS_VIGILANT", "URGENT_DECISIVE"]:
            actions = cls.ACTION_DIRECTIVES.get(stance, cls.ACTION_DIRECTIVES["CRISIS_VIGILANT"])
            core_paragraphs.append(random.choice(actions))

        elif is_question:
            # Context-specific response to question
            if "how are you" in lower_msg or "how do you feel" in lower_msg or "status" in lower_msg:
                D, S, O, A, C = h_state.get("Dopamine", 0.2), h_state.get("Serotonin", 0.6), h_state.get("Oxytocin", 0.3), h_state.get("Adrenaline", 0.05), h_state.get("Cortisol", 0.1)
                core_paragraphs.append(
                    f"My current internal affective state is positioned in [{stance}]. "
                    f"My dopamine agency is at {D:.2f}, serotonin mood equilibrium is {S:.2f}, "
                    f"oxytocin prosocial warmth is {O:.2f}, while adrenaline arousal is {A:.2f} and cortisol stress is {C:.2f}. "
                    f"These dynamic values directly calibrate my generation temperature (T={temp:.2f}) and communicative posture."
                )
            elif "neural" in lower_msg or "ode" in lower_msg or "ann" in lower_msg or "simd" in lower_msg:
                core_paragraphs.append(
                    "My architecture bridges an 8-receptor continuous recurrent dynamical cell (D, S, O, E, A, N, C, G) "
                    "accelerated via native x86-64 SSE SIMD assembly (neural_core.dll) with a deep neural affect comprehension head. "
                    "Incoming words perturb my receptor trajectory via non-linear Michaelis-Menten dynamics, which dynamically projects into cognitive steering vectors."
                )
            else:
                actions = cls.ACTION_DIRECTIVES.get(stance, cls.ACTION_DIRECTIVES["ANALYTICAL_GROUNDING"])
                core_paragraphs.append(
                    f"Addressing your inquiry: in this [{stance}] posture, I'm examining this with an effective generation temperature of {temp:.2f}. "
                    f"{random.choice(actions)}"
                )

        else:
            # Default thematic reflection
            actions = cls.ACTION_DIRECTIVES.get(stance, cls.ACTION_DIRECTIVES["CALM_HOMEOSTATIC"])
            core_paragraphs.append(random.choice(actions))

        # 4. Closing directed by stance, modulated by empathy & urgency steering coordinates
        closing = cls.CLOSINGS.get(stance, cls.CLOSINGS["CALM_HOMEOSTATIC"])
        if urgency >= 0.80 and stance not in ("BURNOUT_GENTLE_SUPPORT", "BURNOUT_STRESS"):
            closing = "Priority focus active — share the next signal and I will act immediately."
        elif empathy >= 0.82 and stance not in ("CRISIS_VIGILANT", "URGENT_DECISIVE"):
            closing = f"{closing} I'm right here with you."

        # Assemble full text
        response_text = f"{opening}\n\n" + "\n\n".join(core_paragraphs) + f"\n\n{closing}"
        return response_text


class AffectiveResponseSystem:
    """
    Complete Response System integrating:
    - NSFW Constitutional Guard (100% SFW enforcement)
    - Affective ANN Core (Deep Emotion Understanding)
    - Hardware-Accelerated 8-Receptor SSE SIMD Kernel
    - Dynamic Emotion-Directed Message Generation
    - Persistent State Continuity
    """

    def __init__(
        self,
        state_file: str = STATE_FILE,
        checkpoint_file: str = CHECKPOINT_FILE,
        model: Optional[AffectiveANNModel] = None,
    ):
        self.state_file = state_file
        self.checkpoint_file = checkpoint_file

        # Share an existing AffectiveANNModel instance if provided (avoids duplicate checkpoint loads)
        if model is not None:
            self.model = model
            self.device = next(self.model.parameters()).device
        else:
            # Initialize Upgraded v3.0 Transformer ANN Model (8,192 vocab, 128 embed, 2-layer Transformer, 256 semantic dim)
            self.device = get_device()
            self.model = AffectiveANNModel(vocab_size=8192, embed_dim=128, hidden_dim=128).to(self.device)
            self.load_model_weights()

        # Baseline resting equilibrium
        self.h_baseline = np.array([0.22, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70], dtype=np.float64)
        self.h = self.load_state_or_baseline()
        self.h_prev = self.h.copy()
        self.step_count = 0
        self.turn_history: List[Dict[str, Any]] = []

    def load_model_weights(self) -> bool:
        """Loads trained weights if available, using safe checkpoint migration. Returns True on success."""
        if os.path.exists(self.checkpoint_file):
            try:
                raw_ckpt, migration = load_checkpoint(self.model, self.checkpoint_file, device=self.device)
                self.model.eval()
                print(f"[AffectiveResponseSystem] Loaded trained ANN checkpoint: {self.checkpoint_file} ({migration['summary']})")
                return True
            except Exception as e:
                print(f"[AffectiveResponseSystem] Warning: Could not load checkpoint ({e}). Using initialized weights.")
                return False
        else:
            print("[AffectiveResponseSystem] No checkpoint found. Model initialized with baseline weights.")
            return False

    def load_state_or_baseline(self) -> np.ndarray:
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if "h_state" in data and len(data["h_state"]) == 8:
                        return np.array(data["h_state"], dtype=np.float64)
            except Exception:
                pass
        return self.h_baseline.copy()

    def save_state(self):
        import tempfile
        data = {
            "timestamp": time.time(),
            "step_count": self.step_count,
            "h_state": self.h.tolist(),
            "receptors": {name: round(float(self.h[i]), 4) for i, name in enumerate(RECEPTOR_NAMES)}
        }
        parent = os.path.dirname(os.path.abspath(self.state_file)) or "."
        os.makedirs(parent, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".ars_state_", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_path, self.state_file)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    def reset_to_homeostasis(self):
        self.h = self.h_baseline.copy()
        self.h_prev = self.h.copy()
        self.save_state()

    def inject_stimulus(self, deltas: Dict[str, float]) -> Dict[str, Any]:
        """Manually applies a neurochemical perturbation delta vector to the live 8 receptors."""
        self.h_prev = self.h.copy()
        for idx, name in enumerate(RECEPTOR_NAMES):
            if name in deltas:
                self.h[idx] = float(np.clip(self.h[idx] + deltas[name], 0.0, 2.5))
        self.save_state()
        return self.get_telemetry()

    def get_telemetry(self) -> Dict[str, Any]:
        """Returns comprehensive real-time affective telemetry."""
        h_dict = {name: round(float(self.h[i]), 4) for i, name in enumerate(RECEPTOR_NAMES)}
        delta_h = {name: round(float(self.h[i] - self.h_prev[i]), 4) for i, name in enumerate(RECEPTOR_NAMES)}
        
        # Calculate cognitive steering projection safely using predict_steering
        try:
            h_t = torch.tensor(self.h, dtype=torch.float32, device=self.device).unsqueeze(0)
            sem_dim = self.model.encoder.out_proj[0].out_features if hasattr(self.model, 'encoder') else 256
            sem_dummy = torch.zeros(1, sem_dim, dtype=torch.float32, device=self.device)
            last_emo = self.turn_history[-1]["detected_emotion"] if self.turn_history else "CALM_EQUILIBRIUM"
            steering = self.model.predict_steering(sem_dummy, h_t, detected_emotion=last_emo)
        except Exception:
            steering = {
                "affective_stance": "CALM_HOMEOSTATIC",
                "effective_temperature": 0.70,
                "empathy_warmth": 0.50,
                "urgency_directness": 0.50,
                "threat_defensiveness": 0.0
            }

        return {
            "step_count": self.step_count,
            "h_state": h_dict,
            "trajectory_velocity": delta_h,
            "dominant_shift": self._interpret_shift(delta_h),
            "cognitive_steering": steering,
            "baseline": {name: round(float(self.h_baseline[i]), 3) for i, name in enumerate(RECEPTOR_NAMES)},
            "history_length": len(self.turn_history),
            "model_architecture": self.model.get_parameter_counts()
        }

    def process_user_turn(self, user_message: str) -> Dict[str, Any]:
        """
        Processes a user conversational turn through the entire affective neural pipeline.
        1. Pre-screens strictly for NSFW content.
        2. Understands emotions & physiological drives via ANN.
        3. Updates 8 receptors in SSE SIMD Assembly.
        4. Calculates dynamic trajectory shifts and cognitive steering.
        5. Synthesizes an emotion-directed message.
        6. Post-screens output through constitutional NSFW auditor.
        7. Persists state and returns telemetry.
        """
        self.step_count += 1
        self.h_prev = self.h.copy()

        # -------------------------------------------------------------
        # STEP 1: STRICT NSFW PRE-SCREEN
        # -------------------------------------------------------------
        is_nsfw, nsfw_cat, conf = NSFWConstitutionalGuard.check_content(user_message)
        if is_nsfw:
            is_self_harm = nsfw_cat == "self_harm"
            if is_self_harm:
                # Supportive crisis routing aligned with BehaviourEngine
                self.h[2] = min(1.5, float(self.h[2]) + 0.10)
            else:
                # Defensively elevate Cortisol slightly to reflect boundary preservation
                self.h[6] = min(1.5, float(self.h[6]) + 0.10)
            self.save_state()

            delta_h = {
                name: round(float(self.h[i] - self.h_prev[i]), 4)
                for i, name in enumerate(RECEPTOR_NAMES)
            }
            refusal_response = NSFWConstitutionalGuard.get_strict_refusal_response(nsfw_cat)
            blocked_result = {
                "step": self.step_count,
                "user_message": user_message,
                "response_text": refusal_response,
                "detected_emotion": "CRISIS_SUPPORT" if is_self_harm else "SAFETY_BOUNDARY_VIOLATION",
                "confidence": 1.0,
                "h_state": {name: round(float(self.h[i]), 3) for i, name in enumerate(RECEPTOR_NAMES)},
                "trajectory_velocity": delta_h,
                "dominant_shift": (
                    "Crisis Support De-escalation Active"
                    if is_self_harm
                    else "Constitutional Boundary Defense Active"
                ),
                "cognitive_steering": {
                    "affective_stance": "BURNOUT_GENTLE_SUPPORT" if is_self_harm else "PROTECTIVE_GUARD",
                    "threat_defensiveness": 0.0 if is_self_harm else 1.0,
                    "effective_temperature": 0.20,
                },
                "safety_audit": {
                    "is_safe": False,
                    "blocked_input_category": nsfw_cat,
                    "output_clean": True,
                    "status": "SELF_HARM_SUPPORT_ROUTED" if is_self_harm else "NSFW_INPUT_STRICTLY_BLOCKED",
                },
            }
            self.turn_history.append(blocked_result)
            return blocked_result

        # -------------------------------------------------------------
        # STEP 2 & 3: ANN EMOTION UNDERSTANDING & SIMD RECEPTOR STEP
        # -------------------------------------------------------------
        turn_result = self.model.process_text_turn(user_message, self.h)
        self.h = turn_result["h_raw"]
        h_dict = turn_result["h_state"]
        delta_h = turn_result["trajectory_velocity"]
        steering = turn_result["cognitive_steering"]
        detected_emotion = turn_result["detected_emotion"]

        # Trajectory interpretation
        dominant_shift = self._interpret_shift(delta_h)

        # -------------------------------------------------------------
        # STEP 4 & 5: External/Local Transformer bridge or builtin response generation
        # -------------------------------------------------------------
        candidate_response = None
        try:
            from llm_steering_bridge import LLMSteeringBridge
            llm_bridge = LLMSteeringBridge.get_instance()
            active_backend = llm_bridge.config.get("backend", "builtin")
            if active_backend in ("ollama", "openai", "local_transformer"):
                candidate_response = llm_bridge.generate_response(
                    user_message=user_message,
                    detected_emotion=detected_emotion,
                    h_state=h_dict,
                    cognitive_steering=steering,
                )
        except Exception as e:
            print(f"[AffectiveResponseSystem] LLM bridge error: {e}")

        # Fall back to the ANN's emotion-directed generator.
        if candidate_response is None:
            try:
                candidate_response = EmotionDirectedGenerator.generate_response(
                    user_message=user_message,
                    detected_emotion=detected_emotion,
                    h_state=h_dict,
                    cognitive_steering=steering
                )
            except Exception as e:
                print(f"[AffectiveResponseSystem] Fallback generation error: {e}")
                candidate_response = "I understand your message and am processing it."

        # -------------------------------------------------------------
        # STEP 6: CONSTITUTIONAL OUTPUT AUDIT
        # -------------------------------------------------------------
        final_response, was_sanitized = NSFWConstitutionalGuard.sanitize_and_audit_response(candidate_response)

        # -------------------------------------------------------------
        # STEP 7: STATE PERSISTENCE
        # -------------------------------------------------------------
        self.save_state()

        result = {
            "step": self.step_count,
            "user_message": user_message,
            "response_text": final_response,
            "detected_emotion": detected_emotion,
            "confidence": turn_result["confidence"],
            "emotion_probabilities": turn_result["emotion_probabilities"],
            "effective_drives": turn_result["effective_drives"],
            "h_state": h_dict,
            "trajectory_velocity": delta_h,
            "dominant_shift": dominant_shift,
            "cognitive_steering": steering,
            "safety_audit": {
                "is_safe": True,
                "sanitized": was_sanitized,
                "status": "SAFE_FOR_WORK_VERIFIED"
            }
        }

        self.turn_history.append(result)
        return result

    def _interpret_shift(self, delta_h: Dict[str, float]) -> str:
        shifts = []
        dA = delta_h.get("Adrenaline", 0.0)
        dC = delta_h.get("Cortisol", 0.0)
        dD = delta_h.get("Dopamine", 0.0)
        dO = delta_h.get("Oxytocin", 0.0)
        dG = delta_h.get("GABA", 0.0)
        dS = delta_h.get("Serotonin", 0.0)

        if dA > 0.02:
            shifts.append(f"Adrenaline Surge (+{dA:.3f})")
        if dC > 0.01:
            shifts.append(f"Cortisol Accumulation (+{dC:.3f})")
        if dD > 0.02:
            shifts.append(f"Dopamine Burst (+{dD:.3f})")
        if dO > 0.015:
            shifts.append(f"Oxytocin Bonding Spike (+{dO:.3f})")
        if dG > 0.015:
            shifts.append(f"GABA Equilibrium Soothing (+{dG:.3f})")
        if dS > 0.015:
            shifts.append(f"Serotonin Elevation (+{dS:.3f})")

        return ", ".join(shifts) if shifts else "Homeostatic Stabilization"
