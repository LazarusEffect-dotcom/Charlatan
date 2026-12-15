"""
Real-World Text Affective NLP Encoder
Translates unstructured real-world text into continuous dynamical neurochemical inputs:
x_t = [Reward (R), Threat (T)]
"""

import re
import math
from typing import Dict, Tuple

class RealWorldAffectiveNLPEncoder:
    """
    Parses real-world text from websites, incident logs, code reviews, and articles.
    Extracts high-fidelity [Reward, Threat] signals based on semantic threat cues,
    achievement vectors, crisis indicators, and linguistic sentiment.
    """
    # Threat / Stress / Crisis lexicon
    THREAT_LEXICON = {
        "critical": 0.85, "catastrophic": 0.98, "outage": 0.90, "breach": 0.95,
        "exploit": 0.90, "vulnerability": 0.75, "cve": 0.70, "crash": 0.80,
        "panic": 0.90, "bsod": 0.95, "failure": 0.75, "error": 0.60,
        "deadlock": 0.80, "dropped": 0.65, "corrupt": 0.85, "erased": 0.95,
        "down": 0.70, "emergency": 0.85, "fatal": 0.92, "attack": 0.90,
        "broken": 0.65, "severe": 0.80, "loss": 0.75, "urgent": 0.70,
        "compromised": 0.88, "kill": 0.75, "leak": 0.70, "incident": 0.65
    }

    # Reward / Stability / Breakthrough lexicon
    REWARD_LEXICON = {
        "restored": 0.85, "resolved": 0.90, "fixed": 0.80, "success": 0.85,
        "breakthrough": 0.95, "triumph": 0.95, "improved": 0.70, "verified": 0.75,
        "praise": 0.80, "clean": 0.65, "stable": 0.75, "approved": 0.70,
        "stellar": 0.85, "speedup": 0.80, "throughput": 0.70, "recovered": 0.88,
        "congratulations": 0.90, "gratitude": 0.85, "passed": 0.75, "safe": 0.70,
        "optimal": 0.80, "efficient": 0.75, "champion": 0.85, "win": 0.80
    }

    NEGATION_WORDS = {"no", "not", "never", "without", "zero", "none", "neither", "prevented", "avoided", "mitigated"}

    def __init__(self):
        pass

    def encode(self, text: str) -> Tuple[float, float, Dict[str, float]]:
        """
        Encodes real-world text into continuous (Reward, Threat) signals.
        Returns:
            reward: float in [0.0, 1.0]
            threat: float in [0.0, 1.0]
            telemetry: dict of breakdown scores
        """
        if not isinstance(text, str) or not text.strip():
            return 0.05, 0.02, {
                "raw_threat_sum": 0.0,
                "raw_reward_sum": 0.0,
                "threat_keywords": [],
                "reward_keywords": [],
            }

        clean_text = text.lower()
        sentences = re.split(r"[.!?;:\n]+", clean_text)
        
        threat_score = 0.0
        reward_score = 0.0
        threat_matches = []
        reward_matches = []

        for sentence in sentences:
            words = re.findall(r"\b[a-zA-Z0-9_\-]+\b", sentence)
            for idx, word in enumerate(words):
                window = words[max(0, idx - 3):idx]
                negated = any(w in self.NEGATION_WORDS for w in window)
                if word in self.THREAT_LEXICON:
                    w_threat = self.THREAT_LEXICON[word]
                    if negated:
                        reward_score += w_threat * 0.45
                        reward_matches.append(f"not_{word}")
                    else:
                        threat_score += w_threat
                        threat_matches.append(word)
                if word in self.REWARD_LEXICON:
                    w_reward = self.REWARD_LEXICON[word]
                    if negated:
                        threat_score += w_reward * 0.45
                        threat_matches.append(f"not_{word}")
                    else:
                        reward_score += w_reward
                        reward_matches.append(word)

        # Non-linear saturating response (diminishing returns)
        # Using softplus / tanh-based saturation
        t_normalized = 1.0 - math.exp(-0.85 * threat_score)
        r_normalized = 1.0 - math.exp(-0.85 * reward_score)

        # Baseline ambient noise (real world is rarely strictly 0.0)
        ambient_r = 0.05
        ambient_t = 0.02

        final_r = min(1.0, max(0.0, r_normalized + ambient_r))
        final_t = min(1.0, max(0.0, t_normalized + ambient_t))

        return final_r, final_t, {
            "raw_threat_sum": threat_score,
            "raw_reward_sum": reward_score,
            "threat_keywords": threat_matches,
            "reward_keywords": reward_matches
        }
