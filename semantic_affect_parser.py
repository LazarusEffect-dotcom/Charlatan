"""
Semantic Affect & Word Comprehension Parser
Understands natural language semantics, sentiment, conversational tone, urgency,
and social intent from words. Maps text into real-time continuous neurochemical drives.
"""

import re
import math
from typing import Dict, Any, Tuple, List

class SemanticWordUnderstandingParser:
    """
    Parses natural language words to understand emotional and cognitive intent:
    - Threat / Hostility / Crisis / Panic
    - Reward / Praise / Triumph / Gratitude
    - Affection / Bonding / Apology / Reassurance
    - Anxiety / Confusion / Chronic Pressure
    - Relief / Relaxation / Peace
    Handles negation ('not bad', 'no problem', 'never failed') and intensifiers ('extremely', 'barely').
    """
    INTENSIFIERS = {
        "extremely": 1.8, "very": 1.4, "really": 1.3, "massively": 1.7, "catastrophically": 2.0,
        "severely": 1.6, "critical": 1.5, "hugely": 1.4, "totally": 1.4, "absolutely": 1.5,
        "slightly": 0.6, "somewhat": 0.7, "barely": 0.4, "hardly": 0.4, "a bit": 0.6
    }

    NEGATORS = {"not", "never", "no", "without", "hardly", "neither", "don't", "dont", "wasn't", "isnt", "won't"}

    # Word category lexicons with polarity & arousal weights
    LEXICON = {
        # Threat / Panic / Hostility -> Triggers Adrenaline & Threat (T)
        "threat": {
            "crash": 0.85, "crashed": 0.85, "broken": 0.75, "fatal": 0.95, "deadlock": 0.85,
            "outage": 0.90, "disaster": 0.95, "fire": 0.80, "catastrophe": 0.98, "exploit": 0.90,
            "vulnerability": 0.80, "hack": 0.85, "hacked": 0.90, "breach": 0.92, "compromised": 0.88,
            "panic": 0.90, "horrible": 0.80, "terrible": 0.80, "ruined": 0.85, "corrupted": 0.88,
            "idiot": 0.85, "useless": 0.80, "garbage": 0.75, "worst": 0.80, "stupid": 0.75,
            "danger": 0.80, "emergency": 0.90, "urgent": 0.75, "threat": 0.85, "attack": 0.90,
            "failing": 0.75, "failed": 0.70, "failure": 0.75, "kill": 0.85, "dying": 0.80,
            "loss": 0.70, "lost": 0.70, "erased": 0.90, "destroy": 0.85, "destroyed": 0.90
        },
        # Chronic Stress / Fatigue / Pressure -> Triggers Cortisol (C)
        "stress": {
            "burnout": 0.90, "exhausted": 0.85, "stress": 0.80, "stressed": 0.85, "overwhelmed": 0.85,
            "crunch": 0.75, "deadline": 0.70, "pressured": 0.75, "anxious": 0.75, "worry": 0.70,
            "worried": 0.75, "struggling": 0.70, "drowning": 0.80, "overtime": 0.65, "fatigue": 0.75,
            "tired": 0.65, "drained": 0.80, "insomnia": 0.75, "frustrated": 0.75, "hopeless": 0.85
        },
        # Reward / Achievement / Breakthrough -> Triggers Dopamine & Reward (R)
        "reward": {
            "success": 0.85, "successful": 0.85, "succeeded": 0.85, "won": 0.85, "win": 0.80,
            "winner": 0.85, "breakthrough": 0.95, "triumph": 0.95, "solved": 0.85, "solution": 0.80,
            "fixed": 0.80, "works": 0.75, "working": 0.70, "perfect": 0.90, "brilliant": 0.85,
            "excellent": 0.85, "amazing": 0.85, "awesome": 0.80, "fantastic": 0.85, "great": 0.75,
            "progress": 0.70, "milestone": 0.80, "optimized": 0.80, "speedup": 0.75, "faster": 0.70,
            "gain": 0.70, "profit": 0.75, "growth": 0.70, "improved": 0.75, "passed": 0.75
        },
        # Affection / Empathy / Team Bonding -> Triggers Oxytocin (O) & Serotonin (S)
        "bonding": {
            "thank": 0.75, "thanks": 0.75, "appreciate": 0.80, "grateful": 0.85, "gratitude": 0.85,
            "collaborate": 0.75, "together": 0.70, "partner": 0.75, "mentor": 0.80, "kind": 0.75,
            "caring": 0.80, "love": 0.90, "friend": 0.75, "team": 0.70, "proud": 0.85,
            "trust": 0.85, "trusted": 0.85, "honest": 0.75, "apology": 0.80, "sorry": 0.70,
            "forgive": 0.80, "support": 0.80, "helped": 0.75, "sweet": 0.75, "respect": 0.80
        },
        # Calming / Safety / Reassurance -> Triggers GABA (G) & Serotonin (S)
        "calm": {
            "calm": 0.85, "peace": 0.85, "peaceful": 0.85, "relax": 0.85, "relaxed": 0.85,
            "rest": 0.80, "safe": 0.85, "safety": 0.85, "secure": 0.80, "steady": 0.75,
            "breathe": 0.80, "stable": 0.80, "stabilized": 0.85, "fine": 0.70, "okay": 0.70,
            "quiet": 0.75, "relief": 0.85, "relieved": 0.85, "clear": 0.70, "settled": 0.75
        }
    }

    def parse_utterance(self, text: str) -> Dict[str, Any]:
        """
        Understands natural language text and calculates dynamic force vectors.
        """
        raw_text = str(text) if text is not None else ""
        sentences = re.split(r"[.!?;:\n]+", raw_text.lower())

        scores = {cat: 0.0 for cat in self.LEXICON}
        detected_cues = []

        window_size = 3
        for sentence in sentences:
            words = re.findall(r"\b[a-zA-Z0-9_\-']+\b", sentence)
            for i, word in enumerate(words):
                # Check negation in previous 2 words within the same clause/sentence
                is_negated = any(words[j] in self.NEGATORS for j in range(max(0, i - window_size + 1), i))

                # Check single-word or two-word ("a bit") intensifier
                multiplier = 1.0
                if i >= 2 and f"{words[i - 2]} {words[i - 1]}" in self.INTENSIFIERS:
                    multiplier = self.INTENSIFIERS[f"{words[i - 2]} {words[i - 1]}"]
                elif i > 0 and words[i - 1] in self.INTENSIFIERS:
                    multiplier = self.INTENSIFIERS[words[i - 1]]

                for cat, vocab in self.LEXICON.items():
                    if word in vocab:
                        weight = vocab[word] * multiplier
                        if is_negated:
                            if cat == "threat":
                                scores["calm"] += weight * 0.7
                                detected_cues.append(f"NOT {word} (-> relief)")
                            elif cat == "stress":
                                scores["calm"] += weight * 0.65
                                detected_cues.append(f"NOT {word} (-> relief)")
                            elif cat == "reward":
                                scores["threat"] += weight * 0.5
                                detected_cues.append(f"NOT {word} (-> disappointment)")
                            elif cat == "calm":
                                scores["stress"] += weight * 0.6
                                scores["threat"] += weight * 0.35
                                detected_cues.append(f"NOT {word} (-> unease)")
                            elif cat == "bonding":
                                scores["threat"] += weight * 0.45
                                detected_cues.append(f"NOT {word} (-> friction)")
                        else:
                            scores[cat] += weight
                            detected_cues.append(f"{word} ({cat})")

        # Non-linear saturating response
        def saturate(val: float, scale: float = 0.85) -> float:
            return 1.0 - math.exp(-scale * val)

        threat_norm = saturate(scores["threat"])
        stress_norm = saturate(scores["stress"])
        reward_norm = saturate(scores["reward"])
        bonding_norm = saturate(scores["bonding"])
        calm_norm = saturate(scores["calm"])

        # Composite continuous inputs:
        # R (Reward Drive): reward + bonding - threat*0.3
        # T (Threat Drive): threat + stress - calm*0.5
        r_composite = min(1.0, max(0.0, reward_norm * 0.8 + bonding_norm * 0.4 - threat_norm * 0.3))
        t_composite = min(1.0, max(0.0, threat_norm * 0.85 + stress_norm * 0.4 - calm_norm * 0.5))

        # Direct neuropeptide modulators (infusions)
        # bonding -> Oxytocin bump, calm -> GABA bump, stress -> Cortisol bump
        delta_oxytocin = bonding_norm * 0.15
        delta_gaba = calm_norm * 0.12
        delta_cortisol = stress_norm * 0.10

        return {
            "text": text,
            "R": float(r_composite),
            "T": float(t_composite),
            "delta_oxytocin": float(delta_oxytocin),
            "delta_gaba": float(delta_gaba),
            "delta_cortisol": float(delta_cortisol),
            "threat_score": float(threat_norm),
            "reward_score": float(reward_norm),
            "bonding_score": float(bonding_norm),
            "calm_score": float(calm_norm),
            "stress_score": float(stress_norm),
            "detected_cues": detected_cues
        }
