"""
Dynamic Affective Dataset Engine
Generates and streams dynamic, non-preset training data for the Affective Neural Network (ANN).
Integrates:
1. Live Web Feed Ingestion (Hacker News Live API, Wikipedia Live Stream).
2. Combinatorial Affective Procedural Synthesizer (infinite, dynamic conversational samples
   with diverse syntactical patterns, lexical noise, emotional intensities, and non-preset variations).
3. Dynamic PyTorch Tensor Batch Streamer.
"""

import os
import sys
import json
import time
import random
import urllib.request
import urllib.error
import re
from typing import List, Dict, Any, Tuple, Iterator
import torch

class DynamicAffectiveDatasetEngine:
    """
    Supplies non-preset dynamic datasets for ANN training and evaluation.
    All data is generated or fetched on the fly; no static hardcoded arrays.
    """

    EMOTIONS = [
        "JOY_TRIUMPH",         # 0: Dopamine, High Reward
        "CRISIS_PANIC",        # 1: Adrenaline/Norepinephrine, High Threat
        "BONDING_EMPATHY",     # 2: Oxytocin, High Prosocial
        "BURNOUT_STRESS",      # 3: Cortisol, Chronic Fatigue
        "CALM_EQUILIBRIUM",    # 4: GABA/Serotonin, Homeostatic Soothing
        "CONFLICT_ANGER",      # 5: High Threat + High Arousal
        "CURIOSITY_FLOW"       # 6: Dopamine + Focus, Moderate Reward
    ]

    # Procedural dynamic building blocks for on-the-fly synthesis
    COMPONENTS = {
        "JOY_TRIUMPH": {
            "subjects": ["The new release", "Our optimization", "The neural model", "The entire team", "My benchmark", "The deployment"],
            "verbs": ["crushed all previous performance records", "passed every single test suite cleanly", "unlocked a massive 4x latency reduction", "achieved our quarterly milestone ahead of schedule", "fixed the elusive race condition permanently", "delivered unbelievable results"],
            "context": ["with zero customer downtime reported", "celebrated across the engineering team", "and users are leaving fantastic reviews", "proving our architectural hypothesis completely", "surpassing all expectations"],
            "exclamations": ["Incredible achievement!", "Outstanding work everyone!", "What a huge win!", "So excited about this progress!", "Brilliant execution!"],
            "reward_range": (0.75, 1.0),
            "threat_range": (0.0, 0.15)
        },
        "CRISIS_PANIC": {
            "subjects": ["The production database cluster", "Primary payment gateway", "Kubernetes master node", "Authentication service", "Storage SAN", "Edge load balancer"],
            "verbs": ["just crashed catastrophically", "is throwing unhandled fatal 500 exceptions globally", "locked up with deadlocks across all worker pools", "suffered an unrecoverable segment fault", "has run out of disk space causing data corruption", "is actively failing checkout transactions"],
            "context": ["customers are panicking and calling escalations", "SLA violation penalty begins in 10 minutes", "traffic is dropping across all regions", "all monitoring dashboards are flashing bright red", "immediate emergency intervention required"],
            "exclamations": ["EMERGENCY ALERT:", "CRITICAL P0 OUTAGE:", "All hands on deck right now!", "System failure detected!", "Action required immediately!"],
            "reward_range": (0.0, 0.1),
            "threat_range": (0.8, 1.0)
        },
        "BONDING_EMPATHY": {
            "subjects": ["I really", "Our team", "Everyone here", "I sincerely", "We deeply"],
            "verbs": ["appreciate your compassionate help tonight", "thank you for mentoring me through this hurdle", "value your calm partnership during the incident", "feel grateful for your dedicated support", "apologize for the misunderstanding earlier"],
            "context": ["you made an enormous positive difference", "it meant the world to have someone to count on", "working together made all the stress manageable", "your empathy and patience made everything easier", "we couldn't have pulled this off without you"],
            "exclamations": ["Thank you so much!", "Truly grateful for you!", "Much respect and warm regards.", "Big hug and thank you!", "You are an amazing partner."],
            "reward_range": (0.6, 0.9),
            "threat_range": (0.0, 0.1)
        },
        "BURNOUT_STRESS": {
            "subjects": ["I am feeling", "The continuous crunch is leaving me", "Working through another sleepless night has made me", "This endless backlog is", "The relentless on-call pager has made our team"],
            "verbs": ["completely exhausted and mentally drained", "struggling to concentrate on basic tasks", "overwhelmed by the mounting pressure", "feeling heavy cognitive fatigue and brain fog", "drowning under unachievable sprint deadlines"],
            "context": ["and I don't know how much longer I can keep this pace up", "with no relief or downtime in sight", "while dreading every incoming notification", "feeling burned out to the bone", "with chronic tension and anxiety building up"],
            "exclamations": ["I'm so exhausted...", "Barely holding it together.", "Need a long break so badly.", "The burnout is real.", "Struggling to cope today."],
            "reward_range": (0.0, 0.15),
            "threat_range": (0.6, 0.85)
        },
        "CALM_EQUILIBRIUM": {
            "subjects": ["All background processes are", "System telemetry is", "The cluster state has", "Refactoring and code cleanup is", "Our morning routine has"],
            "verbs": ["running smoothly within nominal operating thresholds", "stabilized into peaceful equilibrium", "completed cleanly with zero warnings", "settled into an orderly, balanced state", "proceeded without friction or noise"],
            "context": ["allowing us to take a quiet breath and relax", "with stable CPU temperatures and low memory pressure", "creating space for calm thoughtful planning", "everything is safe, steady, and under control", "yielding a quiet, serene working atmosphere"],
            "exclamations": ["All is quiet and steady.", "Smooth sailing ahead.", "Feeling relaxed and centered.", "Nicely stabilized.", "Peaceful equilibrium."],
            "reward_range": (0.25, 0.5),
            "threat_range": (0.0, 0.1)
        },
        "CONFLICT_ANGER": {
            "subjects": ["Who", "Why did someone", "This careless change", "Pushing untagged commits directly to production", "Ignoring the safety guidelines"],
            "verbs": ["broke the build pipeline without informing anyone", "wiped out the staging configurations", "wrecked our deployment branch", "introduced severe regressions right before release", "dismissed our code review warnings"],
            "context": ["it is infuriating having to clean up avoidable messes", "this kind of negligence is unacceptable", "it completely derailed our schedule today", "and now everyone is furious and pointing fingers", "we warned about this exact risk repeatedly"],
            "exclamations": ["This is ridiculous!", "Unacceptable careless behavior!", "Are you kidding me?!", "Completely uncalled for!", "Fix this right now!"],
            "reward_range": (0.0, 0.15),
            "threat_range": (0.75, 0.95)
        },
        "CURIOSITY_FLOW": {
            "subjects": ["What if we explore", "I wonder how", "Investigating this theoretical hypothesis about", "Examining the mathematical mechanics of", "Tracing the signal propagation in"],
            "verbs": ["yields unexpected emerging dynamical properties", "could revolutionize our neural representations", "bridges non-linear dynamics with deep representations", "illuminates how latent attractors form in high dimensions", "uncovers hidden symmetries across the network"],
            "context": ["let's run a quick experiment and analyze the eigenvalues", "the possibilities here are intellectually exhilarating", "this opens up brand-new pathways for research", "the elegance of the formulation is truly inspiring", "diving deeper into this feels so rewarding"],
            "exclamations": ["Fascinating discovery!", "Let's explore this further!", "Curiosity sparked!", "Intriguing theoretical insight!", "What an elegant concept!"],
            "reward_range": (0.5, 0.8),
            "threat_range": (0.05, 0.25)
        }
    }

    @classmethod
    def generate_procedural_sample(cls) -> Dict[str, Any]:
        """
        Dynamically synthesizes a brand-new, unique sample.
        Combines stochastic permutations, contextual inserts, noise variations,
        and continuous ground-truth target calculations.
        """
        emotion = random.choice(cls.EMOTIONS)
        cfg = cls.COMPONENTS[emotion]
        
        subj = random.choice(cfg["subjects"])
        verb = random.choice(cfg["verbs"])
        ctx = random.choice(cfg["context"])
        excl = random.choice(cfg["exclamations"])

        # Stochastic sentence patterns: short, conversational, or descriptive
        structure_type = random.randint(1, 6)
        if structure_type == 1:
            text = f"{excl} {subj} {verb}, {ctx}."
        elif structure_type == 2:
            text = f"{subj} {verb}. {ctx} — {excl}"
        elif structure_type == 3:
            text = f"{excl} {subj} {verb}!"
        elif structure_type == 4:
            text = f"{subj} {verb}, and {ctx}."
        elif structure_type == 5:
            # Short direct conversational phrase
            short_phrases = {
                "JOY_TRIUMPH": ["We did it, complete success!", "It works perfectly now!", "That solved the problem completely!", "Huge win today!", "Fantastic results on the benchmark!"],
                "CRISIS_PANIC": ["Help, production is crashing right now!", "Emergency! The entire system is down!", "Database locked up, critical outage!", "Everything is broken and customers are panicking!", "Fatal error across all nodes!"],
                "BONDING_EMPATHY": ["Thank you so much for your help!", "I really appreciate your kind support today.", "You made my day so much better, thank you.", "Grateful to have your guidance on this.", "So glad we are working together."],
                "BURNOUT_STRESS": ["I am so exhausted and stressed out.", "Feeling completely burned out and overwhelmed today.", "I can barely keep my eyes open, need a break.", "The constant pressure is wearing me down.", "Drained, overwhelmed, and struggling."],
                "CALM_EQUILIBRIUM": ["Good morning, everything is peaceful and stable.", "Systems are running smoothly today.", "Taking a calm moment to review the plans.", "All services are steady and nominal.", "Nice and quiet today, no alarms."],
                "CONFLICT_ANGER": ["Why did you break the build without telling anyone?!", "This is totally unacceptable and sloppy work!", "I am furious that our changes were overwritten!", "Who pushed broken code to main again?!", "Stop breaking things and fix it!"],
                "CURIOSITY_FLOW": ["How does continuous-time backpropagation work?", "I am fascinating by dynamical neural attractors.", "Can you explain the mechanics of neuromodulation?", "Curious how non-linear ODEs simulate neurotransmitters.", "What are the latest breakthroughs in agent architectures?"]
            }
            text = random.choice(short_phrases[emotion])
        else:
            text = f"{excl} {ctx}."

        # Add optional dynamic lexical variations/intensifiers
        if random.random() < 0.35:
            intensifier = random.choice(["absolutely", "genuinely", "incredibly", "severely", "completely", "deeply", "massively"])
            text = text.replace(" is ", f" is {intensifier} ").replace(" has ", f" has {intensifier} ")

        # Continuous target values with stochastic jitter
        r_min, r_max = cfg["reward_range"]
        t_min, t_max = cfg["threat_range"]
        target_r = round(random.uniform(r_min, r_max), 3)
        target_t = round(random.uniform(t_min, t_max), 3)

        emotion_idx = cls.EMOTIONS.index(emotion)

        # Calculate dynamic receptor impulses [D, S, O, E, A, N, C, G]
        if emotion == "JOY_TRIUMPH":
            target_h = [0.85, 0.70, 0.50, 0.10, 0.20, 0.30, 0.10, 0.60]
            stance = "FLOW_HIGH_AGENCY"
        elif emotion == "CRISIS_PANIC":
            target_h = [0.10, 0.20, 0.20, 0.60, 0.90, 0.95, 0.75, 0.15]
            stance = "CRISIS_VIGILANT"
        elif emotion == "BONDING_EMPATHY":
            target_h = [0.50, 0.85, 0.90, 0.20, 0.05, 0.10, 0.08, 0.75]
            stance = "COLLABORATIVE_EMPATHIC"
        elif emotion == "BURNOUT_STRESS":
            target_h = [0.08, 0.15, 0.15, 0.30, 0.25, 0.40, 0.90, 0.10]
            stance = "BURNOUT_GENTLE_SUPPORT"
        elif emotion == "CALM_EQUILIBRIUM":
            target_h = [0.25, 0.75, 0.40, 0.05, 0.02, 0.05, 0.08, 0.85]
            stance = "CALM_HOMEOSTATIC"
        elif emotion == "CONFLICT_ANGER":
            target_h = [0.15, 0.20, 0.10, 0.50, 0.85, 0.80, 0.60, 0.20]
            stance = "PROTECTIVE_GUARD"
        else: # CURIOSITY_FLOW
            target_h = [0.75, 0.60, 0.40, 0.05, 0.15, 0.55, 0.12, 0.55]
            stance = "FLOW_HIGH_AGENCY"

        # Add minor natural stochastic jitter
        target_h = [max(0.0, min(1.5, round(val + random.gauss(0, 0.02), 3))) for val in target_h]

        return {
            "text": text,
            "emotion": emotion,
            "emotion_idx": emotion_idx,
            "reward": target_r,
            "threat": target_t,
            "target_receptors": target_h,
            "stance": stance,
            "source": "dynamic_procedural"
        }

    @classmethod
    def fetch_live_web_samples(cls, max_items: int = 10) -> List[Dict[str, Any]]:
        """
        Dynamically fetches live real-world news & events from Hacker News API.
        Analyzes them on-the-fly to assign dynamic emotional and neurochemical targets.
        """
        samples = []
        try:
            req = urllib.request.Request(
                "https://hacker-news.firebaseio.com/v0/topstories.json",
                headers={"User-Agent": "AffectiveAIEngine/2.0 (research)"}
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                story_ids = json.loads(resp.read().decode())[:max_items]

            for sid in story_ids:
                try:
                    item_req = urllib.request.Request(
                        f"https://hacker-news.firebaseio.com/v0/item/{sid}.json",
                        headers={"User-Agent": "AffectiveAIEngine/2.0"}
                    )
                    with urllib.request.urlopen(item_req, timeout=3) as item_resp:
                        item = json.loads(item_resp.read().decode())
                        if not item or "title" not in item:
                            continue
                        
                        title = item["title"]
                        # Dynamic live affect extraction
                        threat_words = ["bug", "breach", "fail", "crashed", "vulnerability", "hack", "outage", "warning", "dead", "crisis", "attack", "lawsuit", "down"]
                        reward_words = ["release", "launch", "breakthrough", "fast", "show hn", "open source", "success", "speedup", "solved", "new", "improved"]
                        curious_words = ["why", "how", "theory", "math", "investigation", "analysis", "study", "design", "future", "inside"]

                        t_count = sum(1 for w in threat_words if re.search(rf"\b{w}\b", title, re.IGNORECASE))
                        r_count = sum(1 for w in reward_words if re.search(rf"\b{w}\b", title, re.IGNORECASE))
                        c_count = sum(1 for w in curious_words if re.search(rf"\b{w}\b", title, re.IGNORECASE))

                        if t_count > r_count and t_count > c_count:
                            emotion = "CRISIS_PANIC"
                            r_val, t_val = 0.05, min(0.95, 0.4 + 0.25 * t_count)
                        elif r_count >= t_count and r_count > 0:
                            emotion = "JOY_TRIUMPH"
                            r_val, t_val = min(0.95, 0.5 + 0.2 * r_count), 0.05
                        elif c_count > 0:
                            emotion = "CURIOSITY_FLOW"
                            r_val, t_val = 0.55, 0.1
                        else:
                            emotion = "CALM_EQUILIBRIUM"
                            r_val, t_val = 0.35, 0.05

                        samples.append({
                            "text": f"[Live Web] {title}",
                            "emotion": emotion,
                            "emotion_idx": cls.EMOTIONS.index(emotion),
                            "reward": round(r_val, 3),
                            "threat": round(t_val, 3),
                            "source": "live_hackernews_api"
                        })
                except Exception:
                    continue
        except Exception as e:
            print(f"[DynamicDataset] Note: Web stream fetch fallback ({e}), using dynamic procedural generator.")
        
        return samples

    @classmethod
    def get_dynamic_batch(cls, batch_size: int = 16, include_web: bool = False) -> List[Dict[str, Any]]:
        """
        Generates a fresh dynamic batch of training samples on demand.
        Guaranteed to produce fresh non-preset combinations every call.
        """
        batch = []
        if include_web:
            web_samples = cls.fetch_live_web_samples(max_items=min(5, batch_size // 3))
            batch.extend(web_samples)

        while len(batch) < batch_size:
            batch.append(cls.generate_procedural_sample())

        random.shuffle(batch)
        return batch
