"""
Interactive Self-Updating Emotional Agent & LLM Stance Controller
Live interface that updates emotional state and trajectory dynamically from words.
Uses hardware-accelerated SIMD Assembly (neural_core.dll).
"""

import os
import sys
import time
from self_updating_emotional_engine import SelfUpdatingEmotionalEngine

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


def display_update(result: dict):
    u = result["utterance"]
    cues = result["semantic_analysis"]["detected_cues"]
    cues_str = ", ".join(cues) if cues else "Neutral semantics"
    r_eff = result["semantic_analysis"]["R_eff"]
    t_eff = result["semantic_analysis"]["T_eff"]
    h = result["h_state"]
    vel = result["trajectory_velocity"]
    shift = result["dominant_shift"]
    cog = result["cognitive_steering"]

    print("\n" + "=" * 80)
    print(f"WORD INPUT: \"{u}\"")
    print("-" * 80)
    print(f"  * Semantic Comprehension: {cues_str}")
    print(f"  * Dynamic Drives        : Reward={r_eff:.2f} | Threat={t_eff:.2f}")
    print(f"  * Trajectory Shift      : >> {shift} <<")
    print("-" * 80)
    print("  * 8-Receptor State (SSE SIMD Assembly Kernel):")
    print(f"      Dopamine (D) = {h['Dopamine']:<5} (Δ {vel['Dopamine']:+0.3f}) | "
          f"Serotonin (S) = {h['Serotonin']:<5} (Δ {vel['Serotonin']:+0.3f})")
    print(f"      Oxytocin (O) = {h['Oxytocin']:<5} (Δ {vel['Oxytocin']:+0.3f}) | "
          f"Endorphin (E) = {h['Endorphins']:<5} (Δ {vel['Endorphins']:+0.3f})")
    print(f"      Adrenaline(A)= {h['Adrenaline']:<5} (Δ {vel['Adrenaline']:+0.3f}) | "
          f"Norepineph(N)= {h['Norepinephrine']:<5} (Δ {vel['Norepinephrine']:+0.3f})")
    print(f"      Cortisol  (C)= {h['Cortisol']:<5} (Δ {vel['Cortisol']:+0.3f}) | "
          f"GABA      (G)= {h['GABA']:<5} (Δ {vel['GABA']:+0.3f})")
    print("-" * 80)
    print("  * LLM Cognitive Stance:")
    print(f"      Affective Mode       : [{cog['affective_stance']}]")
    print(f"      Generation Temp (T)  : {cog['effective_temperature']:.2f} (Exploration vs Determinism)")
    print(f"      Attention Entropy(β) : {cog['attention_entropy_beta']:.2f} (Noradrenergic Focus Sharpening)")
    print(f"      Memory Bandwidth     : {cog['memory_bandwidth']:.2f} (Context Retention Gate)")
    print(f"      Threat Defensiveness : {cog['threat_defensiveness']:.2f} (Refusal & Safety Gating)")
    print(f"      Prosocial Warmth     : {cog['prosocial_warmth']:.2f} (Empathy & Collaboration)")
    if result.get("blocked"):
        print("-" * 80)
        print(f"  * Constitutional Safety Guard ({result.get('safety_category', 'policy')}):")
        print(f"      {result.get('refusal_response', '')}")
    print("=" * 80 + "\n")


def run_interactive():
    engine = SelfUpdatingEmotionalEngine()

    print("=" * 80)
    print("   SELF-UPDATING EMOTIONAL ENGINE - LIVE ADAPTIVE RECEPTOR CONTROLLER   ")
    print("   Hardware Kernel: Native x86-64 SSE SIMD Assembly (neural_core.dll)   ")
    print("=" * 80)
    print("Instructions:")
    print("  - Type any sentence, feedback, emergency alert, or words.")
    print("  - The engine reads semantics, updates emotional states via Assembly,")
    print("    and bends future trajectories in real time.")
    print("  - Commands: '/status' (view state), '/reset' (homeostasis), '/demo' (run script), '/exit'\n")
    print("Current State:")
    print(engine.get_status_visual())
    print("\n")

    while True:
        try:
            line = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting session. State persisted to live_emotional_state.json.")
            break

        if not line:
            continue

        if line.lower() == "/exit":
            print("Session ended. Persistent emotional state saved.")
            break
        elif line.lower() == "/reset":
            engine.reset_to_homeostasis()
            print("[System] Reset to homeostatic equilibrium.")
            print(engine.get_status_visual())
            continue
        elif line.lower() == "/status":
            print("[System] Current Receptor Values:")
            print(engine.get_status_visual())
            cog = engine.get_cognitive_steering()
            print(f"Cognitive Stance: {cog['affective_stance']} | Temp={cog['effective_temperature']} | Defensiveness={cog['threat_defensiveness']}")
            continue
        elif line.lower() == "/demo":
            run_demo_dialogue(engine)
            continue

        # Process words live
        result = engine.process_external_words(line)
        display_update(result)


def run_demo_dialogue(engine: SelfUpdatingEmotionalEngine = None):
    """Runs a live multi-turn sequence showing real-time trajectory bending."""
    if engine is None:
        engine = SelfUpdatingEmotionalEngine()

    dialogue = [
        "Good morning team, let's review the deployment plan for today.",
        "CRITICAL ERROR: Production database server crashed! Data corruption detected!",
        "Why is everything so broken? Customers are complaining and panicking!",
        "Wait, hold on. It is not corrupted, no permanent data loss occurred.",
        "Root cause identified: quick fix deployed, all unit tests passed with flying colors!",
        "Incredible job! Thank you so much for pairing with me through this crisis, really appreciate your calm partnership.",
        "All systems are green, safe, and stable. Let's take a break and decompress."
    ]

    print("\n>>> STARTING DYNAMIC LIVE DIALOGUE STREAM (Trajectorial Adaptation) <<<\n")
    for utterance in dialogue:
        time.sleep(0.5)
        res = engine.process_external_words(utterance)
        display_update(res)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        run_demo_dialogue()
    else:
        run_interactive()
