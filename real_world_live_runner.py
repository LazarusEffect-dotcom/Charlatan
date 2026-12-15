"""
Real-World Affective LLM Live Runner & Dynamic Training System
Connects continuous neuro-affective dynamics (x86-64 SSE SIMD Assembly) to real-world data:
- Live Internet Feeds (Hacker News API)
- Real Incident Postmortems (CrowdStrike, Cloudflare, GitLab)
- Custom Web Scraper for any website URL
- Model Training & Steered LLM Generation
"""

import os
import sys
import argparse
import json
import time
import torch
import numpy as np

from affective_neural_network import VectorisedEmotionRNN, AnthropicAffectiveLLMBridge
from neural_assembly import AssemblyReceptorEngine
from real_world_datasets import REAL_INCIDENT_TIMELINES, RealWorldWebFeeder, get_training_corpus
from affective_nlp_encoder import RealWorldAffectiveNLPEncoder
from train_affective_engine import train_model

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


def render_sparkline(values, width=24):
    chars = ["_", ".", "-", "=", "+", "*", "#", "%", "@"]
    if not values:
        return chars[0] * width
    min_v, max_v = min(values), max(values)
    if abs(max_v - min_v) < 1e-6:
        return chars[0] * width
    indices = np.linspace(0, len(values) - 1, width, dtype=int)
    return "".join(chars[int(((values[i] - min_v) / (max_v - min_v)) * (len(chars) - 1))] for i in indices)


def run_live_pipeline(mode: str = "live_web", custom_url: str = None, max_events: int = 15):
    print("=" * 88)
    print("REAL-WORLD AFFECTIVE ENGINE: HARDWARE-ACCELERATED LIVE STREAM")
    print("Core Execution Engine: Native x86-64 SSE SIMD Assembly (neural_core.dll)")
    print(f"Mode: {mode.upper()}" + (f" | URL: {custom_url}" if custom_url else ""))
    print("=" * 88)

    encoder = RealWorldAffectiveNLPEncoder()
    rnn = VectorisedEmotionRNN(dt=0.05)
    bridge = AnthropicAffectiveLLMBridge(d_model=128)
    h_t = rnn.h_baseline.unsqueeze(0).clone()

    # Ingest real events
    events = []
    if mode == "live_web":
        print("\n[Stream] Connecting to Live Hacker News API...")
        hn_items = RealWorldWebFeeder.fetch_live_hacker_news(limit=max_events)
        for s in hn_items:
            r, t, _ = encoder.encode(s["text"])
            events.append({
                "title": s["title"],
                "text": s["text"],
                "R": r,
                "T": t,
                "meta": f"HN Score {s['score']} | {s['comments']} comments"
            })
    elif mode == "website" and custom_url:
        print(f"\n[Stream] Scraping real text from website: {custom_url}...")
        paragraphs = RealWorldWebFeeder.scrape_website_texts(custom_url, max_paragraphs=max_events)
        for p in paragraphs:
            p_text = p.get("text", "") if isinstance(p, dict) else str(p)
            if not p_text.strip():
                continue
            r, t, _ = encoder.encode(p_text)
            events.append({
                "title": p_text[:60] + ("..." if len(p_text) > 60 else ""),
                "text": p_text,
                "R": r,
                "T": t,
                "meta": "Scraped Web Segment"
            })
    else: # Incidents mode
        print("\n[Stream] Ingesting Real-World Infrastructure Outage & Disaster Corpus...")
        for incident in REAL_INCIDENT_TIMELINES:
            for ev in incident["events"]:
                r, t, _ = encoder.encode(ev["text"])
                events.append({
                    "title": f"[{incident['name']}] {ev['time']}",
                    "text": ev["text"],
                    "R": max(r, max(0.0, ev["sentiment"])),
                    "T": max(t, ev["severity"]),
                    "meta": incident["category"]
                })

    print(f"[Stream] Processing {len(events)} real-world events through SIMD Assembly kernel...\n")

    history = []
    d_history, a_history, c_history = [], [], []

    for idx, ev in enumerate(events, 1):
        r_val = ev["R"]
        t_val = ev["T"]

        # Dynamic physiological closed-loop feedback
        current_C = h_t[0, 6].item()
        if current_C > 0.5:
            t_val = min(1.0, t_val + 0.15 * (current_C - 0.5))
        current_E = h_t[0, 3].item()
        effective_T = max(0.0, t_val - 0.35 * current_E)

        x_t = torch.tensor([[r_val, effective_T]], dtype=torch.float32)

        # Step through Assembly SIMD hardware kernel
        h_t = rnn.step_assembly(h_t, x_t)

        cog = bridge.compute_cognitive_modulation(h_t[0])
        steer_vec = bridge.generate_steering_vector(h_t)

        d_val = h_t[0, 0].item()
        a_val = h_t[0, 4].item()
        c_val = h_t[0, 6].item()

        d_history.append(d_val)
        a_history.append(a_val)
        c_history.append(c_val)

        print(f"[{idx:02d}] {ev['title'][:44]:<44}")
        print(f"     Inputs: Reward={r_val:.2f}, Threat={effective_T:.2f} ({ev['meta']})")
        print(f"     Affect: D={d_val:.2f} S={h_t[0,1]:.2f} O={h_t[0,2]:.2f} | A={a_val:.2f} N={h_t[0,5]:.2f} C={c_val:.2f} G={h_t[0,7]:.2f}")
        print(f"     LLM Steer: Temp={cog['effective_temperature']:.2f} | FocusBeta={cog['attention_entropy_beta']:.2f} | "
              f"MemBW={cog['memory_bandwidth']:.2f} | Defensiveness={cog['threat_defensiveness']:.2f}")
        print("-" * 88)

        history.append({
            "step": idx,
            "title": ev["title"],
            "R": r_val,
            "T": effective_T,
            "h_state": h_t[0].tolist(),
            **cog
        })

    # Sparklines
    print("\n" + "=" * 88)
    print("PHYSIOLOGICAL TRAJECTORY SUMMARY OVER REAL-WORLD DATA")
    print("=" * 88)
    if d_history:
        print(f"Dopamine (Reward/Drive)  : {render_sparkline(d_history)} [Min: {min(d_history):.2f}, Max: {max(d_history):.2f}]")
        print(f"Adrenaline (Acute Shock) : {render_sparkline(a_history)} [Min: {min(a_history):.2f}, Max: {max(a_history):.2f}]")
        print(f"Cortisol (Chronic Stress): {render_sparkline(c_history)} [Min: {min(c_history):.2f}, Max: {max(c_history):.2f}]")
    else:
        print("No events were ingested for this run.")
    print("=" * 88)

    with open("real_world_trajectory.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print("Logged trajectory to real_world_trajectory.json.")


def main():
    parser = argparse.ArgumentParser(description="Real-World Affective LLM Live Runner & Trainer")
    parser.add_argument("--mode", choices=["live_web", "incidents", "website"], default="live_web",
                        help="Data stream source: live_web (HackerNews), incidents (outages), or website")
    parser.add_argument("--url", type=str, default=None, help="Target website URL when --mode website is selected")
    parser.add_argument("--train", action="store_true", help="Run training optimization on real-world datasets")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--max_events", type=int, default=12, help="Max real events to stream")

    args = parser.parse_args()

    if args.train:
        train_model(epochs=args.epochs, use_live_web_data=True)
    else:
        run_live_pipeline(mode=args.mode, custom_url=args.url, max_events=args.max_events)


if __name__ == "__main__":
    main()
