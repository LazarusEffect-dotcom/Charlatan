"""Interactive multi-turn chat with the trained TRYING_AGI Transformer language model."""
from __future__ import annotations

import argparse
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from transformer_chat import TransformerConversationEngine


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-turn chat with TRYING_AGI Transformer")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--lora", default=None, help="Optional LoRA adapter checkpoint (.pt)")
    p.add_argument("--memory-db", default="data/agi_transformer_memory.sqlite3")
    p.add_argument("--conversation-id", default="default")
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    a = p.parse_args()

    engine = TransformerConversationEngine(
        a.checkpoint,
        memory_db=a.memory_db,
        lora_path=a.lora,
    )
    counts = engine.model.get_parameter_counts()
    lora_label = f"LoRA(rank={counts['lora_config']['rank']})" if counts["is_lora_enabled"] else "Full"
    print(
        f"TRYING_AGI Transformer chat ready | params={counts['total_parameters']:,} | "
        f"vocab={counts['vocab_size']:,} | dim={counts['hidden_dim']:,} | "
        f"layers={counts['num_layers']} | heads={counts['n_heads']}/{counts['n_kv_heads']} | "
        f"mode={lora_label} | mem_fp16={counts['memory_fp16_mb']} MB"
    )
    print("Commands: /exit, /remember <fact>")
    while True:
        prompt = input("\nYou: ").strip()
        if prompt.lower() in {"/exit", "/quit"}:
            break
        if prompt.startswith("/remember "):
            engine.remember(prompt[len("/remember ") :])
            print("TRYING_AGI: Saved that memory.")
            continue
        if prompt:
            answer = engine.respond(prompt, a.conversation_id, a.max_new_tokens, a.temperature)
            print("TRYING_AGI:", answer)


if __name__ == "__main__":
    main()
