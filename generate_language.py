"""Interactive inference for a trained TRYING_AGI Causal Transformer language model."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from bpe_tokenizer import ASSISTANT, EOS_ID, SPECIAL_TOKENS, SYSTEM, USER
from transformer_language_model import TransformerLanguageModel


def load_model(
    checkpoint: str | Path,
    device: str | torch.device,
    lora_path: Optional[str | Path] = None,
):
    ckpt_path = Path(checkpoint)
    model, tokenizer, ck = TransformerLanguageModel.from_checkpoint(
        ckpt_path, device=device, lora_path=lora_path
    )
    if tokenizer is None:
        tok_name = ck.get("tokenizer_file") or "tokenizer.json"
        expected = ckpt_path.parent / tok_name
        raise FileNotFoundError(f"Matching tokenizer not found next to checkpoint: {expected}")
    model.eval()
    return model, tokenizer


def respond(
    model: TransformerLanguageModel,
    tokenizer,
    prompt: str,
    device: str | torch.device,
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.92,
) -> str:
    ids = tokenizer.format_chat_prompt(
        user_text=prompt,
        max_seq_len=max(1, model.config.max_seq_len - 1),
    )
    exempt_ids = tokenizer.whitespace_or_punct_ids()
    generated = model.generate(
        torch.tensor([ids], dtype=torch.long, device=device),
        eos_id=EOS_ID,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        no_repeat_penalty_ids=exempt_ids,
    )
    decoded = tokenizer.decode(generated, skip_special_tokens=False)
    for marker in (USER, ASSISTANT, SYSTEM, "<eos>"):
        decoded = decoded.split(marker)[0]
    for sp in SPECIAL_TOKENS:
        decoded = decoded.replace(sp, "")
    return decoded.strip()


def main() -> None:
    p = argparse.ArgumentParser(description="Generate text with TRYING_AGI Transformer")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--lora", default=None, help="Optional LoRA adapter checkpoint (.pt)")
    p.add_argument("--prompt", default="")
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.92)
    p.add_argument("--info", action="store_true", help="Print model parameter counts and config")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(a.checkpoint, device, lora_path=a.lora)
    if a.info:
        print(json.dumps(model.get_parameter_counts(), indent=2))
        if not a.prompt:
            return
    if a.prompt:
        print(
            respond(
                model,
                tokenizer,
                a.prompt,
                device,
                max_new_tokens=a.max_new_tokens,
                temperature=a.temperature,
                top_k=a.top_k,
                top_p=a.top_p,
            )
        )
        return

    print("TRYING_AGI Transformer language model. Type /exit to quit.")
    while True:
        prompt = input("\nYou: ").strip()
        if prompt.lower() in {"/exit", "/quit"}:
            break
        if prompt:
            print(
                "TRYING_AGI:",
                respond(
                    model,
                    tokenizer,
                    prompt,
                    device,
                    max_new_tokens=a.max_new_tokens,
                    temperature=a.temperature,
                    top_k=a.top_k,
                    top_p=a.top_p,
                ),
            )


if __name__ == "__main__":
    main()
