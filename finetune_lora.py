"""Stage 2: Parameter-Efficient LoRA Fine-Tuning for TRYING_AGI Transformer.

Loads a pre-trained `TransformerLanguageModel` checkpoint, freezes 100% of base
weights, attaches trainable LoRA adapters (plus AffectiveConditioningBridge),
and trains strictly on `<|assistant|>` response tokens across single-turn or
multi-turn conversations (all `<|system|>` and `<|user|>` tokens masked with `-100`).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from bpe_tokenizer import ASSISTANT, BOS_ID, SYSTEM, USER, BPETokenizer
from language_data import read_rows
from transformer_language_model import TransformerLanguageModel

_ROLE_PATTERN = re.compile(r"(<\|system\|>|<\|user\|>|<\|assistant\|>)")


def _normalize_role(raw_role: Any) -> Optional[str]:
    role = str(raw_role or "").strip().lower()
    if role in ("system", "sys"):
        return "system"
    if role in ("user", "human", "prompter", "question"):
        return "user"
    if role in ("assistant", "gpt", "bot", "model", "answer", "response"):
        return "assistant"
    return None


def extract_chat_conversations(data_paths: List[str]) -> List[Dict[str, Any]]:
    """Extract single-turn and multi-turn conversations with optional `h_state`."""
    conversations: List[Dict[str, Any]] = []
    seen = set()

    def _add_conv(
        turns: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        h_state: Optional[List[float]] = None,
    ) -> None:
        cleaned: List[Dict[str, str]] = []
        sys_parts: List[str] = [system_prompt.strip()] if system_prompt and system_prompt.strip() else []
        for t in turns:
            role = _normalize_role(t.get("role"))
            content = str(t.get("content") or "").strip()
            if not role or not content:
                continue
            if role == "system":
                sys_parts.append(content)
            else:
                cleaned.append({"role": role, "content": content})

        has_user = any(t["role"] == "user" for t in cleaned)
        has_asst = any(t["role"] == "assistant" for t in cleaned)
        if not (has_user and has_asst):
            return

        key = (
            cleaned[0]["content"][:60],
            cleaned[-1]["content"][:60],
            len(cleaned),
        )
        if key in seen:
            return
        seen.add(key)

        item: Dict[str, Any] = {"turns": cleaned}
        if sys_parts:
            item["system_prompt"] = "\n".join(sys_parts)
        if isinstance(h_state, (list, tuple)) and len(h_state) == 8:
            item["h_state"] = [float(v) for v in h_state]
        conversations.append(item)

    for raw_path in data_paths:
        p = Path(raw_path)
        files = [p] if p.is_file() else (sorted(p.rglob("*")) if p.is_dir() else [])
        for f in files:
            if not f.is_file() or f.suffix.lower() not in {".jsonl", ".json", ".csv", ".txt", ".md"}:
                continue
            if f.name == "tokenizer.json":
                continue
            for row in read_rows(f):
                if not isinstance(row, dict):
                    continue
                h_state = row.get("target_receptors") or row.get("h_state")
                sys_prompt = str(row.get("system") or row.get("system_prompt") or "").strip() or None

                # 1. Multi-turn `messages` / `conversations` schema (SmolTalk / ShareGPT / OpenAI)
                msg_list = row.get("messages") or row.get("conversations")
                if isinstance(msg_list, list) and len(msg_list) >= 2:
                    turns = []
                    for m in msg_list:
                        if isinstance(m, dict):
                            role = m.get("role") or m.get("from")
                            content = m.get("content") or m.get("value") or m.get("text") or ""
                            turns.append({"role": role, "content": str(content)})
                    _add_conv(turns, system_prompt=sys_prompt, h_state=h_state)
                    continue

                # 2. Multi-turn `dialog` / `dialogue` / `utterances` schema (DailyDialog)
                dialogue = row.get("dialog") or row.get("dialogue") or row.get("utterances")
                if isinstance(dialogue, list) and len(dialogue) >= 2:
                    turns = []
                    for i, val in enumerate(dialogue):
                        txt = val.get("text", "") if isinstance(val, dict) else str(val)
                        role = "assistant" if (i % 2 == 1) else "user"
                        turns.append({"role": role, "content": txt})
                    _add_conv(turns, system_prompt=sys_prompt, h_state=h_state)
                    continue

                # 3. Single-turn prompt/response schema
                prompt = str(
                    row.get("user_text")
                    or row.get("prompt")
                    or row.get("instruction")
                    or row.get("question")
                    or ""
                ).strip()
                response = str(
                    row.get("response")
                    or row.get("answer")
                    or row.get("output")
                    or row.get("completion")
                    or ""
                ).strip()
                extra = str(row.get("input") or "").strip()
                if prompt and extra and extra != prompt:
                    prompt = f"{prompt}\n{extra}"
                if prompt and response and prompt != response:
                    _add_conv(
                        [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": response},
                        ],
                        system_prompt=sys_prompt,
                        h_state=h_state,
                    )
                    continue

                # 4. Pre-formatted multi-turn <|user|> / <|assistant|> text block
                text = str(row.get("text") or "").strip()
                if USER in text and ASSISTANT in text:
                    parts = _ROLE_PATTERN.split(text)
                    turns = []
                    cur_role: Optional[str] = None
                    for part in parts:
                        if part in (SYSTEM, USER, ASSISTANT):
                            cur_role = part.strip("<|>")
                        elif cur_role and part.strip():
                            turns.append({"role": cur_role, "content": part.strip()})
                    _add_conv(turns, system_prompt=sys_prompt, h_state=h_state)

    return conversations


def extract_chat_pairs(data_paths: List[str]) -> List[Dict[str, Any]]:
    """Backward-compatible wrapper returning extracted chat conversations."""
    return extract_chat_conversations(data_paths)


def encode_masked_conversation(
    tokenizer: BPETokenizer,
    turns: List[Dict[str, str]],
    max_seq_len: int,
    system_prompt: Optional[str] = None,
) -> Tuple[List[int], List[int]]:
    """Encode a multi-turn conversation with `-100` masks on all non-assistant tokens."""
    full_ids: List[int] = [BOS_ID]
    full_labels: List[int] = [-100]

    if system_prompt and str(system_prompt).strip():
        sys_ids = tokenizer.encode(f"{SYSTEM}\n{str(system_prompt).strip()}\n")
        full_ids.extend(sys_ids)
        full_labels.extend([-100] * len(sys_ids))

    valid_turns = [
        {"role": _normalize_role(t.get("role")), "content": str(t.get("content") or "").strip()}
        for t in turns
        if _normalize_role(t.get("role")) in ("system", "user", "assistant")
        and str(t.get("content") or "").strip()
    ]

    for idx, turn in enumerate(valid_turns):
        role = turn["role"]
        content = turn["content"]
        if role == "system":
            s_ids = tokenizer.encode(f"{SYSTEM}\n{content}\n")
            full_ids.extend(s_ids)
            full_labels.extend([-100] * len(s_ids))
        elif role == "user":
            u_ids = tokenizer.encode(f"{USER}\n{content}\n{ASSISTANT}\n")
            full_ids.extend(u_ids)
            full_labels.extend([-100] * len(u_ids))
        elif role == "assistant":
            a_ids = tokenizer.encode(content, add_eos=True)
            full_ids.extend(a_ids)
            full_labels.extend(a_ids)
            if idx + 1 < len(valid_turns):
                sep_ids = tokenizer.encode("\n")
                full_ids.extend(sep_ids)
                full_labels.extend([-100] * len(sep_ids))

    max_tokens = max_seq_len + 1
    if len(full_ids) > max_tokens:
        # Preserve at least some assistant tokens if the initial user turn is very long
        first_asst = next((i for i, lbl in enumerate(full_labels) if lbl != -100), None)
        if first_asst is None:
            return [], []
        if first_asst >= max_tokens:
            keep_prefix = max(1, max_tokens // 2)
            tail_start = max(1, first_asst - keep_prefix)
            full_ids = [BOS_ID] + full_ids[tail_start:]
            full_labels = [-100] + full_labels[tail_start:]
        full_ids = full_ids[:max_tokens]
        full_labels = full_labels[:max_tokens]

    if len(full_ids) < 2:
        return [], []
    input_ids = full_ids[:-1]
    target_ids = full_labels[1:]
    if not any(t != -100 for t in target_ids):
        return [], []
    return input_ids, target_ids


def encode_masked_chat_example(
    tokenizer: BPETokenizer,
    prompt: str,
    response: str,
    max_seq_len: int,
    system_prompt: Optional[str] = None,
) -> Tuple[List[int], List[int]]:
    """Tokenize single `(prompt, response)` pair with `-100` mask on prompt targets."""
    return encode_masked_conversation(
        tokenizer,
        turns=[
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ],
        max_seq_len=max_seq_len,
        system_prompt=system_prompt,
    )


class MaskedChatDataset(Dataset):
    """Dataset of assistant-masked `(input_ids, target_ids, optional h_state)` items."""

    def __init__(
        self,
        conversations: List[Dict[str, Any]],
        tokenizer: BPETokenizer,
        max_seq_len: int,
    ) -> None:
        self.items: List[Tuple[List[int], List[int], Optional[List[float]]]] = []
        for conv in conversations:
            if "turns" in conv:
                inp, tgt = encode_masked_conversation(
                    tokenizer,
                    conv["turns"],
                    max_seq_len=max_seq_len,
                    system_prompt=conv.get("system_prompt"),
                )
            else:
                inp, tgt = encode_masked_chat_example(
                    tokenizer,
                    conv["user_text"],
                    conv["response"],
                    max_seq_len=max_seq_len,
                    system_prompt=conv.get("system_prompt"),
                )
            if inp and any(t != -100 for t in tgt):
                self.items.append((inp, tgt, conv.get("h_state")))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int], Optional[List[float]]]:
        return self.items[idx]


def collate_masked_chat(
    batch: List[Tuple[List[int], List[int], Optional[List[float]]]]
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    width = max(len(x) for x, _, _ in batch)
    x = torch.zeros((len(batch), width), dtype=torch.long)
    y = torch.full((len(batch), width), -100, dtype=torch.long)
    has_affect = any(h is not None for _, _, h in batch)
    h_batch: Optional[torch.Tensor] = None
    if has_affect:
        default_h = [0.22, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70]
        h_batch = torch.tensor(
            [h if h is not None else default_h for _, _, h in batch], dtype=torch.float32
        )
    for i, (inp, tgt, _) in enumerate(batch):
        n = len(inp)
        x[i, :n] = torch.tensor(inp, dtype=torch.long)
        y[i, :n] = torch.tensor(tgt, dtype=torch.long)
    return x, y, h_batch


@torch.no_grad()
def evaluate(
    model: TransformerLanguageModel,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y, h in loader:
        x, y = x.to(device), y.to(device)
        h_dev = h.to(device) if h is not None else None
        logits, _ = model(x, h_affect=h_dev)
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            y.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_loss += float(loss.item())
        total_tokens += int(y.ne(-100).sum().item())
    return total_loss / max(1, total_tokens)


def main() -> None:
    p = argparse.ArgumentParser(description="LoRA Fine-Tuning for TRYING_AGI Transformer")
    p.add_argument("--base-checkpoint", required=True)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--output", default="lora_output")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-seq-len", type=int, default=0)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--merge-output", default="")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_ckpt = Path(args.base_checkpoint)
    model, tokenizer, _ = TransformerLanguageModel.from_checkpoint(base_ckpt, device=device)
    if tokenizer is None:
        raise FileNotFoundError(
            f"Matching tokenizer.json not found beside base checkpoint: {base_ckpt.parent}"
        )

    conversations = extract_chat_conversations(args.data)
    if len(conversations) < 2:
        raise SystemExit(
            f"Need at least 2 conversations for LoRA fine-tuning; found {len(conversations)}."
        )

    random.Random(args.seed).shuffle(conversations)
    n_val = min(max(1, round(len(conversations) * args.val_frac)), len(conversations) - 1)
    val_convs = conversations[:n_val]
    train_convs = conversations[n_val:]

    seq_len = args.max_seq_len if args.max_seq_len > 0 else model.config.max_seq_len
    seq_len = min(seq_len, model.config.max_seq_len)

    train_ds = MaskedChatDataset(train_convs, tokenizer, max_seq_len=seq_len)
    val_ds = MaskedChatDataset(val_convs, tokenizer, max_seq_len=seq_len)
    if not len(train_ds) or not len(val_ds):
        raise SystemExit("Chat conversations produced empty masked training or validation dataset.")

    lora_stats = model.enable_lora(
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        train_affect_bridge=True,
    )
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()

    print(
        f"[LoRA] Enabled rank={args.lora_rank} alpha={args.lora_alpha} | "
        f"Trainable={lora_stats['trainable_parameters']:,} / {lora_stats['total_parameters']:,} "
        f"({lora_stats['trainable_percent']}%) | GradCkpt={args.grad_checkpoint}"
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_masked_chat
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_masked_chat
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    grad_accum = max(1, int(args.grad_accum))

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tok_src = base_ckpt.parent / "tokenizer.json"
    if tok_src.exists() and tok_src.resolve() != (out / "tokenizer.json").resolve():
        shutil.copy2(tok_src, out / "tokenizer.json")
    else:
        tokenizer.save(out / "tokenizer.json")

    best_val = float("inf")
    history: List[Dict[str, Any]] = []
    adapter_path = out / "lora_adapter.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = 0.0
        tok_count = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (x, y, h) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            h_dev = h.to(device) if h is not None else None
            logits, _ = model(x, h_affect=h_dev)
            ce = F.cross_entropy(
                logits.float().reshape(-1, model.config.vocab_size),
                y.reshape(-1),
                ignore_index=-100,
            )
            (ce / grad_accum).backward()

            valid_toks = int(y.ne(-100).sum().item())
            loss_sum += float(ce.detach().item()) * valid_toks
            tok_count += valid_toks

            if ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(train_loader)):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        train_loss = loss_sum / max(1, tok_count)
        val_loss = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "validation_loss": round(val_loss, 5),
            "validation_perplexity": round(math.exp(min(val_loss, 20.0)), 3),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        history.append(row)
        print(json.dumps(row), flush=True)

        if val_loss <= best_val:
            best_val = val_loss
            model.save_lora_adapters(
                adapter_path,
                extra={"epoch": epoch, "best_val_loss": best_val},
            )

    if not adapter_path.exists():
        model.save_lora_adapters(adapter_path)

    (out / "lora_training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(f"[LoRA] Saved LoRA adapters to {adapter_path}")

    if args.merge_output:
        merge_dest = Path(args.merge_output)
        model.load_lora_adapters(adapter_path, device=device)
        model.merge_lora()
        model.save_checkpoint(merge_dest, tokenizer_file="tokenizer.json")
        merge_tok = merge_dest.parent / "tokenizer.json"
        if not merge_tok.exists():
            shutil.copy2(out / "tokenizer.json", merge_tok)
        print(f"[LoRA] Saved merged standalone checkpoint to {merge_dest}")


if __name__ == "__main__":
    main()
