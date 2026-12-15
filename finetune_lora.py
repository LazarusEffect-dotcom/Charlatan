"""Stage 2: Parameter-Efficient LoRA Fine-Tuning for TRYING_AGI Transformer.

Loads a pre-trained `TransformerLanguageModel` checkpoint, freezes 100% of base
weights, attaches trainable LoRA adapters (plus AffectiveConditioningBridge),
and trains strictly on `<|assistant|>` response tokens across single-turn or
multi-turn conversations (all `<|system|>` and `<|user|>` tokens masked with `-100`).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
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

from affective_ann_core import RECEPTOR_NAMES
from bpe_tokenizer import ASSISTANT, BOS_ID, PAD_ID, SYSTEM, USER, BPETokenizer
from language_data import read_rows
from transformer_language_model import TransformerLanguageModel

_ROLE_PATTERN = re.compile(r"(<\|system\|>|<\|user\|>|<\|assistant\|>)")


def _parse_h_state(raw_h: Any) -> Optional[List[float]]:
    """Parse an 8-receptor affective vector from either a list/tuple or a receptor-name dict."""
    if isinstance(raw_h, dict):
        lower_map = {str(k).strip().lower(): v for k, v in raw_h.items()}
        vals: List[float] = []
        for name in RECEPTOR_NAMES:
            val = raw_h.get(name, lower_map.get(name.lower()))
            if val is None or isinstance(val, bool):
                return None
            try:
                fval = float(val)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(fval):
                return None
            vals.append(fval)
        return vals
    if isinstance(raw_h, (list, tuple)) and len(raw_h) == 8:
        vals = []
        for v in raw_h:
            if isinstance(v, bool):
                return None
            try:
                fval = float(v)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(fval):
                return None
            vals.append(fval)
        return vals
    return None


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

        dedup_payload = json.dumps(
            {"sys": sys_parts, "turns": cleaned}, ensure_ascii=False, sort_keys=True
        )
        key = hashlib.sha256(dedup_payload.encode("utf-8")).hexdigest()
        if key in seen:
            return
        seen.add(key)

        item: Dict[str, Any] = {"turns": cleaned}
        if sys_parts:
            item["system_prompt"] = "\n".join(sys_parts)
        parsed_h = _parse_h_state(h_state)
        if parsed_h is not None:
            item["h_state"] = parsed_h
        conversations.append(item)

    for raw_path in data_paths:
        p = Path(raw_path)
        files = [p] if p.is_file() else (sorted(p.rglob("*")) if p.is_dir() else [])
        for f in files:
            if not f.is_file() or f.suffix.lower() not in {".jsonl", ".json", ".csv", ".txt", ".md"}:
                continue
            if f.name == "tokenizer.json":
                continue
            if f.suffix.lower() in {".txt", ".md"}:
                raw_txt = f.read_text(encoding="utf-8", errors="replace")
                if USER in raw_txt and ASSISTANT in raw_txt:
                    if "<bos>" in raw_txt:
                        rows_iter = [
                            {"text": blk.strip()}
                            for blk in raw_txt.split("<bos>")
                            if blk.strip()
                        ]
                    else:
                        rows_iter = [{"text": raw_txt}]
                else:
                    rows_iter = read_rows(f)
            else:
                rows_iter = read_rows(f)
            for row in rows_iter:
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
                    blocks = (
                        [b.strip() for b in text.split("<bos>") if b.strip()]
                        if "<bos>" in text
                        else [text]
                    )
                    for blk_text in blocks:
                        if USER not in blk_text or ASSISTANT not in blk_text:
                            continue
                        parts = _ROLE_PATTERN.split(blk_text)
                        turns = []
                        cur_role: Optional[str] = None
                        for part in parts:
                            if part in (SYSTEM, USER, ASSISTANT):
                                cur_role = part.strip("<|>")
                            elif cur_role:
                                content = part.strip()
                                if cur_role == "assistant":
                                    content = content.replace("<eos>", "").strip()
                                if content:
                                    turns.append({"role": cur_role, "content": content})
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
    sys_body_texts: List[str] = []

    if system_prompt and str(system_prompt).strip():
        safe_sys = tokenizer.sanitize_content(str(system_prompt).strip())
        sys_body_texts.append(safe_sys)
        sys_ids = tokenizer.encode(f"{SYSTEM}\n{safe_sys}\n")
        full_ids.extend(sys_ids)
        full_labels.extend([-100] * len(sys_ids))

    valid_turns = [
        {
            "role": _normalize_role(t.get("role")),
            "content": tokenizer.sanitize_content(str(t.get("content") or "").strip()),
        }
        for t in turns
        if _normalize_role(t.get("role")) in ("system", "user", "assistant")
        and str(t.get("content") or "").strip()
    ]

    first_asst_header_start: Optional[int] = None
    last_user_content_before_asst: Optional[str] = None
    for idx, turn in enumerate(valid_turns):
        role = turn["role"]
        content = turn["content"]
        if role == "system":
            if first_asst_header_start is None:
                sys_body_texts.append(content)
            s_ids = tokenizer.encode(f"{SYSTEM}\n{content}\n")
            full_ids.extend(s_ids)
            full_labels.extend([-100] * len(s_ids))
        elif role == "user":
            if first_asst_header_start is None:
                last_user_content_before_asst = content
            u_ids = tokenizer.encode(f"{USER}\n{content}\n")
            full_ids.extend(u_ids)
            full_labels.extend([-100] * len(u_ids))
        elif role == "assistant":
            if first_asst_header_start is None:
                first_asst_header_start = len(full_ids)
            prefix_ids = tokenizer.encode(f"{ASSISTANT}\n")
            full_ids.extend(prefix_ids)
            full_labels.extend([-100] * len(prefix_ids))
            a_ids = tokenizer.encode(content, add_eos=True)
            full_ids.extend(a_ids)
            full_labels.extend(a_ids)
            if idx + 1 < len(valid_turns):
                sep_ids = tokenizer.encode("\n")
                full_ids.extend(sep_ids)
                full_labels.extend([-100] * len(sep_ids))

    max_tokens = max_seq_len + 1
    if len(full_ids) > max_tokens:
        # Preserve role headers (<|system|>, <|user|>, <|assistant|>) and at least some
        # assistant tokens when the initial prompt exceeds max_tokens.
        first_asst = next((i for i, lbl in enumerate(full_labels) if lbl != -100), None)
        if first_asst is None or first_asst_header_start is None:
            return [], []
        if first_asst >= max_tokens:
            asst_prefix_ids = tokenizer.encode(f"{ASSISTANT}\n")
            asst_tail_ids = full_ids[first_asst_header_start:]
            asst_tail_labels = full_labels[first_asst_header_start:]
            budget = max_tokens - 1  # reserve 1 slot for BOS_ID
            min_asst_need = min(len(asst_tail_ids), len(asst_prefix_ids) + 1)
            desired_asst = min(len(asst_tail_ids), max(min_asst_need, budget // 2))
            prefix_budget = max(0, budget - desired_asst)

            sys_prefix_ids = tokenizer.encode(f"{SYSTEM}\n")
            user_prefix_ids = tokenizer.encode(f"{USER}\n")
            nl_ids = tokenizer.encode("\n")

            sys_body_ids = (
                tokenizer.encode("\n".join(sys_body_texts)) if sys_body_texts else []
            )
            user_body_ids = (
                tokenizer.encode(last_user_content_before_asst)
                if last_user_content_before_asst
                else []
            )

            kept_sys: List[int] = []
            user_overhead = (
                (len(user_prefix_ids) + len(nl_ids)) if last_user_content_before_asst else 0
            )
            if sys_body_ids:
                sys_overhead = len(sys_prefix_ids) + len(nl_ids)
                if last_user_content_before_asst:
                    max_sys_budget = max(0, prefix_budget - user_overhead)
                    sys_cap = min(
                        sys_overhead + len(sys_body_ids),
                        max_sys_budget,
                        max(sys_overhead + 1, prefix_budget // 3),
                    )
                else:
                    sys_cap = min(sys_overhead + len(sys_body_ids), prefix_budget)
                if sys_cap > sys_overhead:
                    sys_k = min(len(sys_body_ids), sys_cap - sys_overhead)
                    if sys_k > 0:
                        kept_sys = sys_prefix_ids + sys_body_ids[:sys_k] + nl_ids

            kept_user: List[int] = []
            user_budget = max(0, prefix_budget - len(kept_sys))
            if last_user_content_before_asst and user_budget >= user_overhead:
                user_k = min(len(user_body_ids), user_budget - user_overhead)
                kept_user = (
                    user_prefix_ids
                    + (user_body_ids[-user_k:] if user_k > 0 else [])
                    + nl_ids
                )

            prefix_tokens = [BOS_ID] + kept_sys + kept_user
            full_ids = prefix_tokens + asst_tail_ids
            full_labels = ([-100] * len(prefix_tokens)) + asst_tail_labels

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


def annotate_conversations_with_affect(
    conversations: List[Dict[str, Any]],
    checkpoint_path: str = "trained_dynamic_affective_ann.pt",
) -> int:
    """Auto-populate 8-receptor `h_state` vectors for SFT rows missing affect metadata.

    Ensures `AffectiveConditioningBridge` receives supervision even on standard
    conversational datasets (ShareGPT / SmolTalk / DailyDialog).
    """
    missing = [c for c in conversations if "h_state" not in c]
    if not missing:
        return 0
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists() and not ckpt_file.is_absolute():
        alt_ckpt = Path(__file__).resolve().parent / ckpt_file
        if alt_ckpt.exists():
            ckpt_file = alt_ckpt
    if not ckpt_file.exists():
        print(
            f"[LoRA] Notice: trained affect checkpoint not found at {ckpt_file}; "
            "skipping automatic h_state annotation."
        )
        return 0
    try:
        from affective_ann_core import AffectiveANNModel, get_device, load_checkpoint

        dev = get_device()
        ann = AffectiveANNModel(vocab_size=8192, embed_dim=128, hidden_dim=128).to(dev)
        _, mig_report = load_checkpoint(ann, str(ckpt_file), device=dev, weights_only=True)
        pct_ok = float(mig_report.get("pct_transferred", 0.0))
        if pct_ok < 50.0:
            print(
                f"[LoRA] Warning: affect checkpoint {ckpt_file} transferred only {pct_ok:.1f}% "
                "of parameters (legacy/incompatible weights); skipping automatic h_state annotation."
            )
            return 0
        ann.eval()
        baseline = np.array([0.22, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70], dtype=np.float64)
        annotated = 0
        for conv in missing:
            h_cur = baseline.copy()
            for turn in conv.get("turns", []):
                if turn.get("role") == "user" and turn.get("content"):
                    res = ann.process_text_turn(turn["content"], h_cur)
                    h_cur = res["h_raw"]
            conv["h_state"] = [round(float(v), 4) for v in h_cur]
            annotated += 1
        return annotated
    except Exception as exc:
        print(f"[LoRA] Notice: auto-affect annotation skipped ({exc}).")
        return 0


def build_lora_optimizer(
    model: TransformerLanguageModel, lr: float, weight_decay: float = 0.01
) -> torch.optim.AdamW:
    """Create AdamW with weight decay excluded from 1D biases, norms, and gates."""
    decay_params = []
    no_decay_params = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def lr_lambda_cosine(step: int, warmup_steps: int, total_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if total_steps <= warmup_steps:
        return 1.0
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(
    model: TransformerLanguageModel,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y, h in loader:
        x, y = x.to(device), y.to(device)
        h_dev = h.to(device) if h is not None else None
        attn_mask = x.ne(PAD_ID)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits, _ = model(x, h_affect=h_dev, attention_mask=attn_mask)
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
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--max-seq-len", type=int, default=0)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument(
        "--no-auto-affect",
        action="store_true",
        help="Disable automatic AffectiveANN h_state annotation for rows without h_state.",
    )
    p.add_argument(
        "--affect-checkpoint",
        default="trained_dynamic_affective_ann.pt",
        help="Path to trained AffectiveANNModel checkpoint for automatic h_state annotation.",
    )
    p.add_argument("--merge-output", default="")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    if amp_enabled and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        use_scaler = False
    elif amp_enabled:
        amp_dtype = torch.float16
        use_scaler = True
    else:
        amp_dtype = torch.float32
        use_scaler = False

    base_ckpt = Path(args.base_checkpoint)
    model, tokenizer, ck = TransformerLanguageModel.from_checkpoint(base_ckpt, device=device)
    if model.lora_config is not None:
        print(
            "[LoRA] Base checkpoint already has active LoRA adapters; merging before attaching new LoRA."
        )
        model.merge_lora()
    if tokenizer is None:
        tok_name = ck.get("tokenizer_file") or "tokenizer.json"
        raise FileNotFoundError(
            f"Matching tokenizer ({tok_name}) not found beside base checkpoint: {base_ckpt.parent}"
        )

    conversations = extract_chat_conversations(args.data)
    if len(conversations) < 2:
        raise SystemExit(
            f"Need at least 2 conversations for LoRA fine-tuning; found {len(conversations)}."
        )

    if not args.no_auto_affect:
        n_auto = annotate_conversations_with_affect(
            conversations, checkpoint_path=args.affect_checkpoint
        )
        if n_auto > 0:
            print(f"[LoRA] Auto-annotated {n_auto:,} conversations with 8-receptor h_state.")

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

    has_train_affect = any(h is not None for _, _, h in train_ds.items)
    lora_stats = model.enable_lora(
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        train_affect_bridge=has_train_affect,
    )
    # Seed zero-initialized affect_gate slightly above zero only when training rows
    # carry h_state supervision so unconditioned runs keep exact zero-gate neutrality.
    if has_train_affect:
        with torch.no_grad():
            if float(model.affect_bridge.affect_gate.abs().item()) < 1e-6:
                model.affect_bridge.affect_gate.fill_(1e-3)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()

    print(
        f"[LoRA] Enabled rank={args.lora_rank} alpha={args.lora_alpha} | "
        f"Trainable={lora_stats['trainable_parameters']:,} / {lora_stats['total_parameters']:,} "
        f"({lora_stats['trainable_percent']}%) | AMP={amp_dtype if amp_enabled else 'fp32'} | "
        f"GradCkpt={args.grad_checkpoint}"
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_masked_chat
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_masked_chat
    )

    grad_accum = max(1, int(args.grad_accum))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup = min(max(0, int(args.warmup_steps)), max(1, total_steps // 5))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_lora_optimizer(model, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: lr_lambda_cosine(s, warmup, total_steps)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tok_name = ck.get("tokenizer_file") or "tokenizer.json"
    tok_src = base_ckpt.parent / tok_name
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

        loader_iter = iter(train_loader)
        while True:
            window = list(itertools.islice(loader_iter, grad_accum))
            if not window:
                break
            window_tokens = sum(int(y_b.ne(-100).sum().item()) for _, y_b, _ in window)
            if window_tokens <= 0:
                continue
            for x, y, h in window:
                x, y = x.to(device), y.to(device)
                h_dev = h.to(device) if h is not None else None
                attn_mask = x.ne(PAD_ID)
                valid_toks = int(y.ne(-100).sum().item())
                if valid_toks <= 0:
                    continue
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    logits, _ = model(x, h_affect=h_dev, attention_mask=attn_mask)
                    ce_sum = F.cross_entropy(
                        logits.float().reshape(-1, model.config.vocab_size),
                        y.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    scaled_loss = ce_sum / float(window_tokens)

                scaler.scale(scaled_loss).backward()
                loss_sum += float(ce_sum.detach().item())
                tok_count += valid_toks

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scale_before = scaler.get_scale() if use_scaler else None
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if (not use_scaler) or (scaler.get_scale() >= scale_before):
                scheduler.step()

        train_loss = loss_sum / max(1, tok_count)
        val_loss = evaluate(model, val_loader, device, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5) if math.isfinite(train_loss) else None,
            "validation_loss": round(val_loss, 5) if math.isfinite(val_loss) else None,
            "validation_perplexity": round(math.exp(min(val_loss, 20.0)), 3) if math.isfinite(val_loss) else None,
            "learning_rate": round(float(optimizer.param_groups[0]["lr"]), 8),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        history.append(row)
        print(json.dumps(row), flush=True)

        if math.isfinite(val_loss) and val_loss <= best_val:
            best_val = val_loss
            model.save_lora_adapters(
                adapter_path,
                extra={"epoch": epoch, "best_val_loss": best_val},
            )

    if not adapter_path.exists():
        raise RuntimeError(
            "LoRA training did not produce a finite validation loss across all epochs; refusing to save diverged adapters."
        )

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
        if merge_tok.resolve() != (out / "tokenizer.json").resolve():
            shutil.copy2(out / "tokenizer.json", merge_tok)
        print(f"[LoRA] Saved merged standalone checkpoint to {merge_dest}")


if __name__ == "__main__":
    main()
