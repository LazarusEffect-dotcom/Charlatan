"""Stage 1: Colab-Proof Self-Supervised Pre-Training for TRYING_AGI Causal Transformer.

Supports:
- 1-2 day Colab T4 sweet spot (`sweet_spot`: 12L, 640D, 16K vocab, 1024 ctx, ~65.9M params)
  plus `tiny` (~4.2M), `small` (~28.3M), and `large` (~101.9M)
- Open Crawl / FineWeb-Edu quality filtering (`filter_crawl_document`)
- Low-RAM `uint16` memory-mapped `.bin` packing (`MemmapTokenBlocks`)
- Gradient checkpointing (`--grad-checkpoint`)
- Mid-epoch step checkpointing, bounded eval, and `--auto-resume` for Colab disconnects
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import shutil
import tempfile
import time
from array import array
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from bpe_tokenizer import BOS_ID, EOS_ID, PAD_ID, BPETokenizer
from language_data import discover_documents
from transformer_language_model import (
    BRIDGE_LAYOUT_VERSION,
    _ALLOWED_BRIDGE_UPGRADE_KEYS,
    _load_restricted_torch_artifact,
    TransformerConfig,
    TransformerLanguageModel,
)


def build_document_causal_mask(
    input_ids: torch.Tensor,
    eos_id: int = EOS_ID,
    bos_id: int = BOS_ID,
    pad_id: int = PAD_ID,
) -> torch.Tensor:
    """Build [B, 1, S, S] block-diagonal causal mask blocking cross-document attention."""
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    is_bos = input_ids.eq(bos_id)
    prev_eos = torch.zeros_like(is_bos)
    if seq_len > 1:
        prev_eos[:, 1:] = input_ids[:, :-1].eq(eos_id)
    doc_ids = (is_bos | prev_eos).long().cumsum(dim=1)
    same_doc = doc_ids.unsqueeze(2).eq(doc_ids.unsqueeze(1))
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)).unsqueeze(0)
    valid_key = input_ids.ne(pad_id).unsqueeze(1)
    mask = same_doc & causal & valid_key
    eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0).expand(bsz, -1, -1)
    mask = torch.where(mask.any(dim=-1, keepdim=True), mask, eye)
    return mask.unsqueeze(1)


def mask_cross_doc_targets(
    x: torch.Tensor, y: torch.Tensor, eos_id: int = EOS_ID, bos_id: int = BOS_ID
) -> torch.Tensor:
    """Ignore loss for predicting `<bos>` directly after `<eos>` across packed documents."""
    cross_doc = x.eq(eos_id) & y.eq(bos_id)
    if cross_doc.any():
        return y.masked_fill(cross_doc, -100)
    return y

VAL_OBJECTIVE_VERSION = "doc_masked_v2"
MAX_UINT16_VOCAB = 65536

BOILERPLATE_PHRASES = (
    "accept all cookies",
    "cookie policy",
    "privacy policy",
    "terms of service",
    "add to cart",
    "subscribe to our newsletter",
    "all rights reserved",
    "sign in to continue",
)


def filter_crawl_document(
    row_or_text: Any,
    min_edu_score: int = 3,
    min_chars: int = 120,
    max_chars: int = 20000,
) -> Optional[str]:
    """Filter raw Open Crawl / FineWeb-Edu rows to clean, high-density English prose."""
    if isinstance(row_or_text, dict):
        int_score = row_or_text.get("int_score")
        if int_score is not None:
            try:
                if int(int_score) < min_edu_score:
                    return None
            except (TypeError, ValueError):
                pass
        lang_score = row_or_text.get("language_score")
        if lang_score is not None:
            try:
                if float(lang_score) < 0.8:
                    return None
            except (TypeError, ValueError):
                pass
        lang = row_or_text.get("language")
        if isinstance(lang, str) and lang.strip().lower() not in ("en", "eng", "english"):
            return None

        text = ""
        for key in ("text", "content", "story", "document", "article"):
            val = row_or_text.get(key)
            if isinstance(val, str) and val.strip():
                text = val
                break
    else:
        text = str(row_or_text or "")

    text = text.replace("\x00", "").strip()
    if len(text) > max_chars:
        text = text[:max_chars]
    if len(text) < min_chars:
        return None

    alpha_chars = sum(1 for ch in text if ch.isalpha())
    if (alpha_chars / max(1, len(text))) < 0.55:
        return None

    words = text.split()
    if not words:
        return None
    mean_word_len = sum(len(w) for w in words) / len(words)
    if mean_word_len < 2.5 or mean_word_len > 14.0:
        return None

    lower = text.lower()
    boilerplate_hits = sum(1 for phrase in BOILERPLATE_PHRASES if phrase in lower)
    if boilerplate_hits >= 2:
        return None

    return text


def iter_hf_documents(
    dataset_key: str,
    limit: int = 0,
    min_edu_score: int = 3,
    min_chars: int = 120,
) -> Iterator[str]:
    """Stream and quality-filter pre-training documents from HuggingFace."""
    if dataset_key == "none":
        return
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install `datasets` to use --stream-dataset: pip install datasets") from exc

    specs = {
        "fineweb-edu": ("HuggingFaceFW/fineweb-edu", {"name": "sample-10BT"}),
        "fineweb": ("HuggingFaceFW/fineweb", {"name": "sample-10BT"}),
        "tinystories": ("roneneldan/TinyStories", {}),
    }
    if dataset_key not in specs:
        raise ValueError(f"Unsupported stream dataset: {dataset_key}")

    repo_id, kwargs = specs[dataset_key]
    print(
        f"[Stream] Streaming from {repo_id} "
        f"(limit={limit or 'unbounded'}, min_edu_score={min_edu_score}, min_chars={min_chars})..."
    )
    ds = load_dataset(repo_id, split="train", streaming=True, **kwargs)
    kept = 0
    for row in ds:
        cleaned = filter_crawl_document(
            row, min_edu_score=min_edu_score, min_chars=min_chars
        )
        if cleaned is not None:
            yield cleaned
            kept += 1
            if limit > 0 and kept >= limit:
                break


def pack_documents_to_memmap(
    doc_iter: Iterable[str],
    tokenizer: BPETokenizer,
    train_bin_path: Path,
    val_bin_path: Path,
    val_every: int = 50,
    max_tokens: int = 0,
    flush_every_docs: int = 512,
) -> Dict[str, Any]:
    """Stream-encode documents directly into compact uint16/uint32 binary files."""
    use_uint16 = tokenizer.vocab_size <= MAX_UINT16_VOCAB
    np_dtype = np.uint16 if use_uint16 else np.uint32
    arr_code = "H" if use_uint16 else "I"

    train_bin_path.parent.mkdir(parents=True, exist_ok=True)
    val_bin_path.parent.mkdir(parents=True, exist_ok=True)

    train_buf = array(arr_code)
    val_buf = array(arr_code)
    train_docs = 0
    val_docs = 0
    train_tokens = 0
    val_tokens = 0
    val_every = max(2, int(val_every))

    with train_bin_path.open("wb") as f_tr, val_bin_path.open("wb") as f_va:
        for idx, doc in enumerate(doc_iter):
            ids = tokenizer.encode(doc, add_bos=True, add_eos=True)
            if len(ids) < 2:
                continue

            # Ensure at least doc 0 goes to train and doc 1 goes to val even for 2-doc runs
            if idx == 0:
                is_val = False
            elif idx == 1:
                is_val = True
            else:
                is_val = (idx % val_every) == 0

            if is_val:
                val_buf.extend(ids)
                val_docs += 1
                val_tokens += len(ids)
            else:
                train_buf.extend(ids)
                train_docs += 1
                train_tokens += len(ids)

            if (idx + 1) % flush_every_docs == 0:
                if train_buf:
                    np.asarray(train_buf, dtype=np_dtype).tofile(f_tr)
                    train_buf = array(arr_code)
                if val_buf:
                    np.asarray(val_buf, dtype=np_dtype).tofile(f_va)
                    val_buf = array(arr_code)

            if max_tokens > 0 and (train_tokens + val_tokens) >= max_tokens and val_docs >= 1 and train_docs >= 1:
                break

        if train_buf:
            np.asarray(train_buf, dtype=np_dtype).tofile(f_tr)
        if val_buf:
            np.asarray(val_buf, dtype=np_dtype).tofile(f_va)

    return {
        "dtype": "uint16" if use_uint16 else "uint32",
        "train_docs": train_docs,
        "val_docs": val_docs,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
    }


class MemmapTokenBlocks(Dataset):
    """Low-RAM dataset reading contiguous blocks from a packed binary token file."""

    def __init__(self, bin_path: Path, block_size: int, dtype_str: str = "uint16") -> None:
        self.bin_path = Path(bin_path)
        self.block_size = int(block_size)
        self.np_dtype = np.uint16 if dtype_str == "uint16" else np.uint32
        itemsize = np.dtype(self.np_dtype).itemsize
        n_bytes = self.bin_path.stat().st_size if self.bin_path.exists() else 0
        self.n_tokens = n_bytes // itemsize
        if self.n_tokens < 2:
            self.n_blocks = 0
        else:
            self.n_blocks = math.ceil((self.n_tokens - 1) / self.block_size)
        self._arr: Optional[np.memmap] = None

    def _get_arr(self) -> np.memmap:
        if self._arr is None:
            self._arr = np.memmap(self.bin_path, dtype=self.np_dtype, mode="r")
        return self._arr

    def close(self) -> None:
        if self._arr is not None:
            mmap_obj = getattr(self._arr, "_mmap", None)
            self._arr = None
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        return self.n_blocks

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        arr = self._get_arr()
        start = idx * self.block_size
        end = min(start + self.block_size + 1, self.n_tokens)
        chunk = np.asarray(arr[start:end], dtype=np.int64)
        return torch.from_numpy(chunk[:-1].copy()), torch.from_numpy(chunk[1:].copy())


def collate_blocks(batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length tail chunks to batch width."""
    width = max(x.numel() for x, _ in batch)
    x = torch.full((len(batch), width), PAD_ID, dtype=torch.long)
    y = torch.full((len(batch), width), -100, dtype=torch.long)
    for i, (xi, yi) in enumerate(batch):
        n = xi.numel()
        x[i, :n] = xi
        y[i, :n] = yi
    return x, y


def atomic_save(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".ckpt_", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
        raise


def build_optimizer(model: TransformerLanguageModel, lr: float, weight_decay: float = 0.1) -> torch.optim.AdamW:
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
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    max_batches: int = 0,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    tokens = 0
    for batch_idx, (x, y) in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        y_masked = mask_cross_doc_targets(x, y)
        doc_mask = build_document_causal_mask(x)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits, _ = model(x, attention_mask=doc_mask)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                y_masked.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
        total_loss += float(loss.item())
        tokens += int(y_masked.ne(-100).sum().item())
    if was_training:
        model.train()
    return total_loss / max(1, tokens)


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-train TRYING_AGI Causal Transformer")
    p.add_argument(
        "--preset",
        choices=["tiny", "small", "sweet_spot", "medium", "large"],
        default="sweet_spot",
    )
    p.add_argument("--data", nargs="*", default=[])
    p.add_argument(
        "--stream-dataset",
        choices=["none", "fineweb-edu", "fineweb", "tinystories"],
        default="none",
    )
    p.add_argument("--stream-docs", type=int, default=0, help="Max streamed docs (0 = unbounded unless --max-tokens)")
    p.add_argument("--min-edu-score", type=int, default=3)
    p.add_argument("--min-chars", type=int, default=120)
    p.add_argument("--tokenizer-docs", type=int, default=25000)
    p.add_argument("--max-tokens", type=int, default=0)
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--save-every", type=int, default=500, help="Save latest_checkpoint.pt every N optimizer steps")
    p.add_argument("--eval-every", type=int, default=0, help="Run validation every N optimizer steps (0 = end of epoch)")
    p.add_argument("--eval-batches", type=int, default=50, help="Max validation batches per eval (0 = full val set)")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--max-documents", type=int, default=0)
    p.add_argument("--output", default="checkpoints_transformer")
    p.add_argument("--resume", default="")
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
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

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tok_path = out / "tokenizer.json"
    train_bin = out / "train_tokens.bin"
    val_bin = out / "val_tokens.bin"
    pack_meta_path = out / "pack_meta.json"

    resume_path = Path(args.resume) if args.resume else None
    if args.auto_resume and (resume_path is None or not resume_path.exists()):
        candidate = out / "latest_checkpoint.pt"
        if candidate.exists():
            resume_path = candidate

    base_cfg = TransformerConfig.from_preset(args.preset)
    target_vocab = args.vocab_size if args.vocab_size is not None else base_cfg.vocab_size
    block_size = args.block_size if args.block_size is not None else base_cfg.max_seq_len

    resume_ck = None
    if resume_path is not None and resume_path.exists():
        resume_ck = _load_restricted_torch_artifact(resume_path, "resume checkpoint")
        resume_tok = resume_path.parent / "tokenizer.json"
        if resume_tok.exists():
            tokenizer = BPETokenizer.from_file(resume_tok)
            if resume_tok.resolve() != tok_path.resolve():
                shutil.copy2(resume_tok, tok_path)
        elif tok_path.exists():
            tokenizer = BPETokenizer.from_file(tok_path)
        else:
            raise FileNotFoundError(f"Matching tokenizer.json not found for resume: {resume_path}")
        cfg = TransformerConfig.from_dict(resume_ck["config"])
        block_size = min(block_size, cfg.max_seq_len)
        reuse_packed = train_bin.exists() and val_bin.exists() and pack_meta_path.exists()
    else:
        reuse_packed = False

    if reuse_packed:
        pack_meta = json.loads(pack_meta_path.read_text(encoding="utf-8"))
        saved_dtype = pack_meta.get("dtype")
        saved_vocab = pack_meta.get("vocab_size")
        if saved_dtype not in ("uint16", "uint32") or (cfg.vocab_size > MAX_UINT16_VOCAB and saved_dtype != "uint32"):
            raise ValueError(
                f"Incompatible packed bin dtype {saved_dtype!r} for vocab_size={cfg.vocab_size}. "
                "Delete train_tokens.bin/val_tokens.bin/pack_meta.json to re-pack."
            )
        if saved_vocab is not None and int(saved_vocab) != int(cfg.vocab_size):
            raise ValueError(
                f"Packed token bins were built with vocab_size={saved_vocab}, "
                f"which does not match resume checkpoint vocab_size={cfg.vocab_size}."
            )
        print(
            f"[Pretrain] Reusing packed token bins: "
            f"train={pack_meta['train_tokens']:,} tokens, val={pack_meta['val_tokens']:,} tokens."
        )
    else:
        if not args.data and args.stream_dataset == "none":
            raise SystemExit(
                "Need training data. Pass --data <path> or --stream-dataset fineweb-edu."
            )

        local_docs = discover_documents(args.data, max_documents=args.max_documents) if args.data else []
        stream_limit = args.stream_docs
        if args.stream_dataset != "none" and stream_limit == 0 and args.max_tokens == 0:
            stream_limit = 50000

        stream_iter = (
            iter_hf_documents(
                args.stream_dataset,
                limit=stream_limit,
                min_edu_score=args.min_edu_score,
                min_chars=args.min_chars,
            )
            if args.stream_dataset != "none"
            else iter(())
        )
        combined_iter = itertools.chain(local_docs, stream_iter)

        tok_sample: List[str] = []
        tok_chars = 0
        tok_char_cap = max(8000, int(args.max_tokens) * 6) if args.max_tokens > 0 else 0
        for doc in combined_iter:
            tok_sample.append(doc)
            tok_chars += len(doc)
            if len(tok_sample) >= args.tokenizer_docs:
                break
            if tok_char_cap > 0 and len(tok_sample) >= 2 and tok_chars >= tok_char_cap:
                break

        if len(tok_sample) < 2:
            raise SystemExit(
                "Need at least 2 usable documents after filtering. Check --data or --stream-dataset."
            )

        if resume_ck is None:
            min_freq = 2 if len(tok_sample) > 200 else 1
            tokenizer = BPETokenizer.train(tok_sample, vocab_size=target_vocab, min_frequency=min_freq)
            tokenizer.save(tok_path)
            cfg = TransformerConfig.from_preset(
                args.preset, vocab_size=tokenizer.vocab_size, max_seq_len=block_size
            )

        full_iter = itertools.chain(tok_sample, combined_iter)
        pack_meta = pack_documents_to_memmap(
            full_iter,
            tokenizer=tokenizer,
            train_bin_path=train_bin,
            val_bin_path=val_bin,
            val_every=50,
            max_tokens=args.max_tokens,
        )
        pack_meta["vocab_size"] = int(tokenizer.vocab_size)
        pack_meta_path.write_text(json.dumps(pack_meta, indent=2), encoding="utf-8")
        del tok_sample, local_docs
        print(
            f"[Pretrain] Packed tokens ({pack_meta['dtype']}): "
            f"train={pack_meta['train_tokens']:,} tokens ({pack_meta['train_docs']:,} docs), "
            f"val={pack_meta['val_tokens']:,} tokens ({pack_meta['val_docs']:,} docs)."
        )

    model = TransformerLanguageModel(cfg).to(device)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
    counts = model.get_parameter_counts()
    print(
        f"[Pretrain] Device={device} | Preset={args.preset} | Layers={cfg.num_layers} | "
        f"Dim={cfg.hidden_dim} | Heads={cfg.n_heads}/{cfg.n_kv_heads} | "
        f"Vocab={cfg.vocab_size} | Ctx={cfg.max_seq_len} | "
        f"Params={counts['total_parameters']:,} | GradCkpt={args.grad_checkpoint}"
    )

    train_ds = MemmapTokenBlocks(train_bin, block_size=block_size, dtype_str=pack_meta["dtype"])
    val_ds = MemmapTokenBlocks(val_bin, block_size=block_size, dtype_str=pack_meta["dtype"])
    if not len(train_ds) or not len(val_ds):
        train_ds.close()
        val_ds.close()
        raise SystemExit("Corpus produced zero training or validation blocks.")

    pin = device.type == "cuda"
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=pin,
        collate_fn=collate_blocks,
    )

    grad_accum = max(1, int(args.grad_accum))
    batches_per_epoch = math.ceil(len(train_ds) / args.batch_size)
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / grad_accum))
    total_opt_steps = args.max_steps if args.max_steps > 0 else (args.epochs * steps_per_epoch)

    optimizer = build_optimizer(model, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: lr_lambda_cosine(s, args.warmup_steps, total_opt_steps),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 0
    resume_batch_idx = 0
    global_step = 0
    tokens_seen = 0
    best_val = float("inf")
    history: List[Dict[str, Any]] = []

    if resume_ck is not None:
        missing, unexpected = model.load_state_dict(resume_ck["model"], strict=False)
        if unexpected:
            raise ValueError(f"Unexpected resume checkpoint keys: {unexpected}")
        missing_set = set(missing)
        is_legacy_bridge = int(resume_ck.get("bridge_layout_version", 1)) < BRIDGE_LAYOUT_VERSION
        legacy_bridge_migrated = is_legacy_bridge and _ALLOWED_BRIDGE_UPGRADE_KEYS.issubset(missing_set)
        disallowed_missing = (
            missing_set - _ALLOWED_BRIDGE_UPGRADE_KEYS if legacy_bridge_migrated else missing_set
        )
        if disallowed_missing:
            raise ValueError(f"Missing resume checkpoint keys: {sorted(disallowed_missing)}")

        if legacy_bridge_migrated:
            model._reset_legacy_bridge_upgrade_params()
            print(
                "[Pretrain] Migrated legacy bridge layout on resume; "
                "deterministically initialized new affect_bridge params and reset optimizer state."
            )
        elif "optimizer" in resume_ck:
            optimizer.load_state_dict(resume_ck["optimizer"])
        if "scheduler" in resume_ck and resume_ck["scheduler"] is not None:
            scheduler.load_state_dict(resume_ck["scheduler"])
        if use_scaler and resume_ck.get("scaler") is not None and not legacy_bridge_migrated:
            scaler.load_state_dict(resume_ck["scaler"])
        start_epoch = int(resume_ck.get("epoch", 0))
        resume_batch_idx = int(resume_ck.get("resume_batch_idx", 0))
        global_step = int(resume_ck.get("global_step", 0))
        tokens_seen = int(resume_ck.get("tokens_seen", 0))
        if resume_ck.get("val_objective_version") == VAL_OBJECTIVE_VERSION:
            best_val = float(resume_ck.get("best_val", best_val))
        else:
            print(
                f"[Pretrain] Validation objective changed "
                f"({resume_ck.get('val_objective_version')!r} -> {VAL_OBJECTIVE_VERSION!r}); "
                "rebaselining best_val."
            )
            best_val = float("inf")
        history = list(resume_ck.get("history", []))
        print(
            f"[Pretrain] Resumed from epoch={start_epoch}, batch={resume_batch_idx}, "
            f"global_step={global_step}, tokens_seen={tokens_seen:,}."
        )

    def _save_resume_checkpoint(epoch_idx: int, batch_cursor: int, cur_best: float) -> None:
        payload = {
            "format": "trying_agi_transformer_lm_v1",
            "bridge_layout_version": BRIDGE_LAYOUT_VERSION,
            "val_objective_version": VAL_OBJECTIVE_VERSION,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if use_scaler else None,
            "epoch": epoch_idx,
            "resume_batch_idx": batch_cursor,
            "global_step": global_step,
            "tokens_seen": tokens_seen,
            "best_val": cur_best,
            "history": history,
            "config": cfg.to_dict(),
            "tokenizer_file": "tokenizer.json",
        }
        atomic_save(payload, out / "latest_checkpoint.pt")

    def _publish_best_model(epoch_idx: int, batch_cursor: int, cur_best: float) -> None:
        """Atomically publish both best_model.pt and base_pretrained.pt on any val improvement."""
        _save_resume_checkpoint(epoch_idx, batch_cursor, cur_best)
        shutil.copy2(out / "latest_checkpoint.pt", out / "best_model.pt")
        model.save_checkpoint(
            out / "base_pretrained.pt",
            tokenizer_file="tokenizer.json",
            extra={"stage": "base_pretrained", "best_val_loss": cur_best},
        )

    try:
        stop_training = args.max_steps > 0 and global_step >= args.max_steps
        for epoch in range(start_epoch, args.epochs):
            if stop_training:
                break
            t0 = time.time()
            model.train()
            loss_sum = 0.0
            tok_count = 0
            optimizer.zero_grad(set_to_none=True)

            gen = torch.Generator()
            gen.manual_seed(args.seed + epoch)
            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=True,
                generator=gen,
                num_workers=args.workers,
                pin_memory=pin,
                collate_fn=collate_blocks,
            )

            skip_until = resume_batch_idx if epoch == start_epoch else 0
            total_batches = len(train_loader)
            if skip_until >= total_batches:
                resume_batch_idx = 0
                continue
            stopped_batch_cursor = 0
            batch_cursor = skip_until
            loader_iter = itertools.islice(train_loader, skip_until, None)
            while True:
                window = list(itertools.islice(loader_iter, grad_accum))
                if not window:
                    break
                batch_cursor += len(window)
                prepared = [
                    (x_b, mask_cross_doc_targets(x_b, y_b)) for x_b, y_b in window
                ]
                window_tokens = sum(int(ym.ne(-100).sum().item()) for _, ym in prepared)
                if window_tokens <= 0:
                    continue

                for x_b, y_masked_b in prepared:
                    valid_toks = int(y_masked_b.ne(-100).sum().item())
                    if valid_toks <= 0:
                        continue
                    x_dev = x_b.to(device)
                    y_masked_dev = y_masked_b.to(device)
                    doc_mask = build_document_causal_mask(x_dev)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        logits, _ = model(x_dev, attention_mask=doc_mask)
                        ce_sum = F.cross_entropy(
                            logits.float().reshape(-1, cfg.vocab_size),
                            y_masked_dev.reshape(-1),
                            ignore_index=-100,
                            reduction="sum",
                        )
                        scaled_loss = ce_sum / float(window_tokens)

                    scaler.scale(scaled_loss).backward()
                    loss_sum += float(ce_sum.detach().item())
                    tok_count += valid_toks
                    tokens_seen += valid_toks

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale() if use_scaler else None
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step_applied = (not use_scaler) or (scaler.get_scale() >= scale_before)
                if not step_applied:
                    continue

                scheduler.step()
                global_step += 1

                if args.eval_every > 0 and (global_step % args.eval_every == 0):
                    mid_val = evaluate(
                        model, val_loader, device, amp_enabled, amp_dtype, max_batches=args.eval_batches
                    )
                    print(
                        json.dumps(
                            {
                                "global_step": global_step,
                                "tokens_seen": tokens_seen,
                                "mid_val_loss": round(mid_val, 5) if math.isfinite(mid_val) else None,
                            }
                        ),
                        flush=True,
                    )
                    if math.isfinite(mid_val) and mid_val < best_val:
                        best_val = mid_val
                        if batch_cursor >= total_batches:
                            _publish_best_model(epoch + 1, 0, best_val)
                        else:
                            _publish_best_model(epoch, batch_cursor, best_val)

                if args.save_every > 0 and (global_step % args.save_every == 0):
                    if batch_cursor >= total_batches:
                        _save_resume_checkpoint(epoch + 1, 0, best_val)
                    else:
                        _save_resume_checkpoint(epoch, batch_cursor, best_val)

                if args.max_steps > 0 and global_step >= args.max_steps:
                    stopped_batch_cursor = batch_cursor
                    stop_training = True
                    break

            is_partial_epoch = stop_training and (stopped_batch_cursor < total_batches)
            train_loss = loss_sum / max(1, tok_count)
            val_loss = evaluate(
                model, val_loader, device, amp_enabled, amp_dtype, max_batches=args.eval_batches
            )
            row = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "tokens_seen": tokens_seen,
                "train_loss": round(train_loss, 5) if math.isfinite(train_loss) else None,
                "validation_loss": round(val_loss, 5) if math.isfinite(val_loss) else None,
                "validation_perplexity": round(math.exp(min(val_loss, 20.0)), 3) if math.isfinite(val_loss) else None,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "elapsed_sec": round(time.time() - t0, 2),
                "partial_epoch": is_partial_epoch,
            }
            history.append(row)
            print(json.dumps(row), flush=True)

            if math.isfinite(val_loss):
                if is_partial_epoch:
                    if val_loss < best_val:
                        best_val = val_loss
                        _publish_best_model(epoch, stopped_batch_cursor, best_val)
                    else:
                        _save_resume_checkpoint(epoch, stopped_batch_cursor, best_val)
                else:
                    resume_batch_idx = 0
                    if val_loss < best_val:
                        best_val = val_loss
                        _publish_best_model(epoch + 1, 0, best_val)
                    else:
                        _save_resume_checkpoint(epoch + 1, 0, best_val)
            else:
                print(
                    f"[Pretrain] Warning: non-finite validation loss ({val_loss}) at epoch {epoch + 1}; "
                    "skipping checkpoint save to avoid overwriting with diverged weights.",
                    flush=True,
                )

            (out / "training_history.json").write_text(
                json.dumps(history, indent=2), encoding="utf-8"
            )

        if not (out / "base_pretrained.pt").exists():
            if not math.isfinite(best_val):
                raise RuntimeError(
                    "Pre-training did not achieve a finite validation loss; refusing to save diverged base_pretrained.pt."
                )
            model.save_checkpoint(
                out / "base_pretrained.pt",
                tokenizer_file="tokenizer.json",
                extra={"stage": "base_pretrained", "best_val_loss": best_val},
            )
    finally:
        train_ds.close()
        val_ds.close()

    print(f"[Pretrain] Complete. Base checkpoint saved to {out / 'base_pretrained.pt'}")


if __name__ == "__main__":
    main()
