"""Stage 1: Colab-Proof Self-Supervised Pre-Training for TRYING_AGI Causal Transformer.

Supports:
- 1-2 day Colab T4 sweet spot (`sweet_spot`: 12L, 640D, 16K vocab, 1024 ctx, ~65.5M params)
  plus `tiny` (~4.1M), `small` (~28.1M), and `large` (~101.3M)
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
import time
from array import array
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from bpe_tokenizer import PAD_ID, BPETokenizer
from language_data import discover_documents
from transformer_language_model import TransformerConfig, TransformerLanguageModel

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
    use_uint16 = tokenizer.vocab_size <= 65535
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
        elif self.n_tokens <= self.block_size:
            self.n_blocks = 1
        else:
            self.n_blocks = (self.n_tokens - 1) // self.block_size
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
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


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
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits, _ = model(x)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                y.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
        total_loss += float(loss.item())
        tokens += int(y.ne(-100).sum().item())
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
        resume_ck = torch.load(resume_path, map_location="cpu", weights_only=False)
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
        for doc in combined_iter:
            tok_sample.append(doc)
            if len(tok_sample) >= args.tokenizer_docs:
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
        model.load_state_dict(resume_ck["model"], strict=True)
        if "optimizer" in resume_ck:
            optimizer.load_state_dict(resume_ck["optimizer"])
        if "scheduler" in resume_ck and resume_ck["scheduler"] is not None:
            scheduler.load_state_dict(resume_ck["scheduler"])
        if use_scaler and resume_ck.get("scaler") is not None:
            scaler.load_state_dict(resume_ck["scaler"])
        start_epoch = int(resume_ck.get("epoch", 0))
        resume_batch_idx = int(resume_ck.get("resume_batch_idx", 0))
        global_step = int(resume_ck.get("global_step", 0))
        tokens_seen = int(resume_ck.get("tokens_seen", 0))
        best_val = float(resume_ck.get("best_val", best_val))
        history = list(resume_ck.get("history", []))
        print(
            f"[Pretrain] Resumed from epoch={start_epoch}, batch={resume_batch_idx}, "
            f"global_step={global_step}, tokens_seen={tokens_seen:,}."
        )

    def _save_resume_checkpoint(epoch_idx: int, batch_cursor: int, cur_best: float) -> None:
        payload = {
            "format": "trying_agi_transformer_lm_v1",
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

    try:
        stop_training = False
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
            for step_idx, (x, y) in enumerate(train_loader):
                if step_idx < skip_until:
                    continue

                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    logits, _ = model(x)
                    ce = F.cross_entropy(
                        logits.float().reshape(-1, cfg.vocab_size),
                        y.reshape(-1),
                        ignore_index=-100,
                    )
                    scaled_loss = ce / grad_accum

                scaler.scale(scaled_loss).backward()
                valid_toks = int(y.ne(-100).sum().item())
                loss_sum += float(ce.detach().item()) * valid_toks
                tok_count += valid_toks
                tokens_seen += valid_toks

                is_boundary = ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(train_loader))
                if is_boundary:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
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
                                    "mid_val_loss": round(mid_val, 5),
                                }
                            ),
                            flush=True,
                        )
                        if mid_val < best_val:
                            best_val = mid_val
                            model.save_checkpoint(
                                out / "base_pretrained.pt",
                                tokenizer_file="tokenizer.json",
                                extra={"stage": "base_pretrained", "best_val_loss": best_val},
                            )

                    if args.save_every > 0 and (global_step % args.save_every == 0):
                        _save_resume_checkpoint(epoch, step_idx + 1, best_val)

                    if args.max_steps > 0 and global_step >= args.max_steps:
                        _save_resume_checkpoint(epoch, step_idx + 1, best_val)
                        stop_training = True
                        break

            resume_batch_idx = 0
            train_loss = loss_sum / max(1, tok_count)
            val_loss = evaluate(
                model, val_loader, device, amp_enabled, amp_dtype, max_batches=args.eval_batches
            )
            row = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "tokens_seen": tokens_seen,
                "train_loss": round(train_loss, 5),
                "validation_loss": round(val_loss, 5),
                "validation_perplexity": round(math.exp(min(val_loss, 20.0)), 3),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "elapsed_sec": round(time.time() - t0, 2),
            }
            history.append(row)
            print(json.dumps(row), flush=True)

            if val_loss < best_val:
                best_val = val_loss
                _save_resume_checkpoint(epoch + 1, 0, best_val)
                shutil.copy2(out / "latest_checkpoint.pt", out / "best_model.pt")
                model.save_checkpoint(
                    out / "base_pretrained.pt",
                    tokenizer_file="tokenizer.json",
                    extra={"stage": "base_pretrained", "best_val_loss": best_val},
                )
            else:
                _save_resume_checkpoint(epoch + 1, 0, best_val)

            (out / "training_history.json").write_text(
                json.dumps(history, indent=2), encoding="utf-8"
            )

        if not (out / "base_pretrained.pt").exists():
            model.save_checkpoint(
                out / "base_pretrained.pt",
                tokenizer_file="tokenizer.json",
                extra={"stage": "base_pretrained"},
            )
    finally:
        train_ds.close()
        val_ds.close()

    print(f"[Pretrain] Complete. Base checkpoint saved to {out / 'base_pretrained.pt'}")


if __name__ == "__main__":
    main()
