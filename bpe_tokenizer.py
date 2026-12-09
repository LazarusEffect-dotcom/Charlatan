"""Byte-level subword BPE tokenizer backed by HuggingFace `tokenizers`.

Replaces the legacy word/hash tokenizers with a compact, deterministic BPE
vocabulary (default 8,192 tokens) that handles arbitrary UTF-8 text without
dummy `<|token_...|>` padding entries.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
USER_ID = 4
ASSISTANT_ID = 5
SYSTEM_ID = 6

USER = "<|user|>"
ASSISTANT = "<|assistant|>"
SYSTEM = "<|system|>"

SPECIAL_TOKENS: List[str] = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    USER,
    ASSISTANT,
    SYSTEM,
]

FORBIDDEN_GEN_IDS = (PAD_ID, UNK_ID, BOS_ID, USER_ID, ASSISTANT_ID, SYSTEM_ID)


class BPETokenizer:
    """Byte-level BPE tokenizer with deterministic special-token IDs 0..6."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer
        self._verify_special_tokens()

    def _verify_special_tokens(self) -> None:
        for expected_id, tok in enumerate(SPECIAL_TOKENS):
            actual_id = self._tokenizer.token_to_id(tok)
            if actual_id != expected_id:
                raise ValueError(
                    f"Special token {tok!r} expected at ID {expected_id}, got {actual_id}"
                )

    @property
    def vocab_size(self) -> int:
        """Return total vocabulary size including special tokens."""
        return int(self._tokenizer.get_vocab_size())

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 16384,
        min_frequency: int = 2,
    ) -> "BPETokenizer":
        """Train a Byte-Level BPE tokenizer on an iterable of text documents."""
        min_required = len(SPECIAL_TOKENS) + len(pre_tokenizers.ByteLevel.alphabet())
        target_vocab = max(int(vocab_size), min_required)

        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=target_vocab,
            min_frequency=max(1, int(min_frequency)),
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        cleaned = (str(t) for t in texts if t is not None and str(t).strip())
        tok.train_from_iterator(cleaned, trainer=trainer)
        return cls(tok)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Encode string into token IDs with optional BOS/EOS wrapping."""
        ids = list(self._tokenizer.encode(str(text)).ids)
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode a sequence of token IDs back into UTF-8 text."""
        int_ids = [int(i) for i in ids]
        return self._tokenizer.decode(int_ids, skip_special_tokens=skip_special_tokens)

    def whitespace_or_punct_ids(self) -> Set[int]:
        """Return token IDs whose decoded text contains no alphanumeric characters.

        Used to exempt spaces, newlines, and punctuation from repetition penalties.
        """
        exempt: Set[int] = set(FORBIDDEN_GEN_IDS) | {EOS_ID}
        for tid in range(len(SPECIAL_TOKENS), self.vocab_size):
            piece = self._tokenizer.decode([tid], skip_special_tokens=True)
            if not any(ch.isalnum() for ch in piece):
                exempt.add(tid)
        return exempt

    def format_chat_prompt(
        self,
        user_text: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[dict]] = None,
        max_seq_len: Optional[int] = None,
    ) -> List[int]:
        """Format chat prompt starting with BOS_ID and pinning `<|system|>` on trim.

        Always returns `[BOS_ID, ...]` ending with `<|user|>\\n{user_text}\\n<|assistant|>\\n`.
        If `max_seq_len` is provided, older history turns are dropped from the front
        while keeping `[BOS_ID]` and any `<|system|>` block intact.
        """
        sys_ids: List[int] = []
        if system_prompt and str(system_prompt).strip():
            sys_ids = self.encode(f"{SYSTEM}\n{str(system_prompt).strip()}\n")

        user_ids = self.encode(f"{USER}\n{str(user_text).strip()}\n{ASSISTANT}\n")

        turn_blocks: List[List[int]] = []
        if history:
            for turn in history:
                role = str(turn.get("role", "user")).lower()
                content = str(turn.get("content", "")).strip()
                if not content:
                    continue
                if role == "assistant":
                    marker = ASSISTANT
                elif role == "system":
                    marker = SYSTEM
                else:
                    marker = USER
                turn_blocks.append(self.encode(f"{marker}\n{content}\n"))

        if max_seq_len is None:
            hist_ids = [tid for blk in turn_blocks for tid in blk]
            return [BOS_ID] + sys_ids + hist_ids + user_ids

        budget = max(1, int(max_seq_len) - 1)  # reserve 1 slot for BOS_ID
        fixed_tail = user_ids
        if len(sys_ids) + len(fixed_tail) > budget:
            keep_user = max(1, budget - min(len(sys_ids), budget // 2))
            if len(fixed_tail) > keep_user:
                fixed_tail = fixed_tail[-keep_user:]
            rem_for_sys = max(0, budget - len(fixed_tail))
            sys_ids = sys_ids[:rem_for_sys]
            return [BOS_ID] + sys_ids + fixed_tail

        remaining = budget - len(sys_ids) - len(fixed_tail)
        kept_blocks: List[List[int]] = []
        for blk in reversed(turn_blocks):
            if len(blk) <= remaining:
                kept_blocks.append(blk)
                remaining -= len(blk)
            else:
                break
        kept_blocks.reverse()
        hist_ids = [tid for blk in kept_blocks for tid in blk]
        return [BOS_ID] + sys_ids + hist_ids + fixed_tail

    def save(self, path: str | Path) -> Path:
        """Save tokenizer to a HuggingFace `tokenizer.json` file."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(dest))
        return dest

    @classmethod
    def from_file(cls, path: str | Path) -> "BPETokenizer":
        """Load tokenizer from a HuggingFace `tokenizer.json` file."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {src}")
        tok = Tokenizer.from_file(str(src))
        return cls(tok)
