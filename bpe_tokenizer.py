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
        self._whitespace_or_punct_cache: Optional[frozenset[int]] = None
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
        if self._whitespace_or_punct_cache is None:
            exempt: Set[int] = set(FORBIDDEN_GEN_IDS) | {EOS_ID}
            for tid in range(len(SPECIAL_TOKENS), self.vocab_size):
                piece = self._tokenizer.decode([tid], skip_special_tokens=True)
                if not any(ch.isalnum() for ch in piece):
                    exempt.add(tid)
            self._whitespace_or_punct_cache = frozenset(exempt)
        return set(self._whitespace_or_punct_cache)

    @staticmethod
    def sanitize_content(text: str) -> str:
        """Neutralize literal special/control tokens inside untrusted chat text."""
        cleaned = str(text)
        for tok in SPECIAL_TOKENS:
            if tok in cleaned:
                cleaned = cleaned.replace(tok, f"{tok[0]} {tok[1:-1]} {tok[-1]}")
        return cleaned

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
        if max_seq_len is not None and int(max_seq_len) <= 1:
            return [BOS_ID] if int(max_seq_len) >= 1 else []

        safe_sys = ""
        sys_ids: List[int] = []
        if system_prompt and str(system_prompt).strip():
            safe_sys = self.sanitize_content(str(system_prompt).strip())
            sys_ids = self.encode(f"{SYSTEM}\n{safe_sys}\n")

        safe_user = self.sanitize_content(str(user_text).strip())
        user_ids = self.encode(f"{USER}\n{safe_user}\n{ASSISTANT}\n")

        turn_blocks: List[List[int]] = []
        if history:
            for turn in history:
                role = str(turn.get("role", "user")).lower()
                content = self.sanitize_content(str(turn.get("content", "")).strip())
                if not content:
                    continue
                if role == "assistant":
                    # Match Stage-2 SFT formatting (`finetune_lora.py`): `<|assistant|>\n{content}<eos>\n`
                    blk = (
                        self.encode(f"{ASSISTANT}\n")
                        + self.encode(content, add_eos=True)
                        + self.encode("\n")
                    )
                    turn_blocks.append(blk)
                elif role == "system":
                    turn_blocks.append(self.encode(f"{SYSTEM}\n{content}\n"))
                else:
                    turn_blocks.append(self.encode(f"{USER}\n{content}\n"))

        if max_seq_len is None:
            hist_ids = [tid for blk in turn_blocks for tid in blk]
            return [BOS_ID] + sys_ids + hist_ids + user_ids

        budget = max(1, int(max_seq_len) - 1)  # reserve 1 slot for BOS_ID
        fixed_tail = user_ids
        if len(sys_ids) + len(fixed_tail) > budget:
            # Preserve exact role boundary markers (<|system|>, <|user|>, <|assistant|>)
            # and truncate only message bodies so headers are never sliced or fused.
            sys_prefix = self.encode(f"{SYSTEM}\n")
            sys_body = self.encode(safe_sys) if safe_sys else []
            nl = self.encode("\n")
            user_prefix = self.encode(f"{USER}\n")
            user_body = self.encode(safe_user) if safe_user else []
            asst_suffix = self.encode(f"\n{ASSISTANT}\n")

            if len(user_prefix) + len(asst_suffix) > budget:
                if len(asst_suffix) <= budget:
                    return [BOS_ID] + asst_suffix
                bare_asst = self.encode(f"{ASSISTANT}\n")
                if len(bare_asst) <= budget:
                    return [BOS_ID] + bare_asst
                return [BOS_ID] + bare_asst[:budget]

            body_budget = budget - len(user_prefix) - len(asst_suffix)
            kept_sys: List[int] = []
            if safe_sys:
                sys_overhead = len(sys_prefix) + len(nl)
                full_sys_len = sys_overhead + len(sys_body)
                min_user_need = min(len(user_body), body_budget - (body_budget // 2))
                avail_for_sys = min(full_sys_len, body_budget - min_user_need)
                if avail_for_sys > sys_overhead:
                    k_sys = min(len(sys_body), avail_for_sys - sys_overhead)
                    if k_sys > 0:
                        kept_sys = sys_prefix + sys_body[:k_sys] + nl

            rem_for_user = max(0, body_budget - len(kept_sys))
            kept_user_body = user_body[-rem_for_user:] if rem_for_user > 0 else []
            return [BOS_ID] + kept_sys + user_prefix + kept_user_body + asst_suffix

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
