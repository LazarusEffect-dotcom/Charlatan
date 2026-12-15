"""Conversation and prose corpus normalization for general English language training."""
from __future__ import annotations
import csv, json, random
from pathlib import Path
from typing import Iterable

USER = "<|user|>"
ASSISTANT = "<|assistant|>"
SYSTEM = "<|system|>"
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>", USER, ASSISTANT, SYSTEM]

def _clean(value):
    if isinstance(value, str):
        return value.replace("\x00", "").strip()
    return ""

def record_to_documents(row):
    """Return one or more training documents; never invent an assistant answer."""
    if not isinstance(row, dict):
        return []
    docs = []
    # Preserve speaker labels for OpenAssistant-style rows when available.
    role = _clean(row.get("role")).lower()
    role_text = _clean(row.get("text"))
    if role_text and role in ("prompter", "user", "assistant"):
        marker = ASSISTANT if role == "assistant" else USER
        docs.append(f"{marker}\n{role_text}")
    # Already-formed prose/story/wiki document.
    if not docs:
        for key in ("text", "content", "document", "story", "article"):
            text = _clean(row.get(key))
            if len(text) >= 30:
                docs.append(text)
                break
    # Common instruction/response pair schemas.
    prompt = _clean(row.get("user_text") or row.get("prompt") or row.get("instruction") or row.get("question"))
    answer = _clean(row.get("response") or row.get("answer") or row.get("output") or row.get("completion"))
    extra = _clean(row.get("input"))
    if prompt and extra and extra != prompt:
        prompt += "\n" + extra
    if prompt and answer and prompt != answer:
        docs.append(f"{USER}\n{prompt}\n{ASSISTANT}\n{answer}")
    # Multi-turn messages / conversations schemas (OpenAI / ShareGPT / SmolTalk).
    msg_list = row.get("messages") or row.get("conversations")
    if isinstance(msg_list, list) and len(msg_list) >= 2:
        msg_turns = []
        for m in msg_list:
            if not isinstance(m, dict):
                continue
            m_role = _clean(m.get("role") or m.get("from")).lower()
            m_val = _clean(m.get("content") or m.get("value") or m.get("text"))
            if not m_val:
                continue
            if m_role in ("system", "sys"):
                msg_turns.append(f"{SYSTEM}\n{m_val}")
            elif m_role in ("assistant", "gpt", "bot", "model", "answer", "response"):
                msg_turns.append(f"{ASSISTANT}\n{m_val}")
            elif m_role in ("user", "human", "prompter", "question"):
                msg_turns.append(f"{USER}\n{m_val}")
        if len(msg_turns) >= 2:
            docs.append("\n".join(msg_turns))
    # DailyDialog and other turn-list schemas.
    dialogue = row.get("dialog") or row.get("dialogue") or row.get("utterances")
    if isinstance(dialogue, list):
        turns = []
        for turn in dialogue:
            value = _clean(turn if isinstance(turn, str) else (turn.get("text") if isinstance(turn, dict) else ""))
            if value:
                turns.append((ASSISTANT if len(turns) % 2 else USER) + "\n" + value)
        if len(turns) >= 2:
            docs.append("\n".join(turns))
    return docs

def read_rows(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try: yield json.loads(line)
                    except json.JSONDecodeError: continue
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            yield from data
        elif isinstance(data, dict):
            found = False
            for key in ("data", "train", "examples", "records"):
                if isinstance(data.get(key), list):
                    yield from data[key]; found = True; break
            if not found: yield data
    elif suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            yield from csv.DictReader(f)
    elif suffix in (".txt", ".md"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for paragraph in text.split("\n\n"):
            if len(paragraph.strip()) >= 30:
                yield {"text": paragraph.strip()}

def discover_documents(inputs, max_documents=0, min_chars=30, max_chars=20000):
    paths = []
    for item in inputs:
        p = Path(item)
        if p.is_file():
            paths.append(p)
        elif p.is_dir():
            paths.extend(x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in {".jsonl",".json",".csv",".txt",".md"})
    seen, docs = set(), []
    for path in sorted(set(paths)):
        try:
            for row in read_rows(path):
                for doc in record_to_documents(row):
                    doc = doc[:max_chars]
                    if len(doc) >= min_chars and doc not in seen:
                        seen.add(doc); docs.append(doc)
                        if max_documents and len(docs) >= max_documents:
                            return docs
        except (OSError, UnicodeError, ValueError, csv.Error):
            continue
    return docs

def split_documents(documents, validation_fraction=0.05, seed=42):
    if len(documents) < 2:
        raise ValueError("Need at least two distinct documents for train/validation split.")
    items = list(documents)
    random.Random(seed).shuffle(items)
    n_val = min(max(1, round(len(items) * validation_fraction)), len(items)-1)
    return items[n_val:], items[:n_val]
