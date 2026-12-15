"""
Kaggle Standalone Cloud Trainer for Affective ANN Model
Runs natively in Kaggle Notebooks (Free NVIDIA T4 / P100 GPU) with ZERO local dataset download.

How to use in Kaggle:
1. Open https://www.kaggle.com -> Create -> New Notebook
2. Settings -> Accelerator: GPU T4 x2 (or P100)
3. Add Data (optional): Search "emotions-dataset-for-nlp" or "sentiment140"
4. Copy & Paste this script into a cell, or upload this file.
5. Click 'Run All'. The trained model checkpoint will be saved to:
   /kaggle/working/trained_dynamic_affective_ann.pt
6. Download the 1.4 MB checkpoint and drop it into your local Web Studio!
"""

import os
import sys
import time
import math
import random
import re
import zlib
from typing import List, Dict, Any, Tuple, Optional
import torch
import torch.nn as nn
import torch.optim as optim

# Check GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] Kaggle Affective Trainer active on device: {device}")
if torch.cuda.is_available():
    print(f"[*] GPU Name: {torch.cuda.get_device_name(0)}")

# -------------------------------------------------------------
# 1. NEURAL ARCHITECTURE (EXACT MATCH FOR LOCAL ENGINE)
# -------------------------------------------------------------
EMOTION_NAMES = [
    "JOY_TRIUMPH",
    "CRISIS_PANIC",
    "BONDING_EMPATHY",
    "BURNOUT_STRESS",
    "CALM_EQUILIBRIUM",
    "CONFLICT_ANGER",
    "CURIOSITY_FLOW"
]

class SubwordHashTokenizer:
    def __init__(self, vocab_size: int = 8192, max_seq_len: int = 128):
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.pad_token_id = 0

    def tokenize(self, text: str) -> torch.Tensor:
        clean = str(text or "").lower().strip()
        tokens = re.findall(r"\b\w+\b|[!?,.;]", clean)
        ids = []
        for token in tokens:
            b_tok = token.encode("utf-8")
            h1 = (zlib.crc32(b_tok) % (self.vocab_size - 1)) + 1
            ids.append(h1)
            if len(token) >= 3:
                h2 = (zlib.crc32(token[:3].encode("utf-8")) % (self.vocab_size - 1)) + 1
                ids.append(h2)
            if len(ids) >= self.max_seq_len:
                break
        if not ids:
            ids = [self.pad_token_id]
        if len(ids) < self.max_seq_len:
            ids += [self.pad_token_id] * (self.max_seq_len - len(ids))
        return torch.tensor(ids[:self.max_seq_len], dtype=torch.long)

    def batch_tokenize(self, texts: List[str]) -> torch.Tensor:
        tensors = [self.tokenize(t) for t in texts]
        return torch.stack(tensors, dim=0)


class AffectiveNeuralEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int = 8192,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        max_seq_len: int = 128,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_seq_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU()
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.size(1) > self.max_seq_len:
            input_ids = input_ids[:, :self.max_seq_len]
        bsz, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        embeds = self.embedding(input_ids) + self.pos_embedding(positions)
        pad_mask = input_ids.eq(0)
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False
        enc_out = self.transformer(embeds, src_key_padding_mask=pad_mask)
        attn_scores = self.attention(enc_out).masked_fill(pad_mask.unsqueeze(-1), -1e9)
        attn_weights = torch.softmax(attn_scores, dim=1)
        context = torch.sum(attn_weights * enc_out, dim=1)
        return self.out_proj(context)


class AffectiveANNModel(nn.Module):
    def __init__(self, vocab_size: int = 8192):
        super().__init__()
        self.vocab_size = vocab_size
        self.tokenizer = SubwordHashTokenizer(vocab_size=vocab_size, max_seq_len=128)
        self.encoder = AffectiveNeuralEncoder(vocab_size=vocab_size, max_seq_len=128)

        self.emotion_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 7)
        )

        self.drive_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 5),
            nn.Sigmoid()
        )

        self.steering_head = nn.Sequential(
            nn.Linear(256 + 8, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 8),
            nn.Sigmoid()
        )
        self.register_buffer(
            "h_baseline",
            torch.tensor([0.22, 0.65, 0.35, 0.05, 0.02, 0.08, 0.10, 0.70], dtype=torch.float32),
        )

    def forward_understanding(self, input_ids: torch.Tensor):
        sem_embed = self.encoder(input_ids)
        emotion_logits = self.emotion_head(sem_embed)
        drives = self.drive_head(sem_embed)
        return sem_embed, emotion_logits, drives


def _step_receptors_rk4(h: torch.Tensor, x_rt: torch.Tensor, dt: float = 0.05) -> torch.Tensor:
    """Exact differentiable 8-receptor RK4 ODE step matching neural_assembly.py."""
    aD, bD, lS, gS = 1.20, 0.70, 0.80, 0.20
    aO, gO, aE, gE = 0.80, 0.25, 1.50, 0.50
    aA, gA, aN, gN = 2.20, 1.10, 1.10, 0.60
    aC, gC, aG, gG = 0.40, 0.12, 1.10, 0.30
    R = x_rt[:, 0]
    T = x_rt[:, 1]

    def deriv(st: torch.Tensor) -> torch.Tensor:
        D, S, O, E, A, N, C, G = torch.unbind(st, dim=-1)
        D_pos = torch.clamp(D, min=0.0)
        dD = aD * torch.relu(R - C) - (0.50 * D_pos) / (0.40 + D_pos + 1e-7) - bD * S * D_pos
        dS = lS * G * torch.relu(1.0 - S) - gS * S
        dO = aO * D_pos - gO * O
        dE = aE * torch.relu(T - E) - gE * E
        dA = aA * T * torch.relu(1.0 - G) - gA * A
        dN = aN * A - gN * N
        dC = aC * N - gC * C
        dG = aG * S * torch.relu(1.0 - G) - gG * G
        return torch.stack([dD, dS, dO, dE, dA, dN, dC, dG], dim=-1)

    k1 = deriv(h)
    k2 = deriv(h + 0.5 * dt * k1)
    k3 = deriv(h + 0.5 * dt * k2)
    k4 = deriv(h + dt * k3)
    return torch.clamp(h + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), min=0.0)


def _simulate_turn_receptors(
    h_baseline: torch.Tensor, drives: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Match inference receptor trajectory: 2x dt=0.05 RK4 steps + conditional infusions."""
    bsz = drives.size(0)
    dev = drives.device
    h_cur = h_baseline.to(dev).unsqueeze(0).expand(bsz, -1).clone()
    x_rt = drives[:, :2]
    for _ in range(2):
        h_cur = _step_receptors_rk4(h_cur, x_rt, dt=0.05)

    is_bond = (labels == 2).float()
    is_calm = (labels == 4).float()
    is_stress = ((labels == 1) | (labels == 3)).float()

    h_out = h_cur.clone()
    h_out[:, 2] = torch.clamp(h_cur[:, 2] + drives[:, 2] * 0.15 * is_bond, 0.0, 2.5)
    h_out[:, 7] = torch.clamp(h_cur[:, 7] + drives[:, 3] * 0.15 * is_calm, 0.0, 1.5)
    h_out[:, 6] = torch.clamp(h_cur[:, 6] + drives[:, 4] * 0.20 * is_stress, 0.0, 2.5)
    return h_out


def _compute_steering_targets(
    proto: torch.Tensor, labels: torch.Tensor, target_drives: torch.Tensor
) -> torch.Tensor:
    target_steering = proto[labels.clamp(0, 6)].clone()
    r_c = target_drives[:, 0].clamp(0.0, 1.0)
    t_c = target_drives[:, 1].clamp(0.0, 1.0)
    target_steering[:, 1] = torch.clamp(
        0.7 * target_steering[:, 1] + 0.3 * (0.5 + 0.5 * (r_c - t_c)), 0.0, 1.0
    )
    target_steering[:, 2] = torch.clamp(
        0.7 * target_steering[:, 2] + 0.3 * torch.maximum(r_c, t_c), 0.0, 1.0
    )
    target_steering[:, 4] = torch.clamp(0.75 * target_steering[:, 4] + 0.25 * t_c, 0.0, 1.0)
    target_steering[:, 7] = torch.clamp(0.75 * target_steering[:, 7] + 0.25 * t_c, 0.0, 1.0)
    return target_steering


DAIR_INT_LABEL_MAP: Dict[int, Tuple[int, float, float]] = {
    0: (3, 0.65, 0.05),  # sadness -> BURNOUT_STRESS
    1: (0, 0.05, 0.90),  # joy -> JOY_TRIUMPH
    2: (2, 0.02, 0.85),  # love -> BONDING_EMPATHY
    3: (5, 0.85, 0.05),  # anger -> CONFLICT_ANGER
    4: (1, 0.90, 0.02),  # fear -> CRISIS_PANIC
    5: (6, 0.20, 0.70),  # surprise -> CURIOSITY_FLOW
}


def _classify_split_filename(fname: str) -> str:
    """Classify a dataset filename into 'train', 'val', 'test', or 'unsplit'."""
    stem = os.path.splitext(os.path.basename(str(fname or "")))[0].strip().lower()
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", stem) if tok]
    if any(tok in ("test", "testing", "eval", "holdout") for tok in tokens):
        return "test"
    if any(tok in ("val", "valid", "validation", "dev") for tok in tokens):
        return "val"
    if any(tok in ("train", "training") for tok in tokens):
        return "train"
    return "unsplit"


def _map_raw_label(
    raw_val: Any,
    *,
    explicit_schema: Optional[str] = None,
    label_map: Optional[Dict[int, Tuple[int, float, float]]] = None,
) -> Optional[Tuple[int, float, float]]:
    """Map string emotion labels or explicitly schema-confirmed numeric labels to (emotion_idx, threat, reward).

    Numeric labels are mapped ONLY when an explicit ``label_map`` is supplied or
    ``explicit_schema="dair"`` is requested; arbitrary attached CSV/TXT numeric IDs return
    ``None`` rather than guessing DAIR classes from directory or file substrings.
    """
    active_int_map: Optional[Dict[int, Tuple[int, float, float]]] = (
        label_map
        if label_map is not None
        else (
            DAIR_INT_LABEL_MAP
            if str(explicit_schema or "").strip().lower() == "dair"
            else None
        )
    )
    if isinstance(raw_val, bool):
        return None
    if isinstance(raw_val, (int, float)):
        fval = float(raw_val)
        if not math.isfinite(fval) or active_int_map is None:
            return None
        return active_int_map.get(int(fval))
    l_val = str(raw_val or "").strip().lower()
    if not l_val:
        return None
    if l_val.isdigit():
        if not l_val.isascii() or active_int_map is None:
            return None
        return active_int_map.get(int(l_val))
    try:
        parsed_num = float(l_val)
        if math.isfinite(parsed_num) and parsed_num.is_integer():
            if active_int_map is None:
                return None
            return active_int_map.get(int(parsed_num))
    except ValueError:
        pass
    if any(k in l_val for k in ("sad", "burnout", "depress", "grief", "exhaust")):
        return 3, 0.65, 0.05
    if any(k in l_val for k in ("joy", "happy", "triumph", "pos", "excite", "pride")):
        return 0, 0.05, 0.90
    if any(k in l_val for k in ("love", "empathy", "care", "caring", "gratitude", "affection")):
        return 2, 0.02, 0.85
    if any(k in l_val for k in ("fear", "panic", "crisis", "terror", "nervous", "anxious")):
        return 1, 0.90, 0.02
    if any(k in l_val for k in ("anger", "angry", "hate", "conflict", "annoy", "disgust", "neg")):
        return 5, 0.85, 0.05
    if any(k in l_val for k in ("surprise", "curiosity", "flow", "wonder", "realization")):
        return 6, 0.20, 0.70
    return 4, 0.10, 0.40


# -------------------------------------------------------------
# 2. DATASET INGESTION (KAGGLE / STREAMING ZERO DOWNLOAD)
# -------------------------------------------------------------
def load_kaggle_or_streaming_splits(
    max_samples: int = 10000,
    kaggle_input: str = "/kaggle/input",
    label_map: Optional[Dict[int, Tuple[int, float, float]]] = None,
    schema: Optional[str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load Kaggle or streamed emotion data while preserving train/val/test split boundaries.

    Never merges predefined ``test.*`` files into training or validation splits.
    """
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
        "unsplit": [],
    }
    print(f"[*] Checking for attached Kaggle datasets in {kaggle_input}...")

    # Collect files first and order splits deterministically: train -> val -> unsplit -> test
    split_priority = {"train": 0, "val": 1, "unsplit": 2, "test": 3}
    discovered_files: List[Tuple[int, str, str, str]] = []
    if os.path.exists(kaggle_input):
        for root, _, files in os.walk(kaggle_input):
            for fname in sorted(files):
                if fname.endswith((".csv", ".txt")):
                    split_key = _classify_split_filename(fname)
                    discovered_files.append(
                        (split_priority[split_key], split_key, os.path.join(root, fname), fname)
                    )
    discovered_files.sort(key=lambda item: (item[0], item[2]))

    for _, split_key, fpath, fname in discovered_files:
        target_bucket = buckets[split_key]
        if len(target_bucket) >= max_samples:
            continue
        if fname.endswith(".csv"):
            print(f"[*] Found Kaggle CSV ({split_key}): {fpath}")
            try:
                import pandas as pd
                df = pd.read_csv(fpath)
                exact_text_cols = ("text", "sentence", "content", "tweet", "utterance", "message", "review", "comment")
                exact_label_cols = ("emotion", "label", "sentiment", "class", "category")
                norm_cols = [(c, str(c).strip().lower()) for c in df.columns]
                text_col = next((orig for name in exact_text_cols for orig, low in norm_cols if low == name), None)
                if text_col is None:
                    text_col = next(
                        (
                            orig for orig, low in norm_cols
                            if low not in ("id", "index", "unnamed: 0")
                            and not low.endswith("_id")
                            and not low.startswith("id_")
                            and any(k in low for k in exact_text_cols)
                        ),
                        None,
                    )
                label_col = next((orig for name in exact_label_cols for orig, low in norm_cols if low == name), None)
                if label_col is None:
                    label_col = next(
                        (
                            orig for orig, low in norm_cols
                            if low not in ("id", "index", "unnamed: 0")
                            and not low.endswith("_id")
                            and not low.startswith("id_")
                            and any(k in low for k in exact_label_cols)
                        ),
                        None,
                    )
                if text_col:
                    before_n = len(target_bucket)
                    skipped_unmapped = 0
                    for _, row in df.iterrows():
                        if len(target_bucket) >= max_samples:
                            break
                        txt = str(row[text_col]).strip()
                        if len(txt) > 5:
                            if label_col:
                                mapped = _map_raw_label(
                                    row[label_col],
                                    explicit_schema=schema,
                                    label_map=label_map,
                                )
                                if mapped is None:
                                    skipped_unmapped += 1
                                    continue
                                emo_idx, threat, reward = mapped
                            else:
                                emo_idx, threat, reward = (4, 0.1, 0.4)
                            target_bucket.append({
                                "text": txt,
                                "emotion_idx": emo_idx,
                                "emotion": EMOTION_NAMES[emo_idx],
                                "threat": threat,
                                "reward": reward,
                                "split": split_key,
                            })
                    if skipped_unmapped:
                        print(
                            f"[!] Skipped {skipped_unmapped} rows with unmapped numeric labels in {fpath}. "
                            "Use string emotion labels, schema='dair', or an explicit label_map."
                        )
                    if len(target_bucket) > before_n:
                        print(f"[+] Loaded {len(target_bucket) - before_n} {split_key} samples from {fname}.")
            except Exception as ex:
                print(f"[-] Could not parse {fpath}: {ex}")
        elif fname.endswith(".txt"):
            print(f"[*] Found Kaggle TXT ({split_key}): {fpath}")
            try:
                before_n = len(target_bucket)
                skipped_unmapped = 0
                with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if len(target_bucket) >= max_samples:
                            break
                        parts = line.strip().rsplit(";", 1)
                        if len(parts) == 2 and len(parts[0].strip()) > 5:
                            txt, raw_lbl = parts[0].strip(), parts[1].strip()
                            mapped = _map_raw_label(
                                raw_lbl,
                                explicit_schema=schema,
                                label_map=label_map,
                            )
                            if mapped is None:
                                skipped_unmapped += 1
                                continue
                            emo_idx, threat, reward = mapped
                            target_bucket.append({
                                "text": txt,
                                "emotion_idx": emo_idx,
                                "emotion": EMOTION_NAMES[emo_idx],
                                "threat": threat,
                                "reward": reward,
                                "split": split_key,
                            })
                if skipped_unmapped:
                    print(
                        f"[!] Skipped {skipped_unmapped} lines with unmapped numeric labels in {fpath}."
                    )
                if len(target_bucket) > before_n:
                    print(f"[+] Loaded {len(target_bucket) - before_n} {split_key} samples from {fname}.")
            except Exception as ex:
                print(f"[-] Could not parse {fpath}: {ex}")

    train_samples = list(buckets["train"])
    val_samples = list(buckets["val"])
    test_samples = list(buckets["test"])
    unsplit_samples = list(buckets["unsplit"])

    # If no predefined train files exist, use unsplit files (never test files) as the candidate pool
    if not train_samples and unsplit_samples:
        train_samples = unsplit_samples
        unsplit_samples = []

    # Fallback to direct HTTP streaming from Hugging Face if insufficient local training data
    if len(train_samples) < 100:
        print("[*] Streaming online emotions corpus from Hugging Face (Zero disk download)...")
        try:
            from datasets import load_dataset
            ds = load_dataset("dair-ai/emotion", split="train", streaming=True)
            for item in ds:
                if len(train_samples) >= max_samples:
                    break
                txt = str(item.get("text", "")).strip()
                mapped = _map_raw_label(item.get("label", 4), explicit_schema="dair")
                if not txt or mapped is None:
                    continue
                emo_idx, threat, reward = mapped
                train_samples.append({
                    "text": txt,
                    "emotion_idx": emo_idx,
                    "emotion": EMOTION_NAMES[emo_idx],
                    "threat": threat,
                    "reward": reward,
                    "split": "train",
                })
            if not val_samples:
                try:
                    ds_val = load_dataset("dair-ai/emotion", split="validation", streaming=True)
                    val_cap = max(1, min(max_samples, max_samples // 5))
                    for item in ds_val:
                        if len(val_samples) >= val_cap:
                            break
                        txt = str(item.get("text", "")).strip()
                        mapped = _map_raw_label(item.get("label", 4), explicit_schema="dair")
                        if not txt or mapped is None:
                            continue
                        emo_idx, threat, reward = mapped
                        val_samples.append({
                            "text": txt,
                            "emotion_idx": emo_idx,
                            "emotion": EMOTION_NAMES[emo_idx],
                            "threat": threat,
                            "reward": reward,
                            "split": "val",
                        })
                except Exception:
                    pass
            print(f"[+] Successfully streamed {len(train_samples)} train / {len(val_samples)} val samples in-memory.")
        except Exception as e:
            print(f"[-] Stream fallback: {e}")

    return {"train": train_samples, "val": val_samples, "test": test_samples}


def load_kaggle_or_streaming_data(
    max_samples: int = 10000,
    kaggle_input: str = "/kaggle/input",
    label_map: Optional[Dict[int, Tuple[int, float, float]]] = None,
    schema: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return train + validation samples (never including predefined test.* holdout files)."""
    splits = load_kaggle_or_streaming_splits(
        max_samples=max_samples,
        kaggle_input=kaggle_input,
        label_map=label_map,
        schema=schema,
    )
    return splits["train"] + splits["val"]


# -------------------------------------------------------------
# 3. HIGH-PERFORMANCE TRAINING LOOP
# -------------------------------------------------------------
def train_affective_model(
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 0.003,
    output_checkpoint: str = "trained_dynamic_affective_ann.pt"
):
    print("=" * 70)
    print("   AFFECTIVE ANN CLOUD TRAINER (KAGGLE GPU / ZERO-DOWNLOAD)")
    print("=" * 70)
    
    samples = load_kaggle_or_streaming_data()
    if len(samples) < 2:
        raise RuntimeError(
            f"Need at least 2 usable training samples; found {len(samples)}. Aborting before saving checkpoint."
        )

    predefined_train = [s for s in samples if s.get("split") == "train"]
    predefined_val = [s for s in samples if s.get("split") == "val"]
    if predefined_train and predefined_val:
        train_samples = list(predefined_train)
        val_samples = list(predefined_val)
    else:
        pool = list(predefined_train) if predefined_train else [
            s for s in samples if s.get("split") != "test"
        ]
        if len(pool) < 2:
            raise RuntimeError(
                f"Need at least 2 usable non-test training samples; found {len(pool)}. Aborting before saving checkpoint."
            )
        random.shuffle(pool)
        split_idx = max(1, min(len(pool) - 1, int(len(pool) * 0.9)))
        train_samples = pool[:split_idx]
        val_samples = pool[split_idx:]
    print(f"[*] Training on {len(train_samples)} samples, Validating on {len(val_samples)} samples.")

    model = AffectiveANNModel(vocab_size=8192).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)

    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()
    proto = torch.tensor(
        [
            [0.72, 0.90, 0.72, 0.65, 0.45, 0.65, 0.55, 0.10],
            [0.35, 0.15, 0.92, 0.45, 0.92, 0.70, 0.25, 0.80],
            [0.62, 0.85, 0.40, 0.92, 0.25, 0.60, 0.75, 0.08],
            [0.45, 0.25, 0.30, 0.88, 0.18, 0.45, 0.82, 0.25],
            [0.52, 0.60, 0.25, 0.55, 0.30, 0.68, 0.85, 0.12],
            [0.38, 0.18, 0.80, 0.40, 0.65, 0.60, 0.50, 0.85],
            [0.65, 0.75, 0.58, 0.55, 0.40, 0.90, 0.65, 0.10],
        ],
        dtype=torch.float32,
        device=device,
    )

    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_samples)
        total_loss = 0.0
        correct = 0
        total = 0

        num_batches = math.ceil(len(train_samples) / batch_size)
        for i in range(num_batches):
            batch = train_samples[i*batch_size : (i+1)*batch_size]
            texts = [s["text"] for s in batch]
            tokens = model.tokenizer.batch_tokenize(texts).to(device)
            labels = torch.tensor([s["emotion_idx"] for s in batch], dtype=torch.long, device=device)

            target_r = torch.tensor([s["reward"] for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
            target_t = torch.tensor([s["threat"] for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
            target_o = torch.tensor([0.85 if s["emotion_idx"] == 2 else 0.05 for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
            target_g = torch.tensor([0.85 if s["emotion_idx"] == 4 else 0.05 for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
            target_c = torch.tensor([0.85 if s["emotion_idx"] in [1, 3] else 0.05 for s in batch], dtype=torch.float32, device=device).unsqueeze(1)
            target_drives = torch.cat([target_r, target_t, target_o, target_g, target_c], dim=1)

            optimizer.zero_grad()
            sem_embed, logits, pred_drives = model.forward_understanding(tokens)
            h_sim = _simulate_turn_receptors(model.h_baseline, pred_drives.detach(), labels)
            pred_steering = model.steering_head(torch.cat([sem_embed, h_sim], dim=-1))
            target_steering = _compute_steering_targets(proto, labels, target_drives)
            loss_ce = ce_loss_fn(logits, labels)
            loss_drive = mse_loss_fn(pred_drives, target_drives)
            loss_steering = mse_loss_fn(pred_steering, target_steering)
            loss = loss_ce + 1.25 * loss_drive + 0.5 * loss_steering

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += len(batch)

        scheduler.step()
        train_acc = (correct / total) * 100.0
        avg_loss = total_loss / num_batches

        # Validation
        model.eval()
        val_correct = 0
        val_loss_accum = 0.0
        val_batches = 0
        with torch.no_grad():
            for i in range(0, len(val_samples), batch_size):
                v_batch = val_samples[i : i+batch_size]
                v_tokens = model.tokenizer.batch_tokenize([s["text"] for s in v_batch]).to(device)
                v_labels = torch.tensor([s["emotion_idx"] for s in v_batch], dtype=torch.long, device=device)
                v_tr = torch.tensor([s["reward"] for s in v_batch], dtype=torch.float32, device=device).unsqueeze(1)
                v_tt = torch.tensor([s["threat"] for s in v_batch], dtype=torch.float32, device=device).unsqueeze(1)
                v_to = torch.tensor([0.85 if s["emotion_idx"] == 2 else 0.05 for s in v_batch], dtype=torch.float32, device=device).unsqueeze(1)
                v_tg = torch.tensor([0.85 if s["emotion_idx"] == 4 else 0.05 for s in v_batch], dtype=torch.float32, device=device).unsqueeze(1)
                v_tc = torch.tensor([0.85 if s["emotion_idx"] in [1, 3] else 0.05 for s in v_batch], dtype=torch.float32, device=device).unsqueeze(1)
                v_target_drives = torch.cat([v_tr, v_tt, v_to, v_tg, v_tc], dim=1)
                v_sem, v_logits, v_drives = model.forward_understanding(v_tokens)
                v_preds = torch.argmax(v_logits, dim=1)
                vh_sim = _simulate_turn_receptors(model.h_baseline, v_drives, v_preds)
                v_pred_steering = model.steering_head(torch.cat([v_sem, vh_sim], dim=-1))
                v_target_steering = _compute_steering_targets(proto, v_labels, v_target_drives)
                val_loss_accum += (
                    ce_loss_fn(v_logits, v_labels)
                    + 1.25 * mse_loss_fn(v_drives, v_target_drives)
                    + 0.5 * mse_loss_fn(v_pred_steering, v_target_steering)
                ).item()
                val_batches += 1
                val_correct += (v_preds == v_labels).sum().item()

        val_acc = (val_correct / len(val_samples)) * 100.0 if val_samples else train_acc
        avg_val_loss = (val_loss_accum / val_batches) if val_batches else avg_loss
        print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Train Acc: {train_acc:.1f}% | Val Acc: {val_acc:.1f}% | LR: {scheduler.get_last_lr()[0]:.6f}")

        # Checkpoint best model (v3.0 format)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            save_path = "/kaggle/working/" + output_checkpoint if os.path.exists("/kaggle/working") else output_checkpoint
            torch.save({
                "checkpoint_format_version": "3.0",
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
                "training_loss": round(avg_loss, 4),
                "final_loss": round(avg_loss, 4),
                "val_accuracy": round(val_acc, 2),
                "validation_metrics": {
                    "val_accuracy": round(val_acc, 2),
                    "val_loss": round(avg_val_loss, 4)
                },
                "parameter_count": {
                    "total_parameters": sum(p.numel() for p in model.parameters()),
                    "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)
                },
                "model_architecture_configuration": {
                    "vocab_size": 8192,
                    "embed_dim": 128,
                    "hidden_dim": 128,
                    "max_seq_len": 128,
                    "version": "3.0"
                },
                "timestamp": time.time()
            }, save_path)

    elapsed = time.time() - start_time
    target_path = "/kaggle/working/" + output_checkpoint if os.path.exists("/kaggle/working") else output_checkpoint
    print("=" * 70)
    print(f"[+] Training completed in {elapsed:.1f}s! Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"[+] Checkpoint saved to: {target_path}")
    if os.path.exists(target_path):
        print(f"[+] File size: {os.path.getsize(target_path) / 1024:.1f} KB")
    print("=" * 70)
    print("[*] To load this in your local Web UI:")
    print("    1. Download 'trained_dynamic_affective_ann.pt' from the Kaggle Output file viewer.")
    print("    2. Click 'Import Trained Checkpoint' in the Web Studio Training Studio.")
    print("=" * 70)


if __name__ == "__main__":
    train_affective_model(epochs=15, batch_size=32, lr=0.003)
