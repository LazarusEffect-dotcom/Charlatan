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
from typing import List, Dict, Any, Tuple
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
    def __init__(self, vocab_size: int = 8192, max_seq_len: int = 64):
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.pad_token_id = 0
        self.unk_token_id = 1

    def tokenize(self, text: str) -> torch.Tensor:
        clean = text.lower().strip()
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
            ids = [self.unk_token_id]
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

    def forward_understanding(self, input_ids: torch.Tensor):
        sem_embed = self.encoder(input_ids)
        emotion_logits = self.emotion_head(sem_embed)
        drives = self.drive_head(sem_embed)
        return sem_embed, emotion_logits, drives


# -------------------------------------------------------------
# 2. DATASET INGESTION (KAGGLE / STREAMING ZERO DOWNLOAD)
# -------------------------------------------------------------
def load_kaggle_or_streaming_data(max_samples: int = 10000) -> List[Dict[str, Any]]:
    samples = []
    print("[*] Checking for attached Kaggle datasets in /kaggle/input...")
    
    # Check if user attached a Kaggle dataset
    kaggle_input = "/kaggle/input"
    found_kaggle_csv = False
    if os.path.exists(kaggle_input):
        for root, _, files in os.walk(kaggle_input):
            for fname in files:
                if fname.endswith(".csv"):
                    fpath = os.path.join(root, fname)
                    print(f"[*] Found Kaggle dataset file: {fpath}")
                    try:
                        import pandas as pd
                        df = pd.read_csv(fpath)
                        text_col = None
                        label_col = None
                        for c in df.columns:
                            cl = c.lower()
                            if "text" in cl or "sentence" in cl or "content" in cl or "tweet" in cl:
                                text_col = c
                            if "emotion" in cl or "label" in cl or "sentiment" in cl:
                                label_col = c
                        
                        if text_col:
                            for _, row in df.iterrows():
                                if len(samples) >= max_samples:
                                    break
                                txt = str(row[text_col]).strip()
                                if len(txt) > 5:
                                    emo_idx = 4
                                    threat, reward = 0.1, 0.4
                                    if label_col:
                                        l_val = str(row[label_col]).lower()
                                        if any(k in l_val for k in ["sad", "burnout", "depress"]):
                                            emo_idx, threat, reward = 3, 0.65, 0.05
                                        elif any(k in l_val for k in ["joy", "happy", "triumph", "pos"]):
                                            emo_idx, threat, reward = 0, 0.05, 0.90
                                        elif any(k in l_val for k in ["love", "empathy", "care", "gratitude"]):
                                            emo_idx, threat, reward = 2, 0.02, 0.85
                                        elif any(k in l_val for k in ["fear", "panic", "crisis", "terror"]):
                                            emo_idx, threat, reward = 1, 0.90, 0.02
                                        elif any(k in l_val for k in ["anger", "angry", "hate", "conflict"]):
                                            emo_idx, threat, reward = 5, 0.85, 0.05
                                        elif any(k in l_val for k in ["surprise", "curiosity", "flow"]):
                                            emo_idx, threat, reward = 6, 0.20, 0.70
                                    
                                    samples.append({
                                        "text": txt,
                                        "emotion_idx": emo_idx,
                                        "emotion": EMOTION_NAMES[emo_idx],
                                        "threat": threat,
                                        "reward": reward
                                    })
                            found_kaggle_csv = True
                            print(f"[+] Loaded {len(samples)} samples directly from Kaggle attached dataset.")
                            break
                    except Exception as ex:
                        print(f"[-] Could not parse {fpath}: {ex}")

    # Fallback to direct HTTP streaming from Hugging Face if no Kaggle input
    if not found_kaggle_csv or len(samples) < 100:
        print("[*] Streaming online emotions corpus from Hugging Face (Zero disk download)...")
        try:
            from datasets import load_dataset
            ds = load_dataset("dair-ai/emotion", split="train", streaming=True)
            mapping = {
                0: (3, 0.65, 0.05), # sadness -> BURNOUT_STRESS
                1: (0, 0.05, 0.90), # joy -> JOY_TRIUMPH
                2: (2, 0.02, 0.85), # love -> BONDING_EMPATHY
                3: (5, 0.85, 0.05), # anger -> CONFLICT_ANGER
                4: (1, 0.90, 0.02), # fear -> CRISIS_PANIC
                5: (6, 0.20, 0.70), # surprise -> CURIOSITY_FLOW
            }
            for item in ds:
                if len(samples) >= max_samples:
                    break
                txt = item.get("text", "")
                lbl = item.get("label", 4)
                emo_idx, threat, reward = mapping.get(lbl, (4, 0.1, 0.4))
                samples.append({
                    "text": txt,
                    "emotion_idx": emo_idx,
                    "emotion": EMOTION_NAMES[emo_idx],
                    "threat": threat,
                    "reward": reward
                })
            print(f"[+] Successfully streamed {len(samples)} samples in-memory.")
        except Exception as e:
            print(f"[-] Stream fallback: {e}")

    return samples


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
    if not samples:
        print("[!] No training samples available. Exiting.")
        return

    random.shuffle(samples)
    split_idx = int(len(samples) * 0.9)
    train_samples = samples[:split_idx]
    val_samples = samples[split_idx:]
    print(f"[*] Training on {len(train_samples)} samples, Validating on {len(val_samples)} samples.")

    model = AffectiveANNModel(vocab_size=8192).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()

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
            loss_ce = ce_loss_fn(logits, labels)
            loss_drive = mse_loss_fn(pred_drives, target_drives)
            loss = loss_ce + 1.25 * loss_drive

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
        with torch.no_grad():
            for i in range(0, len(val_samples), batch_size):
                v_batch = val_samples[i : i+batch_size]
                v_tokens = model.tokenizer.batch_tokenize([s["text"] for s in v_batch]).to(device)
                v_labels = torch.tensor([s["emotion_idx"] for s in v_batch], dtype=torch.long, device=device)
                _, v_logits, _ = model.forward_understanding(v_tokens)
                val_correct += (torch.argmax(v_logits, dim=1) == v_labels).sum().item()

        val_acc = (val_correct / len(val_samples)) * 100.0 if val_samples else train_acc
        print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.1f}% | Val Acc: {val_acc:.1f}% | LR: {scheduler.get_last_lr()[0]:.6f}")

        # Checkpoint best model (v2.0 format)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            save_path = "/kaggle/working/" + output_checkpoint if os.path.exists("/kaggle/working") else output_checkpoint
            torch.save({
                "checkpoint_format_version": "2.0",
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
                "training_loss": round(avg_loss, 4),
                "final_loss": round(avg_loss, 4),
                "val_accuracy": round(val_acc, 2),
                "validation_metrics": {
                    "val_accuracy": round(val_acc, 2),
                    "val_loss": round(avg_loss, 4)
                },
                "parameter_count": {
                    "total_parameters": sum(p.numel() for p in model.parameters()),
                    "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)
                },
                "model_architecture_configuration": {
                    "vocab_size": 8192,
                    "embed_dim": 128,
                    "hidden_dim": 128,
                    "max_seq_len": 64,
                    "version": "2.0"
                },
                "timestamp": time.time()
            }, save_path)

    elapsed = time.time() - start_time
    target_path = "/kaggle/working/" + output_checkpoint if os.path.exists("/kaggle/working") else output_checkpoint
    print("=" * 70)
    print(f"[+] Training completed in {elapsed:.1f}s! Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"[+] Checkpoint saved to: {target_path}")
    print(f"[+] File size: {os.path.getsize(target_path) / 1024:.1f} KB")
    print("=" * 70)
    print("[*] To load this in your local Web UI:")
    print("    1. Download 'trained_dynamic_affective_ann.pt' from the Kaggle Output file viewer.")
    print("    2. Click 'Import Trained Checkpoint' in the Web Studio Training Studio.")
    print("=" * 70)


if __name__ == "__main__":
    train_affective_model(epochs=15, batch_size=32, lr=0.003)
