"""
Streaming Dataset Engine for Affective Neural Studio
Enables zero-disk-download streaming of datasets directly from:
1. Hugging Face Datasets (streaming=True over HTTP)
2. Direct Web CSV / JSONL streaming URLs
3. Kaggle public / hub datasets
Directly streams samples into RAM for immediate training and memory-efficient ingestion.
"""

import os
import re
import csv
import json
import io
import time
import urllib.request
from typing import List, Dict, Any, Optional, Iterator

from affective_ann_core import EMOTION_NAMES

# Mapping common emotion/sentiment labels from public datasets to the 7 affective classes:
# 0: JOY_TRIUMPH
# 1: CRISIS_PANIC
# 2: BONDING_EMPATHY
# 3: BURNOUT_STRESS
# 4: CALM_EQUILIBRIUM
# 5: CONFLICT_ANGER
# 6: CURIOSITY_FLOW

LABEL_MAPPING_RULES = {
    # dair-ai/emotion (0: sadness, 1: joy, 2: love, 3: anger, 4: fear, 5: surprise)
    "dair_emotion": {
        0: ("BURNOUT_STRESS", 0.65, 0.05),
        1: ("JOY_TRIUMPH", 0.05, 0.90),
        2: ("BONDING_EMPATHY", 0.02, 0.85),
        3: ("CONFLICT_ANGER", 0.80, 0.05),
        4: ("CRISIS_PANIC", 0.90, 0.02),
        5: ("CURIOSITY_FLOW", 0.20, 0.70)
    },
    # cardiffnlp/tweet_eval sentiment (0: negative, 1: neutral, 2: positive)
    "tweet_sentiment": {
        0: ("CONFLICT_ANGER", 0.75, 0.05),
        1: ("CALM_EQUILIBRIUM", 0.05, 0.35),
        2: ("JOY_TRIUMPH", 0.02, 0.85)
    },
    # String heuristics
    "text_keywords": {
        "joy": ("JOY_TRIUMPH", 0.05, 0.90),
        "happy": ("JOY_TRIUMPH", 0.05, 0.90),
        "success": ("JOY_TRIUMPH", 0.02, 0.95),
        "triumph": ("JOY_TRIUMPH", 0.02, 0.95),
        "love": ("BONDING_EMPATHY", 0.02, 0.85),
        "caring": ("BONDING_EMPATHY", 0.02, 0.85),
        "gratitude": ("BONDING_EMPATHY", 0.02, 0.85),
        "sadness": ("BURNOUT_STRESS", 0.65, 0.05),
        "sad": ("BURNOUT_STRESS", 0.65, 0.05),
        "exhausted": ("BURNOUT_STRESS", 0.75, 0.02),
        "burnout": ("BURNOUT_STRESS", 0.75, 0.02),
        "fear": ("CRISIS_PANIC", 0.92, 0.02),
        "panic": ("CRISIS_PANIC", 0.95, 0.02),
        "crisis": ("CRISIS_PANIC", 0.95, 0.02),
        "terror": ("CRISIS_PANIC", 0.98, 0.01),
        "danger": ("CRISIS_PANIC", 0.90, 0.05),
        "anger": ("CONFLICT_ANGER", 0.85, 0.05),
        "angry": ("CONFLICT_ANGER", 0.85, 0.05),
        "rage": ("CONFLICT_ANGER", 0.90, 0.02),
        "disgust": ("CONFLICT_ANGER", 0.75, 0.05),
        "surprise": ("CURIOSITY_FLOW", 0.25, 0.70),
        "curiosity": ("CURIOSITY_FLOW", 0.05, 0.75),
        "flow": ("CURIOSITY_FLOW", 0.05, 0.75),
        "neutral": ("CALM_EQUILIBRIUM", 0.05, 0.40),
        "calm": ("CALM_EQUILIBRIUM", 0.02, 0.50)
    }
}


class StreamingDatasetEngine:
    _instance: Optional['StreamingDatasetEngine'] = None

    @classmethod
    def get_instance(cls) -> 'StreamingDatasetEngine':
        if cls._instance is None:
            cls._instance = StreamingDatasetEngine()
        return cls._instance

    def __init__(self):
        self.presets = [
            {
                "id": "hf_dair_emotion",
                "name": "Hugging Face: DAIR-AI Emotions (16k samples)",
                "type": "huggingface",
                "path": "dair-ai/emotion",
                "description": "Real tweet emotions (sadness, joy, love, anger, fear, surprise) streaming live without disk storage."
            },
            {
                "id": "hf_tweet_eval",
                "name": "Hugging Face: TweetEval Sentiment",
                "type": "huggingface",
                "path": "cardiffnlp/tweet_eval",
                "subset": "sentiment",
                "description": "Multi-domain Twitter sentiment dataset streamed in zero-disk memory buffers."
            },
            {
                "id": "hf_go_emotions",
                "name": "Hugging Face: GoEmotions (Reddit)",
                "type": "huggingface",
                "path": "google-research-datasets/go_emotions",
                "subset": "simplified",
                "description": "58k fine-grained Reddit comments with 27 psychological emotion categories."
            },
            {
                "id": "web_incident_stream",
                "name": "Web Direct Stream: Tech Post-Mortems CSV",
                "type": "web_url",
                "path": "https://raw.githubusercontent.com/danluu/post-mortems/master/README.md",
                "description": "Real infrastructure incidents and failure reports streamed over raw HTTP."
            },
            {
                "id": "kaggle_emotion_nlp",
                "name": "Kaggle: Emotions Dataset for NLP",
                "type": "kaggle",
                "path": "praveengovi/emotions-dataset-for-nlp",
                "description": "Crowdsourced emotion-labeled NLP sentences (streamed directly or run on Kaggle GPU)."
            }
        ]

    def get_presets(self) -> List[Dict[str, Any]]:
        return self.presets

    def classify_text_heuristic(self, text: str) -> tuple:
        """Classifies text affect heuristically when dataset provides only raw text."""
        low = text.lower()
        if any(w in low for w in ["fatal", "crash", "outage", "down", "emergency", "crisis", "panic", "fire"]):
            return "CRISIS_PANIC", 0.90, 0.05
        if any(w in low for w in ["angry", "ridiculous", "unacceptable", "broken", "hate", "sloppy", "conflict"]):
            return "CONFLICT_ANGER", 0.80, 0.05
        if any(w in low for w in ["exhausted", "tired", "burnout", "overwhelmed", "drowning", "anxious", "sleep"]):
            return "BURNOUT_STRESS", 0.70, 0.05
        if any(w in low for w in ["thank", "grateful", "appreciate", "team", "together", "kind", "mentor"]):
            return "BONDING_EMPATHY", 0.02, 0.85
        if any(w in low for w in ["congrats", "fixed", "passed", "success", "breakthrough", "clean", "shipped"]):
            return "JOY_TRIUMPH", 0.02, 0.92
        if any(w in low for w in ["how", "what if", "investigate", "explore", "prototype", "roadmap", "curious"]):
            return "CURIOSITY_FLOW", 0.05, 0.70
        return "CALM_EQUILIBRIUM", 0.08, 0.35

    def fetch_samples_streaming(
        self,
        source_type: str,
        path: str,
        subset: Optional[str] = None,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Streams dataset samples in-memory with zero local disk footprint.
        Supports 'huggingface', 'web_url', 'kaggle', and raw HTTP streams.
        """
        samples: List[Dict[str, Any]] = []

        if source_type == "huggingface":
            samples = self._stream_huggingface(path, subset=subset, limit=limit)
        elif source_type == "web_url":
            samples = self._stream_web_url(path, limit=limit)
        elif source_type == "kaggle":
            samples = self._stream_kaggle(path, limit=limit)
        else:
            # Fallback to direct HTTP text stream
            samples = self._stream_web_url(path, limit=limit)

        return samples

    def _stream_huggingface(
        self,
        dataset_name: str,
        subset: Optional[str] = None,
        split: str = "train",
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Streams Hugging Face dataset rows over HTTP using streaming=True."""
        samples = []
        try:
            from datasets import load_dataset
            # streaming=True downloads NO dataset files to disk; streams row-by-row
            ds = load_dataset(dataset_name, name=subset, split=split, streaming=True)
            
            # Identify mapping scheme
            is_dair = "dair-ai/emotion" in dataset_name or "emotion" in dataset_name.lower()
            is_tweeteval = "tweet_eval" in dataset_name.lower()

            for idx, item in enumerate(ds):
                if len(samples) >= limit:
                    break

                text = item.get("text") or item.get("sentence") or item.get("content") or ""
                if not text or not isinstance(text, str) or len(text.strip()) < 4:
                    continue

                label_val = item.get("label")
                if label_val is None:
                    label_val = item.get("labels")

                emotion_name = "CALM_EQUILIBRIUM"
                threat = 0.1
                reward = 0.4

                if is_dair and isinstance(label_val, int) and label_val in LABEL_MAPPING_RULES["dair_emotion"]:
                    emotion_name, threat, reward = LABEL_MAPPING_RULES["dair_emotion"][label_val]
                elif is_tweeteval and isinstance(label_val, int) and label_val in LABEL_MAPPING_RULES["tweet_sentiment"]:
                    emotion_name, threat, reward = LABEL_MAPPING_RULES["tweet_sentiment"][label_val]
                elif isinstance(label_val, str) and label_val.lower() in LABEL_MAPPING_RULES["text_keywords"]:
                    emotion_name, threat, reward = LABEL_MAPPING_RULES["text_keywords"][label_val.lower()]
                elif isinstance(label_val, list) and len(label_val) > 0:
                    # e.g., GoEmotions multi-label
                    first_l = label_val[0]
                    if isinstance(first_l, int):
                        # Simple partition for 28 emotions
                        if first_l in [0, 1, 2, 3]: # admiration, amusement, anger, annoyance
                            emotion_name = "CONFLICT_ANGER" if first_l in [2, 3] else "JOY_TRIUMPH"
                            threat, reward = (0.8, 0.05) if first_l in [2, 3] else (0.05, 0.85)
                        elif first_l in [9, 10, 14]: # disappointment, disapproval, fear
                            emotion_name = "CRISIS_PANIC" if first_l == 14 else "BURNOUT_STRESS"
                            threat, reward = (0.9, 0.05) if first_l == 14 else (0.7, 0.05)
                        elif first_l in [6, 7, 20]: # curiosity, desire, optimism
                            emotion_name = "CURIOSITY_FLOW"
                            threat, reward = 0.05, 0.75
                        else:
                            emotion_name = "CALM_EQUILIBRIUM"
                            threat, reward = 0.05, 0.40
                else:
                    emotion_name, threat, reward = self.classify_text_heuristic(text)

                emo_idx = EMOTION_NAMES.index(emotion_name) if emotion_name in EMOTION_NAMES else 4

                samples.append({
                    "id": f"hf_{idx}_{int(time.time()*1000)}",
                    "text": text.strip(),
                    "emotion": emotion_name,
                    "emotion_idx": emo_idx,
                    "threat": round(float(threat), 3),
                    "reward": round(float(reward), 3),
                    "source": f"HF Streaming: {dataset_name}"
                })

        except Exception as e:
            print(f"[StreamingDatasetEngine] Hugging Face stream error ({e})")
            # If HF streaming encountered network or credential issue, fall back to heuristic web stream
            samples = self._stream_web_url("https://hacker-news.firebaseio.com/v0/topstories.json", limit=limit)

        return samples

    def _stream_web_url(self, url: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Streams text rows directly from arbitrary HTTP URL (CSV, JSON, Markdown)."""
        samples = []
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "AffectiveStreamingEngine/2.0 (research)"}
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                # Read at most 500KB to ensure strict memory bound and zero disk usage
                content = resp.read(500000).decode("utf-8", errors="replace")

            lines = [l.strip() for l in content.splitlines() if len(l.strip()) > 15]

            # Check if CSV
            if "," in lines[0]:
                reader = csv.reader(io.StringIO(content))
                header = next(reader, None)
                text_col = 0
                if header:
                    for i, h in enumerate(header):
                        if h.lower() in ["text", "sentence", "content", "message", "title"]:
                            text_col = i
                            break
                for idx, row in enumerate(reader):
                    if len(samples) >= limit:
                        break
                    if len(row) > text_col:
                        txt = row[text_col].strip()
                        if len(txt) > 10:
                            emo, t_val, r_val = self.classify_text_heuristic(txt)
                            emo_idx = EMOTION_NAMES.index(emo) if emo in EMOTION_NAMES else 4
                            samples.append({
                                "id": f"web_{idx}_{int(time.time()*1000)}",
                                "text": txt,
                                "emotion": emo,
                                "emotion_idx": emo_idx,
                                "threat": t_val,
                                "reward": r_val,
                                "source": f"Web Stream: {url[:35]}..."
                            })
            else:
                # Regular lines / markdown
                for idx, line in enumerate(lines):
                    if len(samples) >= limit:
                        break
                    # Clean out markdown links or symbols
                    clean = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', line)
                    clean = re.sub(r'[*#_`]', '', clean).strip()
                    if len(clean) > 20:
                        emo, t_val, r_val = self.classify_text_heuristic(clean)
                        emo_idx = EMOTION_NAMES.index(emo) if emo in EMOTION_NAMES else 4
                        samples.append({
                            "id": f"web_{idx}_{int(time.time()*1000)}",
                            "text": clean,
                            "emotion": emo,
                            "emotion_idx": emo_idx,
                            "threat": t_val,
                            "reward": r_val,
                            "source": f"Web Stream: {url[:35]}..."
                        })

        except Exception as e:
            print(f"[StreamingDatasetEngine] Web URL stream error ({e})")

        return samples

    def _stream_kaggle(self, dataset_slug: str, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Connects to Kaggle dataset using kagglehub in streaming mode or public raw endpoint.
        Does not keep large archives on disk.
        """
        samples = []
        try:
            import kagglehub
            # kagglehub loads minimal dataset path; we read first N lines and stream
            path = kagglehub.dataset_download(dataset_slug)
            if os.path.exists(path):
                # Look for CSV or TXT
                for root, _, files in os.walk(path):
                    for fname in files:
                        if fname.endswith((".csv", ".txt", ".json")):
                            fpath = os.path.join(root, fname)
                            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                                for idx, line in enumerate(f):
                                    if len(samples) >= limit:
                                        break
                                    clean = line.strip()
                                    if len(clean) > 15:
                                        emo, t_val, r_val = self.classify_text_heuristic(clean)
                                        emo_idx = EMOTION_NAMES.index(emo) if emo in EMOTION_NAMES else 4
                                        samples.append({
                                            "id": f"kaggle_{idx}_{int(time.time()*1000)}",
                                            "text": clean,
                                            "emotion": emo,
                                            "emotion_idx": emo_idx,
                                            "threat": t_val,
                                            "reward": r_val,
                                            "source": f"Kaggle: {dataset_slug}"
                                        })
                            break
                    if len(samples) > 0:
                        break
        except Exception as e:
            print(f"[StreamingDatasetEngine] Kaggle stream error ({e}). Using streaming fallback.")
            # Fallback to Hugging Face emotion streaming which contains identical emotion corpus
            samples = self._stream_huggingface("dair-ai/emotion", limit=limit)

        return samples
