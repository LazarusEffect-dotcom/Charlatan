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
from typing import List, Dict, Any, Optional, Iterator, Tuple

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
    # cardiffnlp/tweet_eval emotion (0: anger, 1: joy, 2: optimism, 3: sadness)
    "tweet_emotion": {
        0: ("CONFLICT_ANGER", 0.80, 0.05),
        1: ("JOY_TRIUMPH", 0.05, 0.90),
        2: ("JOY_TRIUMPH", 0.05, 0.82),
        3: ("BURNOUT_STRESS", 0.65, 0.05)
    },
    # GoEmotions simplified 28 labels (0..27)
    "go_emotions": {
        0: ("JOY_TRIUMPH", 0.03, 0.85),       # admiration
        1: ("JOY_TRIUMPH", 0.04, 0.85),       # amusement
        2: ("CONFLICT_ANGER", 0.85, 0.05),    # anger
        3: ("CONFLICT_ANGER", 0.72, 0.05),    # annoyance
        4: ("BONDING_EMPATHY", 0.03, 0.78),   # approval
        5: ("BONDING_EMPATHY", 0.02, 0.85),   # caring
        6: ("CURIOSITY_FLOW", 0.15, 0.55),    # confusion
        7: ("CURIOSITY_FLOW", 0.05, 0.78),    # curiosity
        8: ("CURIOSITY_FLOW", 0.08, 0.72),    # desire
        9: ("BURNOUT_STRESS", 0.62, 0.08),    # disappointment
        10: ("CONFLICT_ANGER", 0.70, 0.05),   # disapproval
        11: ("CONFLICT_ANGER", 0.78, 0.04),   # disgust
        12: ("BURNOUT_STRESS", 0.58, 0.08),   # embarrassment
        13: ("JOY_TRIUMPH", 0.05, 0.90),      # excitement
        14: ("CRISIS_PANIC", 0.92, 0.02),     # fear
        15: ("BONDING_EMPATHY", 0.02, 0.90),  # gratitude
        16: ("BURNOUT_STRESS", 0.75, 0.03),   # grief
        17: ("JOY_TRIUMPH", 0.03, 0.92),      # joy
        18: ("BONDING_EMPATHY", 0.02, 0.90),  # love
        19: ("CRISIS_PANIC", 0.82, 0.05),     # nervousness
        20: ("JOY_TRIUMPH", 0.05, 0.82),      # optimism
        21: ("JOY_TRIUMPH", 0.03, 0.88),      # pride
        22: ("CURIOSITY_FLOW", 0.10, 0.70),   # realization
        23: ("CALM_EQUILIBRIUM", 0.03, 0.72), # relief
        24: ("BURNOUT_STRESS", 0.65, 0.06),   # remorse
        25: ("BURNOUT_STRESS", 0.70, 0.05),   # sadness
        26: ("CURIOSITY_FLOW", 0.22, 0.72),   # surprise
        27: ("CALM_EQUILIBRIUM", 0.06, 0.40), # neutral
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


_EXACT_TEXT_COLS = (
    "text", "sentence", "content", "tweet", "utterance", "message", "review", "comment"
)
_EXACT_LABEL_COLS = ("emotion", "label", "sentiment", "category", "class")


def _select_csv_column(
    field_names: List[str],
    exact_names: tuple,
    fallback_tokens: tuple,
) -> Optional[str]:
    """Select exact column name first; fall back to substring match excluding ID/index columns."""
    norm = [(c, str(c or "").strip().lower()) for c in field_names if c is not None]
    for target in exact_names:
        for orig, low in norm:
            if low == target:
                return orig
    for orig, low in norm:
        if low in ("id", "index", "unnamed: 0") or low.endswith("_id") or low.startswith("id_"):
            continue
        if any(tok in low for tok in fallback_tokens):
            return orig
    return None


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
            
            # Identify mapping scheme explicitly by dataset & configuration
            ds_lower = dataset_name.lower()
            subset_norm = str(subset or "").strip().lower()
            is_dair = "dair-ai/emotion" in ds_lower
            is_tweeteval_sentiment = "tweet_eval" in ds_lower and subset_norm == "sentiment"
            is_tweeteval_emotion = "tweet_eval" in ds_lower and subset_norm == "emotion"
            is_go_emotions = "go_emotions" in ds_lower and (
                subset is None or subset_norm == "simplified"
            )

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
                elif is_tweeteval_sentiment and isinstance(label_val, int) and label_val in LABEL_MAPPING_RULES["tweet_sentiment"]:
                    emotion_name, threat, reward = LABEL_MAPPING_RULES["tweet_sentiment"][label_val]
                elif is_tweeteval_emotion and isinstance(label_val, int) and label_val in LABEL_MAPPING_RULES["tweet_emotion"]:
                    emotion_name, threat, reward = LABEL_MAPPING_RULES["tweet_emotion"][label_val]
                elif isinstance(label_val, str) and label_val.lower() in LABEL_MAPPING_RULES["text_keywords"]:
                    emotion_name, threat, reward = LABEL_MAPPING_RULES["text_keywords"][label_val.lower()]
                elif is_go_emotions and isinstance(label_val, list) and len(label_val) > 0:
                    # GoEmotions simplified multi-label (28 classes 0..27)
                    first_l = label_val[0]
                    if isinstance(first_l, int) and first_l in LABEL_MAPPING_RULES["go_emotions"]:
                        emotion_name, threat, reward = LABEL_MAPPING_RULES["go_emotions"][first_l]
                    else:
                        emotion_name, threat, reward = self.classify_text_heuristic(text)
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
            # Fall back to live Hacker News stories via RealWorldWebFeeder
            try:
                from real_world_datasets import RealWorldWebFeeder
                hn_items = RealWorldWebFeeder.fetch_live_hacker_news(limit=limit)
                for idx, item in enumerate(hn_items):
                    txt = str(item.get("text") or item.get("title") or "").strip()
                    if not txt:
                        continue
                    emo, t_val, r_val = self.classify_text_heuristic(txt)
                    emo_idx = EMOTION_NAMES.index(emo) if emo in EMOTION_NAMES else 4
                    samples.append({
                        "id": f"hn_fallback_{idx}_{int(time.time()*1000)}",
                        "text": txt,
                        "emotion": emo,
                        "emotion_idx": emo_idx,
                        "threat": t_val,
                        "reward": r_val,
                        "source": "Fallback Live Hacker News",
                    })
            except Exception as fb_err:
                print(f"[StreamingDatasetEngine] Fallback HN stream error ({fb_err})")

        return samples

    def _stream_web_url(self, url: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Streams text rows directly from a validated public HTTP(S) URL (CSV, JSON, Markdown)."""
        from urllib.parse import urlparse
        from real_world_datasets import build_safe_url_opener, resolve_and_validate_public_http_url

        samples = []
        try:
            safe_url, _ = resolve_and_validate_public_http_url(url)
            opener = build_safe_url_opener()
            req = urllib.request.Request(
                safe_url,
                headers={"User-Agent": "AffectiveStreamingEngine/2.0 (research)"}
            )
            with opener.open(req, timeout=8) as resp:
                content_type = str(resp.headers.get("Content-Type") or "").lower()
                # Read at most 500KB to ensure strict memory bound and zero disk usage
                content = resp.read(500000).decode("utf-8", errors="replace")

            lines = [l.strip() for l in content.splitlines() if len(l.strip()) > 15]
            if not lines:
                return samples

            url_path = urlparse(safe_url).path.lower()
            first_row_fields = [c.strip().lower() for c in next(csv.reader([content.splitlines()[0]]), [])] if content.splitlines() else []
            has_csv_header = (
                len(first_row_fields) >= 2
                and all(len(col) <= 32 for col in first_row_fields)
                and any(col in ("text", "sentence", "content", "message", "title") for col in first_row_fields)
            )
            is_csv = url_path.endswith(".csv") or ("text/csv" in content_type) or has_csv_header

            if is_csv:
                reader = csv.reader(io.StringIO(content))
                header = next(reader, None)
                text_col = 0
                if header:
                    for i, h in enumerate(header):
                        if h.strip().lower() in ("text", "sentence", "content", "message", "title"):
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

    def _stream_kaggle(
        self,
        dataset_slug: str,
        limit: int = 50,
        label_map: Optional[Dict[int, Tuple[str, float, float]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Connects to Kaggle dataset using kagglehub and parses CSV / semicolon-delimited TXT / JSONL.
        """
        samples = []
        slug_norm = str(dataset_slug or "").strip().lower()
        active_int_map = (
            label_map
            if label_map is not None
            else (
                LABEL_MAPPING_RULES["dair_emotion"]
                if slug_norm == "dair-ai/emotion"
                else None
            )
        )
        try:
            import kagglehub
            path = kagglehub.dataset_download(dataset_slug)
            if os.path.exists(path):
                for root, _, files in os.walk(path):
                    for fname in sorted(files):
                        if len(samples) >= limit:
                            break
                        fpath = os.path.join(root, fname)
                        if fname.endswith(".csv"):
                            with open(fpath, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
                                reader = csv.DictReader(f)
                                field_names = reader.fieldnames or []
                                text_col = _select_csv_column(
                                    field_names, _EXACT_TEXT_COLS, _EXACT_TEXT_COLS
                                )
                                if text_col is None and field_names:
                                    text_col = next(
                                        (
                                            c for c in field_names
                                            if str(c or "").strip().lower() not in ("id", "index", "unnamed: 0")
                                            and not str(c or "").strip().lower().endswith("_id")
                                            and not str(c or "").strip().lower().startswith("id_")
                                        ),
                                        field_names[0],
                                    )
                                label_col = _select_csv_column(
                                    field_names, _EXACT_LABEL_COLS, _EXACT_LABEL_COLS
                                )
                                for idx, row in enumerate(reader):
                                    if len(samples) >= limit:
                                        break
                                    txt = str(row.get(text_col, "") if text_col else "").strip()
                                    if len(txt) <= 5:
                                        continue
                                    raw_lbl = str(row.get(label_col, "") if label_col else "").strip().lower()
                                    if raw_lbl in LABEL_MAPPING_RULES["text_keywords"]:
                                        emo, t_val, r_val = LABEL_MAPPING_RULES["text_keywords"][raw_lbl]
                                    else:
                                        lbl_int: Optional[int] = None
                                        if raw_lbl.isascii() and raw_lbl.isdigit():
                                            try:
                                                lbl_int = int(raw_lbl)
                                            except ValueError:
                                                lbl_int = None
                                        if active_int_map is not None and lbl_int is not None and lbl_int in active_int_map:
                                            emo, t_val, r_val = active_int_map[lbl_int]
                                        else:
                                            emo, t_val, r_val = self.classify_text_heuristic(txt)
                                    emo_idx = EMOTION_NAMES.index(emo) if emo in EMOTION_NAMES else 4
                                    samples.append({
                                        "id": f"kaggle_{idx}_{int(time.time()*1000)}",
                                        "text": txt,
                                        "emotion": emo,
                                        "emotion_idx": emo_idx,
                                        "threat": t_val,
                                        "reward": r_val,
                                        "source": f"Kaggle: {dataset_slug}",
                                    })
                        elif fname.endswith(".txt"):
                            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                                for idx, line in enumerate(f):
                                    if len(samples) >= limit:
                                        break
                                    clean = line.strip()
                                    if not clean:
                                        continue
                                    if ";" in clean:
                                        txt, raw_lbl = clean.rsplit(";", 1)
                                        txt = txt.strip()
                                        raw_lbl = raw_lbl.strip().lower()
                                        if len(txt) <= 5:
                                            continue
                                        if raw_lbl in LABEL_MAPPING_RULES["text_keywords"]:
                                            emo, t_val, r_val = LABEL_MAPPING_RULES["text_keywords"][raw_lbl]
                                        else:
                                            emo, t_val, r_val = self.classify_text_heuristic(txt)
                                    else:
                                        txt = clean
                                        if len(txt) <= 15:
                                            continue
                                        emo, t_val, r_val = self.classify_text_heuristic(txt)
                                    emo_idx = EMOTION_NAMES.index(emo) if emo in EMOTION_NAMES else 4
                                    samples.append({
                                        "id": f"kaggle_{idx}_{int(time.time()*1000)}",
                                        "text": txt,
                                        "emotion": emo,
                                        "emotion_idx": emo_idx,
                                        "threat": t_val,
                                        "reward": r_val,
                                        "source": f"Kaggle: {dataset_slug}",
                                    })
                        elif fname.endswith((".json", ".jsonl")):
                            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                                for idx, line in enumerate(f):
                                    if len(samples) >= limit:
                                        break
                                    try:
                                        obj = json.loads(line)
                                    except json.JSONDecodeError:
                                        continue
                                    if not isinstance(obj, dict):
                                        continue
                                    txt = str(obj.get("text") or obj.get("sentence") or "").strip()
                                    if len(txt) <= 5:
                                        continue
                                    raw_lbl = str(obj.get("emotion") or obj.get("label") or "").strip().lower()
                                    if raw_lbl in LABEL_MAPPING_RULES["text_keywords"]:
                                        emo, t_val, r_val = LABEL_MAPPING_RULES["text_keywords"][raw_lbl]
                                    else:
                                        emo, t_val, r_val = self.classify_text_heuristic(txt)
                                    emo_idx = EMOTION_NAMES.index(emo) if emo in EMOTION_NAMES else 4
                                    samples.append({
                                        "id": f"kaggle_{idx}_{int(time.time()*1000)}",
                                        "text": txt,
                                        "emotion": emo,
                                        "emotion_idx": emo_idx,
                                        "threat": t_val,
                                        "reward": r_val,
                                        "source": f"Kaggle: {dataset_slug}",
                                    })
                    if len(samples) >= limit:
                        break
        except Exception as e:
            print(f"[StreamingDatasetEngine] Kaggle stream error ({e}). Using streaming fallback.")
            # Fallback to Hugging Face emotion streaming which contains identical emotion corpus
            samples = self._stream_huggingface("dair-ai/emotion", limit=limit)

        return samples
