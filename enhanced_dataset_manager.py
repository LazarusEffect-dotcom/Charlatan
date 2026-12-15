"""
Enhanced Real-World Dataset Manager
Provides unified dataset management, ingestion, caching, and batch generation
for training the Affective ANN across real-world incidents, interactions, web feeds, and custom datasets.
"""

import os
import json
import time
import random
import tempfile
import threading
from typing import List, Dict, Any, Optional

from real_world_datasets import (
    REAL_INCIDENT_TIMELINES,
    REAL_INTERACTION_CORPUS,
    RealWorldWebFeeder,
    get_training_corpus,
    EMOTION_LABEL_MAP
)
from dynamic_dataset_engine import DynamicAffectiveDatasetEngine
from affective_ann_core import EMOTION_NAMES
from streaming_dataset_engine import StreamingDatasetEngine

EMOTION_ORDER = list(EMOTION_NAMES)  # Calm equilibrium, curiosity, bonding, joy, burnout, conflict, crisis
# Stability index: lower number = earlier in curriculum so stable classes learn first
def curriculum_key(emo: str) -> int:
    """Order index for curriculum learning: stable classes first, crisis last."""
    try:
        return EMOTION_ORDER.index(emo if isinstance(emo, str) else EMOTION_NAMES[emo])
    except ValueError:
        return EMOTION_ORDER.index("CALM_EQUILIBRIUM")


FEEDBACK_FILE = "user_feedback_dataset.json"
CUSTOM_SAMPLES_FILE = "custom_user_samples.json"


class EnhancedDatasetManager:
    _instance: Optional['EnhancedDatasetManager'] = None

    @classmethod
    def get_instance(cls) -> 'EnhancedDatasetManager':
        if cls._instance is None:
            cls._instance = EnhancedDatasetManager()
        return cls._instance

    def __init__(self):
        self._lock = threading.RLock()
        self.cached_hn_samples: List[Dict[str, Any]] = []
        self.scraped_url_samples: List[Dict[str, Any]] = []
        self.streaming_samples: List[Dict[str, Any]] = []
        self.custom_samples: List[Dict[str, Any]] = self._load_custom_samples()
        self.feedback_samples: List[Dict[str, Any]] = self._load_feedback_samples()

    @staticmethod
    def _atomic_write_json(filepath: str, data: Any) -> None:
        parent = os.path.dirname(os.path.abspath(filepath)) or "."
        os.makedirs(parent, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".ds_", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_path, filepath)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    def _load_custom_samples(self) -> List[Dict[str, Any]]:
        if os.path.exists(CUSTOM_SAMPLES_FILE):
            try:
                with open(CUSTOM_SAMPLES_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return []

    def _save_custom_samples(self):
        try:
            with self._lock:
                snapshot = list(self.custom_samples)
                self._atomic_write_json(CUSTOM_SAMPLES_FILE, snapshot)
        except Exception as e:
            print(f"[DatasetManager] Error saving custom samples: {e}")

    def _load_feedback_samples(self) -> List[Dict[str, Any]]:
        if os.path.exists(FEEDBACK_FILE):
            try:
                with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return []

    def _save_feedback_samples(self):
        try:
            with self._lock:
                snapshot = list(self.feedback_samples)
                self._atomic_write_json(FEEDBACK_FILE, snapshot)
        except Exception as e:
            print(f"[DatasetManager] Error saving feedback samples: {e}")

    def add_custom_sample(self, text: str, emotion: str, threat: float = 0.1, reward: float = 0.5, source: str = "User Added") -> Dict[str, Any]:
        """Adds a verified user sample to the custom corpus."""
        emo_idx = EMOTION_LABEL_MAP.get(emotion, 4)
        canonical = EMOTION_NAMES[emo_idx]
        sample = {
            "id": f"custom_{int(time.time() * 1000)}",
            "text": text.strip(),
            "emotion": canonical,
            "emotion_idx": emo_idx,
            "threat": round(float(threat), 3),
            "reward": round(float(reward), 3),
            "source": source,
            "timestamp": time.time()
        }
        with self._lock:
            self.custom_samples.append(sample)
        self._save_custom_samples()
        return sample

    def record_feedback(
        self,
        turn_id: int,
        user_message: str,
        response_text: str,
        detected_emotion: str,
        corrected_emotion: Optional[str] = None,
        is_positive: bool = True
    ) -> Dict[str, Any]:
        """Records active learning feedback from interactive UI turns."""
        final_emotion = corrected_emotion if corrected_emotion else detected_emotion
        emo_idx = EMOTION_LABEL_MAP.get(final_emotion, 4)
        canonical = EMOTION_NAMES[emo_idx]

        # Determine threat/reward from emotion
        if canonical in ["CRISIS_PANIC", "CONFLICT_ANGER"]:
            threat, reward = 0.85, 0.05
        elif canonical in ["JOY_TRIUMPH", "BONDING_EMPATHY"]:
            threat, reward = 0.05, 0.85
        elif canonical == "BURNOUT_STRESS":
            threat, reward = 0.65, 0.05
        elif canonical == "CURIOSITY_FLOW":
            threat, reward = 0.05, 0.60
        else:
            threat, reward = 0.10, 0.35

        feedback_entry = {
            "id": f"fb_{int(time.time() * 1000)}",
            "turn_id": turn_id,
            "text": user_message.strip(),
            "response": response_text[:120],
            "detected_emotion": detected_emotion,
            "corrected_emotion": corrected_emotion,
            "final_emotion": canonical,
            "emotion_idx": emo_idx,
            "is_positive": is_positive,
            "threat": threat,
            "reward": reward,
            "source": "Active User Feedback",
            "timestamp": time.time()
        }
        with self._lock:
            self.feedback_samples.append(feedback_entry)
        self._save_feedback_samples()
        return feedback_entry

    def fetch_hacker_news(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Pulls fresh live events from Hacker News API."""
        new_items = RealWorldWebFeeder.fetch_live_hacker_news(limit=limit)
        for item in new_items:
            emo_idx = EMOTION_LABEL_MAP.get(item["label"], 4)
            canonical = EMOTION_NAMES[emo_idx]
            item["emotion_idx"] = emo_idx
            item["emotion"] = canonical
        with self._lock:
            self.cached_hn_samples = list(new_items)
        return new_items

    def scrape_url(self, url: str, max_paragraphs: int = 12) -> List[Dict[str, Any]]:
        """Scrapes arbitrary website paragraphs and classifies baseline affect."""
        paragraphs = RealWorldWebFeeder.scrape_website_texts(url, max_paragraphs=max_paragraphs)
        for p in paragraphs:
            emo_idx = EMOTION_LABEL_MAP.get(p["label"], 4)
            p["emotion_idx"] = emo_idx
            p["emotion"] = EMOTION_NAMES[emo_idx]
        with self._lock:
            self.scraped_url_samples.extend(paragraphs)
        return paragraphs

    def stream_online_dataset(self, source_type: str, path: str, subset: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        """Streams samples from Hugging Face, Kaggle, or web URLs in memory without disk storage."""
        engine = StreamingDatasetEngine.get_instance()
        new_samples = engine.fetch_samples_streaming(source_type=source_type, path=path, subset=subset, limit=limit)
        with self._lock:
            self.streaming_samples.extend(new_samples)
            # Cap streaming buffer in RAM to 2000 samples to keep memory ultra-lean
            if len(self.streaming_samples) > 2000:
                self.streaming_samples = self.streaming_samples[-2000:]
        return new_samples

    def clear_streaming_buffer(self):
        """Clears in-memory streamed dataset samples."""
        with self._lock:
            self.streaming_samples.clear()

    def get_statistics(self) -> Dict[str, Any]:
        """Returns comprehensive breakdown of all available real-world dataset samples."""
        with self._lock:
            incidents_count = sum(len(inc["events"]) for inc in REAL_INCIDENT_TIMELINES)
            interactions_count = len(REAL_INTERACTION_CORPUS)
            hn_count = len(self.cached_hn_samples)
            scraped_count = len(self.scraped_url_samples)
            streaming_count = len(self.streaming_samples)
            custom_count = len(self.custom_samples)
            feedback_count = len(self.feedback_samples)

        all_samples = self.get_combined_dataset()
        emotion_counts = {emo: 0 for emo in EMOTION_NAMES}
        for s in all_samples:
            emo = s.get("emotion") or s.get("label")
            if emo in emotion_counts:
                emotion_counts[emo] += 1

        return {
            "total_real_world_samples": len(all_samples),
            "sources": {
                "incident_timelines": incidents_count,
                "technical_interactions": interactions_count,
                "live_hacker_news": hn_count,
                "scraped_web_paragraphs": scraped_count,
                "online_streaming": streaming_count,
                "custom_user_samples": custom_count,
                "active_feedback_samples": feedback_count
            },
            "emotion_distribution": emotion_counts,
            "incidents_catalog": [
                {"id": inc["id"], "name": inc["name"], "category": inc["category"], "events_count": len(inc["events"])}
                for inc in REAL_INCIDENT_TIMELINES
            ]
        }

    def get_combined_dataset(self, sources_filter: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Gathers all real-world dataset samples matching source filter.
        Sources: ['incidents', 'interactions', 'hacker_news', 'scraped_web', 'online_streaming', 'custom', 'feedback']
        """
        combined = []
        if sources_filter is None:
            sources_filter = ['incidents', 'interactions', 'hacker_news', 'scraped_web', 'online_streaming', 'custom', 'feedback']

        if 'incidents' in sources_filter:
            for inc in REAL_INCIDENT_TIMELINES:
                for ev in inc["events"]:
                    emo = ev.get("emotion", "CRISIS_PANIC" if ev["severity"] > 0.6 else "CALM_EQUILIBRIUM")
                    emo_idx = EMOTION_LABEL_MAP.get(emo, 4)
                    combined.append({
                        "text": f"[{inc['name']}] {ev['text']}",
                        "emotion": EMOTION_NAMES[emo_idx],
                        "emotion_idx": emo_idx,
                        "threat": ev["severity"],
                        "reward": max(0.0, ev["sentiment"]) if ev["sentiment"] > 0 else 0.0,
                        "source": f"Incident: {inc['name']}"
                    })

        if 'interactions' in sources_filter:
            for item in REAL_INTERACTION_CORPUS:
                emo_idx = EMOTION_LABEL_MAP.get(item["label"], 4)
                combined.append({
                    "text": item["text"],
                    "emotion": EMOTION_NAMES[emo_idx],
                    "emotion_idx": emo_idx,
                    "threat": item["threat"],
                    "reward": item["reward"],
                    "source": "Curated Engineering Corpus"
                })

        with self._lock:
            hn_snap = list(self.cached_hn_samples)
            scraped_snap = list(self.scraped_url_samples)
            streaming_snap = list(self.streaming_samples)
            custom_snap = list(self.custom_samples)
            feedback_snap = list(self.feedback_samples)

        if 'hacker_news' in sources_filter:
            for item in hn_snap:
                emo_idx = item.get("emotion_idx", 4)
                combined.append({
                    "text": item["text"],
                    "emotion": EMOTION_NAMES[emo_idx],
                    "emotion_idx": emo_idx,
                    "threat": item.get("threat", 0.1),
                    "reward": item.get("reward", 0.3),
                    "source": "Live Hacker News API"
                })

        if 'scraped_web' in sources_filter:
            for item in scraped_snap:
                emo_idx = item.get("emotion_idx", 4)
                combined.append({
                    "text": item["text"],
                    "emotion": EMOTION_NAMES[emo_idx],
                    "emotion_idx": emo_idx,
                    "threat": item.get("threat", 0.1),
                    "reward": item.get("reward", 0.3),
                    "source": f"Scraped: {item.get('source', 'Web')}"
                })

        if 'online_streaming' in sources_filter or 'streaming_online' in sources_filter:
            for item in streaming_snap:
                emo_idx = item.get("emotion_idx", 4)
                combined.append({
                    "text": item["text"],
                    "emotion": EMOTION_NAMES[emo_idx],
                    "emotion_idx": emo_idx,
                    "threat": item.get("threat", 0.1),
                    "reward": item.get("reward", 0.4),
                    "source": item.get("source", "Online Streaming")
                })

        if 'custom' in sources_filter:
            for item in custom_snap:
                emo_idx = item.get("emotion_idx", 4)
                combined.append({
                    "text": item["text"],
                    "emotion": EMOTION_NAMES[emo_idx],
                    "emotion_idx": emo_idx,
                    "threat": item.get("threat", 0.1),
                    "reward": item.get("reward", 0.3),
                    "source": item.get("source", "Custom User Sample")
                })

        if 'feedback' in sources_filter:
            for item in feedback_snap:
                emo_idx = item.get("emotion_idx", 4)
                combined.append({
                    "text": item["text"],
                    "emotion": EMOTION_NAMES[emo_idx],
                    "emotion_idx": emo_idx,
                    "threat": item.get("threat", 0.1),
                    "reward": item.get("reward", 0.3),
                    "source": "User Feedback"
                })

        return combined

    def get_batch(self, batch_size: int = 16, sources_filter: Optional[List[str]] = None, include_procedural: bool = True) -> List[Dict[str, Any]]:
        """
        Generates a balanced batch blending real-world dataset samples with
        dynamic procedural variations for optimal neural regularization.
        """
        real_pool = self.get_combined_dataset(sources_filter)
        batch = []

        # If real samples are available and requested
        if real_pool and len(real_pool) > 0:
            num_real = batch_size if not include_procedural else max(batch_size // 2, 4)
            sampled_real = random.choices(real_pool, k=min(num_real, batch_size))
            batch.extend(sampled_real)

        # Fill remaining batch slots with non-preset procedural generation
        remaining = batch_size - len(batch)
        if remaining > 0 and include_procedural:
            proc_batch = DynamicAffectiveDatasetEngine.get_dynamic_batch(batch_size=remaining, include_web=False)
            batch.extend(proc_batch)

        random.shuffle(batch)
        return batch
