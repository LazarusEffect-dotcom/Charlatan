"""Unified 4-Component AI Architecture Orchestrator.

Wires together:
1. Core Transformer (`TransformerLanguageModel` + `BPETokenizer`)
2. Memory Engine (`MemoryEngine`)
3. Behaviour Engine (`BehaviourEngine` with integrated Affection & Emotions + Safety)
4. Feedback Engine (`FeedbackEngine`)
"""
from __future__ import annotations

import threading
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from affective_response_system import EmotionDirectedGenerator
from behaviour_engine import BehaviourEngine
from bpe_tokenizer import ASSISTANT, EOS_ID, SPECIAL_TOKENS, SYSTEM, USER, BPETokenizer
from feedback_engine import FeedbackEngine
from memory_engine import MemoryEngine
from transformer_language_model import TransformerLanguageModel


class _SessionLock:
    """Weak-referenceable lock wrapper for bounded per-session serialization."""

    __slots__ = ("lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.Lock()


class UnifiedAISystem:
    """End-to-end 4-component conversational AI architecture."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        lora_path: Optional[str | Path] = None,
        memory_db: str | Path = "data/memory_engine.sqlite3",
        feedback_db: str | Path = "data/feedback_engine.sqlite3",
        state_file: str = "live_emotional_state.json",
        affective_model: Optional[Any] = None,
        default_style: str = "balanced",
        llm_bridge: Optional[Any] = None,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.core_transformer: Optional[TransformerLanguageModel] = None
        self.tokenizer: Optional[BPETokenizer] = None
        self._no_repeat_ids = set()
        self.llm_bridge = llm_bridge
        self._session_locks_guard = threading.Lock()
        self._session_locks: weakref.WeakValueDictionary[Tuple[str, str], _SessionLock] = (
            weakref.WeakValueDictionary()
        )

        self.memory_engine = MemoryEngine(memory_db)
        self.behaviour_engine = BehaviourEngine(
            affective_model=affective_model,
            state_file=state_file,
            default_style=default_style,
            memory_engine=self.memory_engine,
        )
        # Wire dense semantic embeddings from AffectiveANNModel into MemoryEngine
        if hasattr(self.behaviour_engine.model, "encode_text"):
            self.memory_engine.set_embedder(self.behaviour_engine.model.encode_text)
        self.feedback_engine = FeedbackEngine(feedback_db)

        if checkpoint_path is not None:
            self.load_core_transformer(checkpoint_path, lora_path=lora_path)

    def load_core_transformer(
        self,
        checkpoint_path: str | Path,
        lora_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        ckpt = Path(checkpoint_path)
        model, tok, ck = TransformerLanguageModel.from_checkpoint(
            ckpt, device=self.device, lora_path=lora_path
        )
        if tok is None:
            tok_name = ck.get("tokenizer_file") or "tokenizer.json"
            raise FileNotFoundError(
                f"Matching tokenizer not found next to checkpoint: {ckpt.parent / tok_name}"
            )
        self.attach_core_transformer(model, tok)
        return self.core_transformer.get_parameter_counts()

    def attach_core_transformer(
        self, model: TransformerLanguageModel, tokenizer: BPETokenizer
    ) -> None:
        self.core_transformer = model.to(self.device)
        self.core_transformer.eval()
        self.tokenizer = tokenizer
        self._no_repeat_ids = tokenizer.whitespace_or_punct_ids()

    def _get_session_lock(self, user_key: str, conversation_id: str) -> _SessionLock:
        uk = str(user_key or "local_user").strip() or "local_user"
        cid = str(conversation_id or "default").strip() or "default"
        key = (uk, cid)
        with self._session_locks_guard:
            sl = self._session_locks.get(key)
            if sl is None:
                sl = _SessionLock()
                self._session_locks[key] = sl
            return sl

    def chat(
        self,
        user_message: str,
        conversation_id: str = "default",
        user_key: str = "local_user",
        style_override: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> Dict[str, Any]:
        msg = str(user_message or "").strip()
        if not msg:
            raise ValueError("user_message cannot be empty")

        session_lock_holder = self._get_session_lock(user_key, conversation_id)
        with session_lock_holder.lock:
            # Component 3 (pre-screen FIRST): block unsafe input BEFORE mutating user_preferences
            safety_pre = self.behaviour_engine.screen_input(
                msg, user_key=user_key, conversation_id=conversation_id
            )
            if not safety_pre["is_safe"]:
                plan = self.behaviour_engine.build_behaviour_plan(
                    user_message=msg,
                    memory_context=None,
                    style_override=style_override,
                    user_key=user_key,
                    conversation_id=conversation_id,
                    pre_screen=safety_pre,
                )
                return {
                    "blocked": True,
                    "step": int(plan.get("step", self.behaviour_engine.step_count)),
                    "user_message": msg,
                    "response_text": plan["refusal_response"],
                    "detected_emotion": plan["affect"]["detected_emotion"],
                    "confidence": plan["affect"]["confidence"],
                    "h_state": plan["affect"]["h_state"],
                    "h_affect_vector": plan["h_affect_vector"],
                    "trajectory_velocity": plan["affect"].get("trajectory_velocity", {}),
                    "dominant_shift": plan["affect"].get(
                        "dominant_shift", "Constitutional Boundary Defense Active"
                    ),
                    "cognitive_steering": plan["affect"]["cognitive_steering"],
                    "active_style": plan["active_style"],
                    "safety_audit": plan["safety_audit"],
                    "memory_used": {"preferences": {}, "memories": []},
                    "extracted_preferences": [],
                    "source_engine": "behaviour_safety_guard",
                }

            # Component 2: Extract preferences & build memory context using session emotion
            session_affect = self.memory_engine.get_session_affect(user_key, conversation_id)
            session_emo = (
                session_affect["last_emotion"]
                if session_affect is not None
                else self.behaviour_engine.last_emotion
            )
            extracted_prefs = self.memory_engine.extract_and_store_preferences(user_key, msg)
            memory_context = self.memory_engine.build_memory_context(
                user_key=user_key,
                conversation_id=conversation_id,
                query=msg,
                max_memories=4,
                max_turns=8,
                current_emotion=session_emo,
            )

            # Component 3: Per-session Affective evaluation + Behaviour plan (reusing pre_screen)
            plan = self.behaviour_engine.build_behaviour_plan(
                user_message=msg,
                memory_context=memory_context,
                style_override=style_override,
                user_key=user_key,
                conversation_id=conversation_id,
                pre_screen=safety_pre,
            )

            affect = plan["affect"]
            gen_params = plan["generation_params"]
            temp = float(temperature if temperature is not None else gen_params["temperature"])
            tk = int(top_k if top_k is not None else gen_params["top_k"])
            tp = float(top_p if top_p is not None else gen_params["top_p"])
            max_tok = int(max_new_tokens if max_new_tokens is not None else gen_params["max_new_tokens"])
            resolved_gen_params = {
                "temperature": temp,
                "top_k": tk,
                "top_p": tp,
                "max_new_tokens": max_tok,
            }

            # Component 1: Core Transformer generation (or configured LLM bridge with full history)
            if self.core_transformer is not None and self.tokenizer is not None:
                ids = self.tokenizer.format_chat_prompt(
                    user_text=msg,
                    system_prompt=plan["system_prompt"],
                    history=memory_context["recent_turns"],
                    max_seq_len=max(1, self.core_transformer.config.max_seq_len - 1),
                )
                h_tensor = torch.tensor(
                    plan["h_affect_vector"], dtype=torch.float32, device=self.device
                ).view(1, 8)
                gen_ids = self.core_transformer.generate(
                    torch.tensor([ids], dtype=torch.long, device=self.device),
                    eos_id=EOS_ID,
                    max_new_tokens=max_tok,
                    temperature=temp,
                    top_k=tk,
                    top_p=tp,
                    no_repeat_penalty_ids=self._no_repeat_ids,
                    h_affect=h_tensor,
                )
                raw_decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
                for marker in (USER, ASSISTANT, SYSTEM, "<eos>"):
                    raw_decoded = raw_decoded.split(marker)[0]
                for sp in SPECIAL_TOKENS:
                    raw_decoded = raw_decoded.replace(sp, "")
                candidate_text = raw_decoded.strip()
                source_engine = "core_transformer"
                if not candidate_text:
                    candidate_text = EmotionDirectedGenerator.generate_response(
                        user_message=msg,
                        detected_emotion=affect["detected_emotion"],
                        h_state=affect["h_state"],
                        cognitive_steering=affect["cognitive_steering"],
                    )
                    source_engine = "affective_builtin_fallback"
            elif (
                self.llm_bridge is not None
                and self.llm_bridge.config.get("backend", "builtin") != "builtin"
            ):
                backend = str(self.llm_bridge.config.get("backend", "builtin"))
                try:
                    candidate_text = self.llm_bridge.generate_response(
                        user_message=msg,
                        detected_emotion=affect["detected_emotion"],
                        h_state=affect["h_state"],
                        cognitive_steering=affect["cognitive_steering"],
                        history=memory_context["recent_turns"],
                        system_prompt_override=plan["system_prompt"],
                        generation_params=resolved_gen_params,
                        allow_fallback=False,
                    )
                except Exception:
                    candidate_text = ""
                if str(candidate_text or "").strip():
                    source_engine = f"llm_bridge:{backend}"
                else:
                    candidate_text = EmotionDirectedGenerator.generate_response(
                        user_message=msg,
                        detected_emotion=affect["detected_emotion"],
                        h_state=affect["h_state"],
                        cognitive_steering=affect["cognitive_steering"],
                    )
                    source_engine = "affective_builtin_fallback"
            else:
                candidate_text = EmotionDirectedGenerator.generate_response(
                    user_message=msg,
                    detected_emotion=affect["detected_emotion"],
                    h_state=affect["h_state"],
                    cognitive_steering=affect["cognitive_steering"],
                )
                source_engine = "affective_builtin_fallback"

            # Post-generation safety audit
            final_text, was_sanitized = self.behaviour_engine.audit_output(candidate_text)
            safety_audit = dict(plan["safety_audit"])
            safety_audit["sanitized"] = was_sanitized

            # Component 2: Persist conversation turns with affective metadata
            self.memory_engine.add_turn(
                conversation_id,
                "user",
                msg,
                user_key=user_key,
                emotion=affect["detected_emotion"],
                h_state=affect["h_state"],
            )
            self.memory_engine.add_turn(
                conversation_id,
                "assistant",
                final_text,
                user_key=user_key,
                emotion=affect["detected_emotion"],
                h_state=affect["h_state"],
            )

            return {
                "blocked": False,
                "step": int(plan.get("step", self.behaviour_engine.step_count)),
                "user_message": msg,
                "response_text": final_text,
                "detected_emotion": affect["detected_emotion"],
                "confidence": affect["confidence"],
                "emotion_probabilities": affect["emotion_probabilities"],
                "effective_drives": affect["effective_drives"],
                "h_state": affect["h_state"],
                "h_affect_vector": plan["h_affect_vector"],
                "trajectory_velocity": affect["trajectory_velocity"],
                "dominant_shift": affect["dominant_shift"],
                "cognitive_steering": affect["cognitive_steering"],
                "active_style": plan["active_style"],
                "generation_params": resolved_gen_params,
                "safety_audit": safety_audit,
                "memory_used": {
                    "preferences": memory_context["preferences"],
                    "memories": memory_context["memories"],
                    "recent_turns_count": len(memory_context["recent_turns"]),
                },
                "extracted_preferences": extracted_prefs,
                "source_engine": source_engine,
            }

    # ------------------------------------------------------------------
    # Convenience Wrappers Across Components
    # ------------------------------------------------------------------

    def _resolve_session_affect(
        self, user_key: str, conversation_id: str = "default"
    ) -> tuple[str, List[float]]:
        try:
            sess = self.memory_engine.get_session_affect(user_key, conversation_id)
            if sess is not None:
                return str(sess["last_emotion"]), list(sess["h_state"])
        except Exception:
            pass
        return "CALM_EQUILIBRIUM", self.behaviour_engine.h_baseline.tolist()

    def remember(
        self,
        content: str,
        user_key: str = "local_user",
        category: str = "fact",
        importance: float = 0.7,
        conversation_id: str = "default",
    ) -> int:
        sess_emo, _ = self._resolve_session_affect(user_key, conversation_id)
        return self.memory_engine.remember(
            user_key=user_key,
            content=content,
            category=category,
            importance=importance,
            emotion=sess_emo,
        )

    def set_preference(
        self,
        pref_key: str,
        pref_value: str,
        user_key: str = "local_user",
        category: str = "general",
    ) -> Dict[str, Any]:
        return self.memory_engine.set_preference(
            user_key=user_key, pref_key=pref_key, pref_value=pref_value, category=category
        )

    def record_feedback(
        self,
        prompt: str,
        response: str,
        rating: int = 1,
        is_positive: Optional[bool] = None,
        conversation_id: str = "default",
        user_key: str = "local_user",
        detected_emotion: Optional[str] = None,
        corrected_emotion: Optional[str] = None,
        h_state: Optional[Sequence[float] | Dict[str, float]] = None,
        status: str = "pending",
    ) -> Dict[str, Any]:
        sess_emo: Optional[str] = None
        sess_h: Optional[List[float]] = None
        if detected_emotion is None or h_state is None:
            sess_emo, sess_h = self._resolve_session_affect(user_key, conversation_id)
        return self.feedback_engine.record_rating(
            prompt=prompt,
            response=response,
            rating=rating,
            is_positive=is_positive,
            conversation_id=conversation_id,
            user_key=user_key,
            detected_emotion=detected_emotion or sess_emo,
            corrected_emotion=corrected_emotion,
            h_state=h_state if h_state is not None else sess_h,
            status=status,
        )

    def record_preference_pair(
        self,
        prompt: str,
        preferred_response: str,
        rejected_response: str,
        rating: int = 1,
        conversation_id: str = "default",
        user_key: str = "local_user",
        status: str = "pending",
    ) -> Dict[str, Any]:
        sess_emo, sess_h = self._resolve_session_affect(user_key, conversation_id)
        return self.feedback_engine.record_preference_pair(
            prompt=prompt,
            preferred_response=preferred_response,
            rejected_response=rejected_response,
            rating=rating,
            conversation_id=conversation_id,
            user_key=user_key,
            detected_emotion=sess_emo,
            h_state=sess_h,
            status=status,
        )

    def export_feedback_for_lora(
        self, output_path: str | Path, approved_only: bool = True
    ) -> int:
        return self.feedback_engine.export_sft_jsonl(output_path, approved_only=approved_only)

    def get_architecture_status(
        self,
        user_key: str = "local_user",
        conversation_id: str = "default",
    ) -> Dict[str, Any]:
        beh_status = self.behaviour_engine.get_status(
            user_key=user_key, conversation_id=conversation_id
        )
        if self.core_transformer is not None:
            core_status = self.core_transformer.get_parameter_counts()
            core_status["loaded"] = True
        elif self.llm_bridge is not None:
            core_status = self.llm_bridge.get_transformer_status()
        else:
            core_status = {"loaded": False}
        return {
            "1_core_transformer": core_status,
            "2_memory_engine": self.memory_engine.get_stats(),
            "3_behaviour_engine": beh_status,
            "4_feedback_engine": self.feedback_engine.get_statistics(),
        }
