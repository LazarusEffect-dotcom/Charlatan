"""Unified 4-Component AI Architecture Orchestrator.

Wires together:
1. Core Transformer (`TransformerLanguageModel` + `BPETokenizer`)
2. Memory Engine (`MemoryEngine`)
3. Behaviour Engine (`BehaviourEngine` with integrated Affection & Emotions + Safety)
4. Feedback Engine (`FeedbackEngine`)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from affective_response_system import EmotionDirectedGenerator
from behaviour_engine import BehaviourEngine
from bpe_tokenizer import ASSISTANT, EOS_ID, SYSTEM, USER, BPETokenizer
from feedback_engine import FeedbackEngine
from memory_engine import MemoryEngine
from transformer_language_model import TransformerLanguageModel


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
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.core_transformer: Optional[TransformerLanguageModel] = None
        self.tokenizer: Optional[BPETokenizer] = None
        self._no_repeat_ids = set()

        self.memory_engine = MemoryEngine(memory_db)
        self.behaviour_engine = BehaviourEngine(
            affective_model=affective_model,
            state_file=state_file,
            default_style=default_style,
        )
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

        # Component 2: Extract preferences & build memory context
        extracted_prefs = self.memory_engine.extract_and_store_preferences(user_key, msg)
        memory_context = self.memory_engine.build_memory_context(
            user_key=user_key,
            conversation_id=conversation_id,
            query=msg,
            max_memories=4,
            max_turns=8,
            current_emotion=self.behaviour_engine.last_emotion,
        )

        # Component 3: Safety screen + Affective evaluation + Behaviour plan
        plan = self.behaviour_engine.build_behaviour_plan(
            user_message=msg,
            memory_context=memory_context,
            style_override=style_override,
        )
        if plan["blocked"]:
            return {
                "blocked": True,
                "user_message": msg,
                "response_text": plan["refusal_response"],
                "detected_emotion": plan["affect"]["detected_emotion"],
                "h_state": plan["affect"]["h_state"],
                "h_affect_vector": plan["h_affect_vector"],
                "cognitive_steering": plan["affect"]["cognitive_steering"],
                "active_style": plan["active_style"],
                "safety_audit": plan["safety_audit"],
                "memory_used": {"preferences": memory_context["preferences"], "memories": []},
                "extracted_preferences": extracted_prefs,
                "source_engine": "behaviour_safety_guard",
            }

        affect = plan["affect"]
        gen_params = plan["generation_params"]
        temp = float(temperature if temperature is not None else gen_params["temperature"])
        tk = int(top_k if top_k is not None else gen_params["top_k"])
        tp = float(top_p if top_p is not None else gen_params["top_p"])
        max_tok = int(max_new_tokens if max_new_tokens is not None else gen_params["max_new_tokens"])

        # Component 1: Core Transformer generation (with 8-receptor h_affect conditioning)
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
            candidate_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            for marker in (USER, ASSISTANT, SYSTEM):
                candidate_text = candidate_text.split(marker)[0].strip()
            source_engine = "core_transformer"
            if not candidate_text:
                candidate_text = EmotionDirectedGenerator.generate_response(
                    user_message=msg,
                    detected_emotion=affect["detected_emotion"],
                    h_state=affect["h_state"],
                    cognitive_steering=affect["cognitive_steering"],
                )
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
            "user_message": msg,
            "response_text": final_text,
            "detected_emotion": affect["detected_emotion"],
            "confidence": affect["confidence"],
            "h_state": affect["h_state"],
            "h_affect_vector": plan["h_affect_vector"],
            "dominant_shift": affect["dominant_shift"],
            "cognitive_steering": affect["cognitive_steering"],
            "active_style": plan["active_style"],
            "generation_params": {
                "temperature": temp,
                "top_k": tk,
                "top_p": tp,
                "max_new_tokens": max_tok,
            },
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

    def remember(
        self,
        content: str,
        user_key: str = "local_user",
        category: str = "fact",
        importance: float = 0.7,
    ) -> int:
        return self.memory_engine.remember(
            user_key=user_key,
            content=content,
            category=category,
            importance=importance,
            emotion=self.behaviour_engine.last_emotion,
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
        return self.feedback_engine.record_rating(
            prompt=prompt,
            response=response,
            rating=rating,
            is_positive=is_positive,
            conversation_id=conversation_id,
            user_key=user_key,
            detected_emotion=detected_emotion or self.behaviour_engine.last_emotion,
            corrected_emotion=corrected_emotion,
            h_state=h_state if h_state is not None else self.behaviour_engine.h.tolist(),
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
        return self.feedback_engine.record_preference_pair(
            prompt=prompt,
            preferred_response=preferred_response,
            rejected_response=rejected_response,
            rating=rating,
            conversation_id=conversation_id,
            user_key=user_key,
            detected_emotion=self.behaviour_engine.last_emotion,
            h_state=self.behaviour_engine.h.tolist(),
            status=status,
        )

    def export_feedback_for_lora(
        self, output_path: str | Path, approved_only: bool = True
    ) -> int:
        return self.feedback_engine.export_sft_jsonl(output_path, approved_only=approved_only)

    def get_architecture_status(self) -> Dict[str, Any]:
        return {
            "1_core_transformer": (
                self.core_transformer.get_parameter_counts()
                if self.core_transformer is not None
                else {"loaded": False}
            ),
            "2_memory_engine": self.memory_engine.get_stats(),
            "3_behaviour_engine": self.behaviour_engine.get_status(),
            "4_feedback_engine": self.feedback_engine.get_statistics(),
        }
