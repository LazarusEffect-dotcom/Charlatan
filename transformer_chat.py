"""Conversation wrapper integrating Core Transformer, MemoryEngine, BehaviourEngine, and FeedbackEngine."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch

from behaviour_engine import BehaviourEngine
from bpe_tokenizer import ASSISTANT, EOS_ID, SPECIAL_TOKENS, SYSTEM, USER
from feedback_engine import FeedbackEngine
from memory_engine import MemoryEngine
from transformer_language_model import TransformerLanguageModel


class TransformerConversationEngine:
    """Stateful multi-turn conversation engine wired to the 4-component architecture."""

    def __init__(
        self,
        checkpoint: str | Path,
        memory_db: str = "data/agi_transformer_memory.sqlite3",
        user_key: str = "local_user",
        max_context_turns: int = 4,
        lora_path: Optional[str | Path] = None,
        feedback_db: str = "data/agi_transformer_feedback.sqlite3",
        enable_affect: bool = True,
    ) -> None:
        path = Path(checkpoint)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.tokenizer, ck = TransformerLanguageModel.from_checkpoint(
            path, device=self.device, lora_path=lora_path
        )
        if self.tokenizer is None:
            tok_name = ck.get("tokenizer_file") or "tokenizer.json"
            raise FileNotFoundError(
                f"Matching tokenizer not found next to checkpoint: {path.parent / tok_name}"
            )
        self.config = self.model.config
        self.model.eval()

        self.memory = MemoryEngine(memory_db)
        self.behaviour = BehaviourEngine(memory_engine=self.memory) if enable_affect else None
        if self.behaviour is not None and hasattr(self.behaviour.model, "encode_text"):
            self.memory.set_embedder(self.behaviour.model.encode_text)
        self.feedback = FeedbackEngine(feedback_db)
        self.user_key = str(user_key)
        self.max_context_turns = max(1, int(max_context_turns))
        self._no_repeat_ids = self.tokenizer.whitespace_or_punct_ids()

    def _resolve_affect(self, conversation_id: str = "default"):
        if self.behaviour is None:
            return None, None
        tele = self.behaviour.get_affective_telemetry(
            user_key=self.user_key,
            conversation_id=conversation_id,
        )
        return tele.get("last_emotion"), tele.get("h_affect_vector")

    def respond(
        self,
        prompt: str,
        conversation_id: str = "default",
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        h_affect: Optional[Sequence[float]] = None,
        style_override: Optional[str] = None,
    ) -> str:
        prompt = str(prompt).strip()
        if not prompt:
            raise ValueError("Prompt cannot be empty.")

        safety_pre: Optional[Dict[str, Any]] = None
        if self.behaviour is not None:
            safety_pre = self.behaviour.screen_input(
                prompt, user_key=self.user_key, conversation_id=conversation_id
            )
            if not safety_pre["is_safe"]:
                return str(safety_pre["refusal_response"])

        self.memory.extract_and_store_preferences(self.user_key, prompt)
        current_emo, _ = self._resolve_affect(conversation_id)
        memory_context = self.memory.build_memory_context(
            user_key=self.user_key,
            conversation_id=conversation_id,
            query=prompt,
            max_memories=3,
            max_turns=self.max_context_turns * 2,
            current_emotion=current_emo,
        )

        system_prompt: Optional[str] = "You are a helpful, clear, friendly conversational assistant."
        affect_vec = h_affect
        detected_emotion: Optional[str] = None
        h_state_dict: Optional[Dict[str, float]] = None
        gen_params: Dict[str, Any] = {}

        if self.behaviour is not None:
            plan = self.behaviour.build_behaviour_plan(
                user_message=prompt,
                memory_context=memory_context,
                style_override=style_override,
                user_key=self.user_key,
                conversation_id=conversation_id,
                pre_screen=safety_pre,
            )
            if plan["blocked"]:
                return str(plan["refusal_response"])
            system_prompt = plan["system_prompt"]
            gen_params = dict(plan.get("generation_params") or {})
            if affect_vec is None:
                affect_vec = plan["h_affect_vector"]
            detected_emotion = plan["affect"]["detected_emotion"]
            h_state_dict = plan["affect"]["h_state"]
        elif memory_context["context_summary"]:
            system_prompt = f"{system_prompt}\n\n{memory_context['context_summary']}"

        eff_max_tokens = int(max_new_tokens if max_new_tokens is not None else gen_params.get("max_new_tokens", 120))
        eff_temp = float(temperature if temperature is not None else gen_params.get("temperature", 0.8))
        eff_top_k = int(top_k if top_k is not None else gen_params.get("top_k", 40))
        eff_top_p = float(top_p if top_p is not None else gen_params.get("top_p", 0.92))

        ids = self.tokenizer.format_chat_prompt(
            user_text=prompt,
            system_prompt=system_prompt,
            history=memory_context["recent_turns"],
            max_seq_len=max(1, self.config.max_seq_len - 1),
        )

        aff_tensor: Optional[torch.Tensor] = None
        if affect_vec is not None:
            aff_tensor = torch.tensor(list(affect_vec), dtype=torch.float32, device=self.device).view(1, -1)

        generated = self.model.generate(
            torch.tensor([ids], dtype=torch.long, device=self.device),
            eos_id=EOS_ID,
            max_new_tokens=eff_max_tokens,
            temperature=eff_temp,
            top_k=eff_top_k,
            top_p=eff_top_p,
            no_repeat_penalty_ids=self._no_repeat_ids,
            h_affect=aff_tensor,
        )
        answer = self.tokenizer.decode(generated, skip_special_tokens=False)
        for marker in (USER, ASSISTANT, SYSTEM, "<eos>"):
            answer = answer.split(marker)[0]
        for sp in SPECIAL_TOKENS:
            answer = answer.replace(sp, "")
        answer = answer.strip()

        if self.behaviour is not None:
            answer, _ = self.behaviour.audit_output(answer)

        self.memory.add_turn(
            conversation_id,
            "user",
            prompt,
            user_key=self.user_key,
            emotion=detected_emotion,
            h_state=h_state_dict,
        )
        if answer:
            self.memory.add_turn(
                conversation_id,
                "assistant",
                answer,
                user_key=self.user_key,
                emotion=detected_emotion,
                h_state=h_state_dict,
            )
        return answer

    def remember(self, content: str, importance: float = 0.7) -> None:
        self.memory.remember(self.user_key, content, importance=importance)

    def set_preference(self, pref_key: str, pref_value: str, category: str = "general") -> Dict[str, Any]:
        return self.memory.set_preference(self.user_key, pref_key, pref_value, category=category)

    def submit_feedback(
        self,
        prompt: str,
        preferred_response: str,
        rating: int = 1,
        conversation_id: str = "default",
    ) -> None:
        emo, h_vec = self._resolve_affect(conversation_id)
        self.feedback.record_rating(
            prompt=prompt,
            response=preferred_response,
            rating=rating,
            is_positive=rating > 0 if rating != 0 else None,
            user_key=self.user_key,
            detected_emotion=emo,
            h_state=h_vec,
        )

    def record_preference_pair(
        self,
        prompt: str,
        preferred_response: str,
        rejected_response: str,
        rating: int = 1,
        conversation_id: str = "default",
    ) -> Dict[str, Any]:
        emo, h_vec = self._resolve_affect(conversation_id)
        return self.feedback.record_preference_pair(
            prompt=prompt,
            preferred_response=preferred_response,
            rejected_response=rejected_response,
            rating=rating,
            user_key=self.user_key,
            detected_emotion=emo,
            h_state=h_vec,
        )

    def clear_conversation(self, conversation_id: str) -> str:
        self.memory.clear_conversation(conversation_id, user_key=self.user_key)
        return str(conversation_id)
