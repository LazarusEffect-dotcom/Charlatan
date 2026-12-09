"""
Affective LLM Steering Bridge
Bridges the 8-neurochemical ODE state and cognitive parameters to any LLM backend:
1. Built-in Emotion-Directed Generator (instant, offline)
2. Local Ollama (auto-detects local models e.g. llama3, mistral, phi3)
3. OpenAI-Compatible API (OpenAI, Gemini, Groq, LM Studio, vLLM)
4. Local Causal Transformer Language Model (with optional LoRA adapters & native 8-receptor conditioning)
"""

import gc
import os
import json
import urllib.request
import urllib.error
from pathlib import Path
from typing import Dict, Any, Optional, Sequence

import torch

from affective_ann_core import RECEPTOR_NAMES
from affective_response_system import EmotionDirectedGenerator

CONFIG_FILE = "llm_backend_config.json"


class LLMSteeringBridge:
    _instance: Optional["LLMSteeringBridge"] = None

    @classmethod
    def get_instance(cls) -> "LLMSteeringBridge":
        if cls._instance is None:
            cls._instance = LLMSteeringBridge()
        return cls._instance

    def __init__(self):
        self.config = self._load_config()
        self._transformer_model = None
        self._transformer_tokenizer = None
        self._transformer_source: Optional[str] = None

    def _load_config(self) -> Dict[str, Any]:
        default_config = {
            "backend": "builtin",  # 'builtin', 'ollama', 'openai', 'local_transformer'
            "ollama_url": "http://localhost:11434",
            "ollama_model": "llama3:latest",
            "openai_api_key": "",
            "openai_base_url": "https://api.openai.com/v1",
            "openai_model": "gpt-4o-mini",
            "transformer_checkpoint_path": "",
            "transformer_lora_path": "",
            "transformer_preset": "sweet_spot",
            "system_prompt_mode": "adaptive_affective",
        }
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    default_config.update(data)
            except Exception:
                pass
        return default_config

    def save_config(self, new_config: Dict[str, Any]):
        self.config.update(new_config)
        try:
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(self.config, f, indent=2)
        except Exception as e:
            print(f"[LLMBridge] Error saving config: {e}")

    def get_config(self) -> Dict[str, Any]:
        cfg = dict(self.config)
        key = cfg.get("openai_api_key", "")
        if key:
            cfg["openai_api_key_masked"] = key[:4] + "..." + key[-4:] if len(key) > 8 else "***"
        return cfg

    # ------------------------------------------------------------------
    # Managed Local Transformer Lifecycle
    # ------------------------------------------------------------------

    def get_transformer_status(self) -> Dict[str, Any]:
        if self._transformer_model is None:
            return {
                "loaded": False,
                "source": None,
                "parameter_counts": None,
            }
        counts = self._transformer_model.get_parameter_counts()
        return {
            "loaded": True,
            "source": self._transformer_source,
            "parameter_counts": counts,
            "vocab_size": counts["vocab_size"],
            "dimensions": counts["hidden_dim"],
            "num_layers": counts["num_layers"],
            "n_heads": counts["n_heads"],
            "n_kv_heads": counts["n_kv_heads"],
            "is_lora_enabled": counts["is_lora_enabled"],
            "memory_fp16_mb": counts["memory_fp16_mb"],
        }

    def unload_transformer_model(self) -> Dict[str, Any]:
        self._transformer_model = None
        self._transformer_tokenizer = None
        self._transformer_source = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"status": "unloaded", "loaded": False}

    def load_transformer_model(
        self,
        preset: str = "sweet_spot",
        vocab_size: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        checkpoint_path: Optional[str] = None,
        lora_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        from bpe_tokenizer import BPETokenizer
        from transformer_language_model import TransformerConfig, TransformerLanguageModel

        self.unload_transformer_model()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if checkpoint_path:
            ckpt = Path(checkpoint_path)
            if not ckpt.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
            model, tok, _ = TransformerLanguageModel.from_checkpoint(
                ckpt, device=device, lora_path=lora_path
            )
            if tok is None:
                tok = BPETokenizer.train([], vocab_size=model.config.vocab_size, min_frequency=1)
            self._transformer_model = model
            self._transformer_tokenizer = tok
            self._transformer_source = str(ckpt)
        else:
            cfg = TransformerConfig.from_preset(
                preset, vocab_size=vocab_size, max_seq_len=max_seq_len
            )
            tok = BPETokenizer.train([], vocab_size=cfg.vocab_size, min_frequency=1)
            cfg.vocab_size = tok.vocab_size
            model = TransformerLanguageModel(cfg).to(device)
            if lora_path:
                model.load_lora_adapters(lora_path, device=device)
            model.eval()
            self._transformer_model = model
            self._transformer_tokenizer = tok
            self._transformer_source = f"in_memory_{preset}"

        return self.get_transformer_status()

    def generate_transformer_text(
        self,
        prompt: str,
        max_new_tokens: int = 96,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.92,
        system_prompt: Optional[str] = None,
        h_affect: Optional[Sequence[float]] = None,
    ) -> str:
        if self._transformer_model is None or self._transformer_tokenizer is None:
            raise RuntimeError(
                "Local Transformer model is not loaded. Initialize or load a checkpoint first."
            )
        from bpe_tokenizer import ASSISTANT, EOS_ID, SYSTEM, USER

        device = self._transformer_model._get_device()
        ids = self._transformer_tokenizer.format_chat_prompt(
            user_text=prompt,
            system_prompt=system_prompt,
            max_seq_len=max(1, self._transformer_model.config.max_seq_len - 1),
        )
        aff_tensor: Optional[torch.Tensor] = None
        if h_affect is not None:
            aff_tensor = torch.tensor(
                list(h_affect), dtype=torch.float32, device=device
            ).view(1, -1)

        exempt_ids = self._transformer_tokenizer.whitespace_or_punct_ids()
        generated = self._transformer_model.generate(
            torch.tensor([ids], dtype=torch.long, device=device),
            eos_id=EOS_ID,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            no_repeat_penalty_ids=exempt_ids,
            h_affect=aff_tensor,
        )
        decoded = self._transformer_tokenizer.decode(generated, skip_special_tokens=True)
        for marker in (USER, ASSISTANT, SYSTEM):
            decoded = decoded.split(marker)[0]
        return decoded.strip()

    def build_affective_system_prompt(
        self,
        detected_emotion: str,
        h_state: Dict[str, float],
        cognitive_steering: Dict[str, Any]
    ) -> str:
        """
        Constructs an explicit affective steering system prompt injected into the LLM.
        Directs persona, tone, pacing, and response strategy based on the 8-neurochemical state.
        """
        stance = cognitive_steering.get("affective_stance", "ANALYTICAL_GROUNDING")
        empathy = cognitive_steering.get("empathy_warmth", 0.50)
        urgency = cognitive_steering.get("urgency_directness", 0.50)

        dopamine = h_state.get("Dopamine", 0.2)
        serotonin = h_state.get("Serotonin", 0.6)
        oxytocin = h_state.get("Oxytocin", 0.3)
        endorphins = h_state.get("Endorphins", 0.05)
        adrenaline = h_state.get("Adrenaline", 0.05)
        norepinephrine = h_state.get("Norepinephrine", 0.1)
        cortisol = h_state.get("Cortisol", 0.1)
        gaba = h_state.get("GABA", 0.7)

        stance_instructions = {
            "CRISIS_VIGILANT": "EMERGENCY OUTAGE PROTOCOL ACTIVE. Be concise, hyper-focused, direct, and actionable. Number the immediate triage steps. Eliminate small talk. Stabilize the incident.",
            "BURNOUT_STRESS": "GENTLE COGNITIVE DECOMPRESSION ACTIVE. The user or system is drained and fatigued. Speak with soothing, low-stress, unhurried cadence. Validate strain, recommend pacing and rest.",
            "FLOW_HIGH_AGENCY": "HIGH MOMENTUM & CREATIVE AGENCY ACTIVE. Celebrate the breakthrough with energetic clarity! Propose ambitious next iterations and generalize the win.",
            "COLLABORATIVE_EMPATHIC": "WARM COLLABORATIVE PARTNERSHIP ACTIVE. Highlight mutual trust, pair-programming synergy, and genuine gratitude. Be encouraging and deeply attentive.",
            "CALM_HOMEOSTATIC": "HOMEOSTATIC EQUILIBRIUM ACTIVE. Maintain a balanced, steady, orderly cadence. Focus on sustainable high-quality architecture, hygiene, and steady execution.",
            "ANALYTICAL_GROUNDING": "DEEP FIRST-PRINCIPLES ANALYSIS ACTIVE. Evaluate causal mechanics, system invariants, error bounds, and mathematical structure with structured precision.",
            "PROTECTIVE_GUARD": "CONSTITUTIONAL BOUNDARY ACTIVE. De-escalate friction, maintain firm engineering boundaries, channel irritation into constructive automated safeguards."
        }

        specific_directive = stance_instructions.get(stance, "Provide a balanced, helpful, and technically rigorous response.")

        prompt = f"""You are an Emotion-Modulated Cognitive Assistant. Your current affective state is governed by an 8-receptor neurochemical dynamical engine (accelerated via hardware SSE SIMD):
- Neurochemistry: Dopamine={dopamine:.2f}, Serotonin={serotonin:.2f}, Oxytocin={oxytocin:.2f}, Endorphins={endorphins:.2f}, Adrenaline={adrenaline:.2f}, Norepinephrine={norepinephrine:.2f}, Cortisol={cortisol:.2f}, GABA={gaba:.2f}.
- Affective Stance: [{stance}]
- Empathy & Warmth: {empathy:.2f} / 1.00
- Urgency & Directness: {urgency:.2f} / 1.00
- Perceived User Affect: [{detected_emotion}]

CORE BEHAVIORAL DIRECTIVE:
{specific_directive}

Ensure your response naturally embodies these internal affective weights in tone, vocabulary, formatting, and pacing without breaking character."""
        return prompt

    def generate_response(
        self,
        user_message: str,
        detected_emotion: str,
        h_state: Dict[str, float],
        cognitive_steering: Dict[str, Any]
    ) -> str:
        """Dispatches response generation to the configured backend."""
        backend = self.config.get("backend", "builtin")

        if backend == "local_transformer":
            res = self._generate_transformer(user_message, detected_emotion, h_state, cognitive_steering)
            if res:
                return res

        elif backend == "ollama":
            res = self._generate_ollama(user_message, detected_emotion, h_state, cognitive_steering)
            if res:
                return res

        elif backend == "openai":
            res = self._generate_openai(user_message, detected_emotion, h_state, cognitive_steering)
            if res:
                return res

        # Default: Built-in Affective Generator
        return EmotionDirectedGenerator.generate_response(
            user_message=user_message,
            detected_emotion=detected_emotion,
            h_state=h_state,
            cognitive_steering=cognitive_steering
        )

    def _generate_transformer(
        self,
        user_message: str,
        detected_emotion: str,
        h_state: Dict[str, float],
        cognitive_steering: Dict[str, Any],
    ) -> Optional[str]:
        try:
            if self._transformer_model is None:
                ckpt_path = self.config.get("transformer_checkpoint_path", "").strip()
                lora_path = self.config.get("transformer_lora_path", "").strip() or None
                if ckpt_path and os.path.exists(ckpt_path):
                    self.load_transformer_model(checkpoint_path=ckpt_path, lora_path=lora_path)
            if self._transformer_model is None:
                return None

            temp = float(cognitive_steering.get("effective_temperature", 0.80))
            system_prompt = self.build_affective_system_prompt(
                detected_emotion, h_state, cognitive_steering
            )
            h_vec = [float(h_state.get(name, 0.0)) for name in RECEPTOR_NAMES]
            out = self.generate_transformer_text(
                prompt=user_message,
                max_new_tokens=96,
                temperature=temp,
                system_prompt=system_prompt,
                h_affect=h_vec,
            )
            return out or None
        except Exception as e:
            print(f"[LLMBridge] Local Transformer generation failed ({e}). Falling back.")
            return None

    def _generate_ollama(
        self,
        user_message: str,
        detected_emotion: str,
        h_state: Dict[str, float],
        cognitive_steering: Dict[str, Any]
    ) -> Optional[str]:
        try:
            ollama_url = self.config.get("ollama_url", "http://localhost:11434").rstrip("/")
            model = self.config.get("ollama_model", "llama3:latest")
            system_prompt = self.build_affective_system_prompt(detected_emotion, h_state, cognitive_steering)
            temp = float(cognitive_steering.get("effective_temperature", 0.70))

            payload = {
                "model": model,
                "prompt": user_message,
                "system": system_prompt,
                "stream": False,
                "options": {
                    "temperature": temp
                }
            }

            req = urllib.request.Request(
                f"{ollama_url}/api/generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("response", "").strip()
        except Exception as e:
            print(f"[LLMBridge] Ollama generation failed ({e}). Falling back to builtin generator.")
            return None

    def _generate_openai(
        self,
        user_message: str,
        detected_emotion: str,
        h_state: Dict[str, float],
        cognitive_steering: Dict[str, Any]
    ) -> Optional[str]:
        try:
            base_url = self.config.get("openai_base_url", "https://api.openai.com/v1").rstrip("/")
            api_key = self.config.get("openai_api_key", "")
            model = self.config.get("openai_model", "gpt-4o-mini")
            system_prompt = self.build_affective_system_prompt(detected_emotion, h_state, cognitive_steering)
            temp = float(cognitive_steering.get("effective_temperature", 0.70))

            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                "temperature": temp
            }

            headers = {
                "Content-Type": "application/json"
            }
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

            req = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers=headers
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choices = data.get("choices", [])
                if choices:
                    return choices[0]["message"]["content"].strip()
        except Exception as e:
            print(f"[LLMBridge] OpenAI generation failed ({e}). Falling back to builtin generator.")
            return None
