"""
Affective LLM Steering Bridge
Bridges the 8-neurochemical ODE state and cognitive parameters to any LLM backend:
1. Built-in Emotion-Directed Generator (instant, offline)
2. Local Ollama (auto-detects local models e.g. llama3, mistral, phi3)
3. OpenAI-Compatible API (OpenAI, Gemini, Groq, LM Studio, vLLM)
4. Local Causal Transformer Language Model (with optional LoRA adapters & native 8-receptor conditioning)
"""

import gc
import http.client
import ipaddress
import os
import json
import socket
import ssl
import tempfile
import threading
import urllib.parse
import urllib.request
import urllib.error
from pathlib import Path
from typing import Dict, Any, List, Optional, Sequence, Tuple

import torch

from affective_ann_core import RECEPTOR_NAMES
from affective_response_system import EmotionDirectedGenerator

CONFIG_FILE = "llm_backend_config.json"
ALLOWED_BACKENDS = frozenset({"builtin", "ollama", "openai", "local_transformer"})


def _url_origin(url: str) -> Tuple[str, str, int]:
    """Return normalized (scheme, hostname, port) origin tuple for an HTTP(S) URL."""
    parsed = urllib.parse.urlparse(str(url or "").strip())
    scheme = (parsed.scheme or "").strip().lower()
    host = (parsed.hostname or "").strip().lower()
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port is None:
        port = 443 if scheme == "https" else (80 if scheme == "http" else 0)
    return (scheme, host, int(port))


def _resolve_and_validate_llm_endpoint(
    url: str, *, allow_loopback: bool = True, require_resolution: bool = False
) -> Tuple[str, str, List[str]]:
    """Validate an LLM backend URL against SSRF (including IPv4-mapped IPv6) and return (url, host, validated_ips)."""
    raw = str(url or "").strip().rstrip("/")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Only http:// and https:// endpoint URLs are allowed: {raw!r}")
    host = parsed.hostname.strip().lower()
    if host.endswith((".internal",)):
        raise ValueError(f"Blocked internal metadata hostname: {host!r}")

    def _check_ip(raw_ip: ipaddress._BaseAddress) -> None:
        ip_obj = getattr(raw_ip, "ipv4_mapped", None) or raw_ip
        if (
            ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_unspecified
            or ip_obj.is_reserved
        ):
            raise ValueError(f"Blocked unsafe IP address ({raw_ip}) for endpoint host {host!r}")
        # Block CGNAT / Alibaba-style cloud metadata 100.64.0.0/10
        if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in ipaddress.ip_network("100.64.0.0/10"):
            raise ValueError(f"Blocked shared CGNAT/metadata IP ({raw_ip}) for endpoint host {host!r}")
        if not allow_loopback and (ip_obj.is_loopback or ip_obj.is_private):
            raise ValueError(f"Blocked non-public IP ({raw_ip}) for endpoint host {host!r}")

    validated_ips: List[str] = []
    try:
        ip_literal = ipaddress.ip_address(host)
        _check_ip(ip_literal)
        validated_ips.append(str(ip_literal))
    except ValueError as exc:
        if "Blocked " in str(exc):
            raise
        try:
            infos = socket.getaddrinfo(
                host,
                parsed.port or (443 if parsed.scheme == "https" else 80),
                type=socket.SOCK_STREAM,
            )
            if not infos:
                raise ValueError(f"No DNS records found for endpoint host {host!r}")
            seen = set()
            for info in infos:
                ip_str = str(info[4][0])
                _check_ip(ipaddress.ip_address(ip_str))
                if ip_str not in seen:
                    seen.add(ip_str)
                    validated_ips.append(ip_str)
        except socket.gaierror as gai_exc:
            if require_resolution:
                raise ValueError(f"Could not resolve endpoint host {host!r}: {gai_exc}") from gai_exc
            # Allow unresolved custom hostnames at config-save time unless obviously forbidden
            validated_ips = []
    return raw, host, validated_ips


def validate_llm_endpoint_url(url: str, *, allow_loopback: bool = True) -> str:
    """Validate an LLM backend URL against non-HTTP schemes and cloud-metadata/link-local SSRF."""
    clean_url, _, _ = _resolve_and_validate_llm_endpoint(
        url, allow_loopback=allow_loopback, require_resolution=False
    )
    return clean_url


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject all HTTP redirects so Authorization headers and SSRF checks cannot be bypassed."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("HTTP redirects are forbidden for LLM endpoints.")

    def http_error_302(self, req, fp, code, msg, headers):
        if fp is not None:
            try:
                fp.close()
            except Exception:
                pass
        raise ValueError("HTTP redirects are forbidden for LLM endpoints.")

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _connect_pinned_ips(
    targets: Sequence[str], port: int, timeout, source_address
) -> socket.socket:
    """Connect sequentially across pre-validated IPs on OSError without re-resolving DNS."""
    last_err: Optional[OSError] = None
    for ip_addr in targets:
        try:
            return socket.create_connection((ip_addr, port), timeout, source_address)
        except OSError as exc:
            last_err = exc
    if last_err is not None:
        raise last_err
    raise OSError("No validated destination IP addresses available for connection.")


def _normalize_pinned_ips(
    pinned_ips: Any, fallback_host: str
) -> List[str]:
    if isinstance(pinned_ips, str):
        return [pinned_ips] if pinned_ips.strip() else [fallback_host]
    if pinned_ips:
        cleaned = [str(ip).strip() for ip in pinned_ips if str(ip or "").strip()]
        if cleaned:
            return cleaned
    return [fallback_host]


class _PinnedLLMHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection connecting directly to pre-validated IPs to prevent DNS rebinding."""

    def __init__(
        self,
        host,
        port=None,
        timeout=socket._GLOBAL_DEFAULT_TIMEOUT,
        source_address=None,
        pinned_ip=None,
        pinned_ips=None,
    ):
        super().__init__(host, port=port, timeout=timeout, source_address=source_address)
        self._pinned_ips = _normalize_pinned_ips(
            pinned_ips if pinned_ips is not None else pinned_ip, self.host
        )

    def connect(self):
        self.sock = _connect_pinned_ips(
            self._pinned_ips, self.port, self.timeout, self.source_address
        )


class _PinnedLLMHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection connecting to pre-validated IPs while keeping TLS SNI/cert verification."""

    def __init__(
        self,
        host,
        port=None,
        timeout=socket._GLOBAL_DEFAULT_TIMEOUT,
        source_address=None,
        context=None,
        pinned_ip=None,
        pinned_ips=None,
    ):
        super().__init__(
            host, port=port, timeout=timeout, source_address=source_address, context=context
        )
        self._pinned_ips = _normalize_pinned_ips(
            pinned_ips if pinned_ips is not None else pinned_ip, self.host
        )

    def connect(self):
        raw_sock = _connect_pinned_ips(
            self._pinned_ips, self.port, self.timeout, self.source_address
        )
        try:
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)
        except Exception:
            try:
                raw_sock.close()
            except OSError:
                pass
            raise


def _build_safe_llm_opener(
    pinned_host: str, pinned_ips: Any
) -> urllib.request.OpenerDirector:
    """Build an opener with proxies disabled, redirects forbidden, and validated IP pinning."""
    expected_host = str(pinned_host or "").strip().lower()
    ip_targets = (
        [pinned_ips]
        if isinstance(pinned_ips, str) and pinned_ips.strip()
        else [str(ip).strip() for ip in (pinned_ips or []) if str(ip or "").strip()]
    )

    class _PinnedHTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req):
            req_host = (urllib.parse.urlparse(req.full_url).hostname or "").strip().lower()
            if expected_host and req_host != expected_host:
                raise ValueError(
                    f"Blocked unexpected host transition: {req_host!r} != {expected_host!r}"
                )
            return self.do_open(
                lambda host, **kw: _PinnedLLMHTTPConnection(host, pinned_ips=ip_targets, **kw),
                req,
            )

    class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req):
            req_host = (urllib.parse.urlparse(req.full_url).hostname or "").strip().lower()
            if expected_host and req_host != expected_host:
                raise ValueError(
                    f"Blocked unexpected host transition: {req_host!r} != {expected_host!r}"
                )
            ctx = self._context or ssl.create_default_context()
            return self.do_open(
                lambda host, **kw: _PinnedLLMHTTPSConnection(
                    host, context=ctx, pinned_ips=ip_targets, **kw
                ),
                req,
            )

    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
        _PinnedHTTPHandler(),
        _PinnedHTTPSHandler(),
    )


class LLMSteeringBridge:
    _instance: Optional["LLMSteeringBridge"] = None

    @classmethod
    def get_instance(cls) -> "LLMSteeringBridge":
        if cls._instance is None:
            cls._instance = LLMSteeringBridge()
        return cls._instance

    def __init__(self):
        self._lock = threading.RLock()
        self.config = self._load_config()
        self._transformer_model = None
        self._transformer_tokenizer = None
        self._transformer_source: Optional[str] = None
        self._transformer_checkpoint_path: str = ""
        self._transformer_lora_path: str = ""
        self._transformer_is_trained_checkpoint: bool = False
        self._transformer_load_gen: int = 0

    @staticmethod
    def _same_path(a: Optional[str], b: Optional[str]) -> bool:
        sa = str(a or "").strip()
        sb = str(b or "").strip()
        if not sa and not sb:
            return True
        if not sa or not sb:
            return False
        return os.path.realpath(sa) == os.path.realpath(sb)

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
                    if isinstance(data, dict):
                        data.pop("openai_api_key", None)
                        default_config.update(data)
            except Exception:
                pass
        return default_config

    def save_config(self, new_config: Dict[str, Any]):
        if not isinstance(new_config, dict):
            raise ValueError("Configuration payload must be a JSON object.")
        updates = dict(new_config)
        clear_key = bool(updates.pop("clear_openai_api_key", False))
        explicit_new_key = ""
        if "openai_api_key" in updates:
            explicit_new_key = str(updates["openai_api_key"] or "").strip()
            # Preserve existing in-memory key when UI form submits blank/masked field for the SAME origin
            if not clear_key and not explicit_new_key:
                updates.pop("openai_api_key", None)
        if "backend" in updates:
            backend = str(updates["backend"]).strip().lower()
            if backend not in ALLOWED_BACKENDS:
                raise ValueError(f"Unsupported backend {backend!r}; choose from {sorted(ALLOWED_BACKENDS)}")
            updates["backend"] = backend
        if "ollama_url" in updates and str(updates["ollama_url"]).strip():
            updates["ollama_url"] = validate_llm_endpoint_url(updates["ollama_url"], allow_loopback=True)
        if "openai_base_url" in updates and str(updates["openai_base_url"]).strip():
            updates["openai_base_url"] = validate_llm_endpoint_url(updates["openai_base_url"], allow_loopback=True)

        with self._lock:
            prev_ckpt = str(self.config.get("transformer_checkpoint_path") or "").strip()
            prev_lora = str(self.config.get("transformer_lora_path") or "").strip()
            prev_preset = str(self.config.get("transformer_preset") or "sweet_spot").strip()
            prev_openai_url = str(self.config.get("openai_base_url") or "").strip()

            candidate_config = dict(self.config)
            candidate_config.update(updates)
            new_openai_url = str(candidate_config.get("openai_base_url") or "").strip()
            origin_changed = _url_origin(prev_openai_url) != _url_origin(new_openai_url)
            # CWE-201: Bind explicit in-memory API key to its provider origin; clear it whenever
            # openai_base_url changes origin without a newly supplied non-empty key.
            if clear_key or (origin_changed and not explicit_new_key):
                candidate_config["openai_api_key"] = ""

            # Never persist secrets in plaintext to disk; keep openai_api_key in memory/env only.
            # Stage & atomically persist to disk BEFORE mutating self.config or unloading live models.
            persisted = {k: v for k, v in candidate_config.items() if k != "openai_api_key"}
            cfg_dir = os.path.dirname(os.path.abspath(CONFIG_FILE)) or "."
            os.makedirs(cfg_dir, exist_ok=True)
            tmp_path: Optional[str] = None
            try:
                fd, tmp_path = tempfile.mkstemp(prefix=".llmcfg_", suffix=".tmp", dir=cfg_dir)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(persisted, f, indent=2)
                os.replace(tmp_path, CONFIG_FILE)
                tmp_path = None
            except Exception:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                raise

            self.config.clear()
            self.config.update(candidate_config)

            # Invalidate any loaded or in-flight Transformer model if checkpoint, LoRA, or preset changed
            new_ckpt = str(self.config.get("transformer_checkpoint_path") or "").strip()
            new_lora = str(self.config.get("transformer_lora_path") or "").strip()
            new_preset = str(self.config.get("transformer_preset") or "sweet_spot").strip()
            path_changed = (
                not self._same_path(prev_ckpt, new_ckpt)
                or not self._same_path(prev_lora, new_lora)
                or (bool(new_ckpt) and not self._same_path(self._transformer_checkpoint_path, new_ckpt))
                or (bool(new_lora) and not self._same_path(self._transformer_lora_path, new_lora))
                or (
                    not new_ckpt
                    and not self._transformer_is_trained_checkpoint
                    and new_preset != prev_preset
                )
            )
            if path_changed:
                if self._transformer_model is not None:
                    self.unload_transformer_model()
                else:
                    self._transformer_load_gen += 1

    @staticmethod
    def _is_official_openai_https(base_url: str) -> bool:
        parsed = urllib.parse.urlparse(str(base_url or "").strip())
        return parsed.scheme == "https" and (parsed.hostname or "").lower() == "api.openai.com"

    def get_config(self) -> Dict[str, Any]:
        with self._lock:
            cfg = dict(self.config)
        explicit_key = str(cfg.pop("openai_api_key", "") or "").strip()
        env_key = (
            os.environ.get("OPENAI_API_KEY", "").strip()
            if self._is_official_openai_https(cfg.get("openai_base_url", ""))
            else ""
        )
        effective_key = explicit_key or env_key
        cfg["openai_api_key_configured"] = bool(effective_key)
        if effective_key:
            cfg["openai_api_key_masked"] = (
                effective_key[:4] + "..." + effective_key[-4:] if len(effective_key) > 8 else "***"
            )
        else:
            cfg["openai_api_key_masked"] = ""
        return cfg

    # ------------------------------------------------------------------
    # Managed Local Transformer Lifecycle
    # ------------------------------------------------------------------

    def get_transformer_status(self) -> Dict[str, Any]:
        with self._lock:
            if self._transformer_model is None:
                return {
                    "loaded": False,
                    "source": None,
                    "is_trained_checkpoint": False,
                    "checkpoint_path": None,
                    "lora_path": None,
                    "parameter_counts": None,
                }
            counts = self._transformer_model.get_parameter_counts()
            src = self._transformer_source
            is_trained = self._transformer_is_trained_checkpoint
            ckpt_p = self._transformer_checkpoint_path or None
            lora_p = self._transformer_lora_path or None
        return {
            "loaded": True,
            "source": src,
            "is_trained_checkpoint": is_trained,
            "checkpoint_path": ckpt_p,
            "lora_path": lora_p,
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
        with self._lock:
            self._transformer_load_gen += 1
            self._transformer_model = None
            self._transformer_tokenizer = None
            self._transformer_source = None
            self._transformer_checkpoint_path = ""
            self._transformer_lora_path = ""
            self._transformer_is_trained_checkpoint = False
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

        with self._lock:
            self._transformer_load_gen += 1
            load_gen = self._transformer_load_gen

        # Stage and validate the replacement model completely BEFORE touching or unloading
        # any currently working in-memory Transformer model.
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if checkpoint_path:
            ckpt = Path(checkpoint_path)
            if not ckpt.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
            new_model, new_tok, ck = TransformerLanguageModel.from_checkpoint(
                ckpt, device=device, lora_path=lora_path
            )
            if new_tok is None:
                tok_name = ck.get("tokenizer_file") or "tokenizer.json"
                raise FileNotFoundError(
                    f"Matching tokenizer not found next to checkpoint: {ckpt.parent / tok_name}. "
                    "Refusing to substitute an untrained tokenizer."
                )
            new_src = str(ckpt)
            new_ckpt_path = str(ckpt.resolve())
            new_lora_path = str(Path(lora_path).resolve()) if lora_path else ""
            is_trained = True
        else:
            cfg = TransformerConfig.from_preset(
                preset, vocab_size=vocab_size, max_seq_len=max_seq_len
            )
            new_tok = BPETokenizer.train([], vocab_size=cfg.vocab_size, min_frequency=1)
            cfg.vocab_size = new_tok.vocab_size
            new_model = TransformerLanguageModel(cfg).to(device)
            if lora_path:
                new_model.load_lora_adapters(lora_path, device=device)
            new_model.eval()
            new_src = f"in_memory_{preset}"
            new_ckpt_path = ""
            new_lora_path = str(Path(lora_path).resolve()) if lora_path else ""
            is_trained = False

        old_model = None
        superseded = False
        with self._lock:
            if self._transformer_load_gen != load_gen:
                superseded = True
            else:
                old_model = self._transformer_model
                self._transformer_model = new_model
                self._transformer_tokenizer = new_tok
                self._transformer_source = new_src
                self._transformer_checkpoint_path = new_ckpt_path
                self._transformer_lora_path = new_lora_path
                self._transformer_is_trained_checkpoint = is_trained
                status = self.get_transformer_status()

        if superseded:
            del new_model, new_tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise RuntimeError(
                "Transformer load was superseded by a concurrent unload or configuration change."
            )

        if old_model is not None:
            del old_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return status

    def generate_transformer_text(
        self,
        prompt: str,
        max_new_tokens: int = 96,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.92,
        system_prompt: Optional[str] = None,
        h_affect: Optional[Sequence[float]] = None,
        *,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        from bpe_tokenizer import ASSISTANT, EOS_ID, SPECIAL_TOKENS, SYSTEM, USER

        with self._lock:
            model = self._transformer_model
            tokenizer = self._transformer_tokenizer
            if model is None or tokenizer is None:
                raise RuntimeError(
                    "Local Transformer model is not loaded. Initialize or load a checkpoint first."
                )

            device = model._get_device()
            ids = tokenizer.format_chat_prompt(
                user_text=prompt,
                system_prompt=system_prompt,
                history=history,
                max_seq_len=max(1, model.config.max_seq_len - 1),
            )
            aff_tensor: Optional[torch.Tensor] = None
            if h_affect is not None:
                aff_tensor = torch.tensor(
                    list(h_affect), dtype=torch.float32, device=device
                ).view(1, -1)

            exempt_ids = tokenizer.whitespace_or_punct_ids()
            generated = model.generate(
                torch.tensor([ids], dtype=torch.long, device=device),
                eos_id=EOS_ID,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                no_repeat_penalty_ids=exempt_ids,
                h_affect=aff_tensor,
            )
            raw_decoded = tokenizer.decode(generated, skip_special_tokens=False)
            for marker in (USER, ASSISTANT, SYSTEM, "<eos>"):
                raw_decoded = raw_decoded.split(marker)[0]
            for sp in SPECIAL_TOKENS:
                raw_decoded = raw_decoded.replace(sp, "")
            return raw_decoded.strip()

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
            "BURNOUT_GENTLE_SUPPORT": "GENTLE COGNITIVE DECOMPRESSION ACTIVE. The user or system is drained and fatigued. Speak with soothing, low-stress, unhurried cadence. Validate strain, recommend pacing and rest.",
            "BURNOUT_STRESS": "GENTLE COGNITIVE DECOMPRESSION ACTIVE. The user or system is drained and fatigued. Speak with soothing, low-stress, unhurried cadence. Validate strain, recommend pacing and rest.",
            "FLOW_HIGH_AGENCY": "HIGH MOMENTUM & CREATIVE AGENCY ACTIVE. Celebrate the breakthrough with energetic clarity! Propose ambitious next iterations and generalize the win.",
            "COLLABORATIVE_EMPATHIC": "WARM COLLABORATIVE PARTNERSHIP ACTIVE. Highlight mutual trust, pair-programming synergy, and genuine gratitude. Be encouraging and deeply attentive.",
            "CALM_HOMEOSTATIC": "HOMEOSTATIC EQUILIBRIUM ACTIVE. Maintain a balanced, steady, orderly cadence. Focus on sustainable high-quality architecture, hygiene, and steady execution.",
            "ANALYTICAL_GROUNDING": "DEEP FIRST-PRINCIPLES ANALYSIS ACTIVE. Evaluate causal mechanics, system invariants, error bounds, and mathematical structure with structured precision.",
            "PROTECTIVE_GUARD": "CONSTITUTIONAL BOUNDARY ACTIVE. De-escalate friction, maintain firm engineering boundaries, channel irritation into constructive automated safeguards."
        }

        specific_directive = stance_instructions.get(stance, "Provide a balanced, helpful, and technically rigorous response.")

        prompt = f"""You are an Emotion-Modulated Cognitive Assistant. Your current affective state is governed by an 8-receptor neurochemical dynamical engine (continuous RK4 ODE):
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
        cognitive_steering: Dict[str, Any],
        history: Optional[List[Dict[str, Any]]] = None,
        system_prompt_override: Optional[str] = None,
        generation_params: Optional[Dict[str, Any]] = None,
        allow_fallback: bool = True,
    ) -> str:
        """Dispatches response generation to the configured backend with full chat history."""
        backend = self.config.get("backend", "builtin")

        if backend == "local_transformer":
            res = self._generate_transformer(
                user_message,
                detected_emotion,
                h_state,
                cognitive_steering,
                history=history,
                system_prompt_override=system_prompt_override,
                generation_params=generation_params,
            )
            if res:
                return res
            if not allow_fallback:
                return ""

        elif backend == "ollama":
            res = self._generate_ollama(
                user_message,
                detected_emotion,
                h_state,
                cognitive_steering,
                history=history,
                system_prompt_override=system_prompt_override,
                generation_params=generation_params,
            )
            if res:
                return res
            if not allow_fallback:
                return ""

        elif backend == "openai":
            res = self._generate_openai(
                user_message,
                detected_emotion,
                h_state,
                cognitive_steering,
                history=history,
                system_prompt_override=system_prompt_override,
                generation_params=generation_params,
            )
            if res:
                return res
            if not allow_fallback:
                return ""

        # Default: Built-in Affective Generator
        return EmotionDirectedGenerator.generate_response(
            user_message=user_message,
            detected_emotion=detected_emotion,
            h_state=h_state,
            cognitive_steering=cognitive_steering,
        )

    @staticmethod
    def _build_chat_messages(
        system_prompt: str,
        user_message: str,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            for turn in history:
                role = str(turn.get("role", "user")).lower()
                content = str(turn.get("content", "")).strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_message})
        return messages

    def _generate_transformer(
        self,
        user_message: str,
        detected_emotion: str,
        h_state: Dict[str, float],
        cognitive_steering: Dict[str, Any],
        history: Optional[List[Dict[str, Any]]] = None,
        system_prompt_override: Optional[str] = None,
        generation_params: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        try:
            with self._lock:
                ckpt_path = str(self.config.get("transformer_checkpoint_path") or "").strip()
                lora_path = str(self.config.get("transformer_lora_path") or "").strip() or None
                if ckpt_path and os.path.exists(ckpt_path):
                    ckpt_mismatch = not self._same_path(self._transformer_checkpoint_path, ckpt_path)
                    lora_mismatch = not self._same_path(self._transformer_lora_path, lora_path)
                    if self._transformer_model is None or ckpt_mismatch or lora_mismatch:
                        self.load_transformer_model(checkpoint_path=ckpt_path, lora_path=lora_path)
                if self._transformer_model is None:
                    return None

                gp = generation_params or {}
                temp = float(gp.get("temperature", cognitive_steering.get("effective_temperature", 0.80)))
                top_k = int(gp.get("top_k", 40))
                top_p = float(gp.get("top_p", 0.92))
                max_tok = int(gp.get("max_new_tokens", 96))
                system_prompt = system_prompt_override or self.build_affective_system_prompt(
                    detected_emotion, h_state, cognitive_steering
                )
                h_vec = [float(h_state.get(name, 0.0)) for name in RECEPTOR_NAMES]
                out = self.generate_transformer_text(
                    prompt=user_message,
                    max_new_tokens=max_tok,
                    temperature=temp,
                    top_k=top_k,
                    top_p=top_p,
                    system_prompt=system_prompt,
                    history=history,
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
        cognitive_steering: Dict[str, Any],
        history: Optional[List[Dict[str, Any]]] = None,
        system_prompt_override: Optional[str] = None,
        generation_params: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        try:
            with self._lock:
                raw_ollama_url = self.config.get("ollama_url", "http://localhost:11434")
                model = self.config.get("ollama_model", "llama3:latest")
            ollama_url, pinned_host, pinned_ips = _resolve_and_validate_llm_endpoint(
                raw_ollama_url, allow_loopback=True, require_resolution=True
            )
            system_prompt = system_prompt_override or self.build_affective_system_prompt(
                detected_emotion, h_state, cognitive_steering
            )
            gp = generation_params or {}
            temp = float(gp.get("temperature", cognitive_steering.get("effective_temperature", 0.70)))
            messages = self._build_chat_messages(system_prompt, user_message, history=history)

            payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temp,
                    "top_p": float(gp.get("top_p", 0.92)),
                    "top_k": int(gp.get("top_k", 40)),
                },
            }

            req = urllib.request.Request(
                f"{ollama_url}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            opener = _build_safe_llm_opener(pinned_host, pinned_ips)
            with opener.open(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                msg = data.get("message") or {}
                content = msg.get("content") if isinstance(msg, dict) else data.get("response", "")
                if content is None:
                    return None
                return str(content).strip() or None
        except Exception as e:
            print(f"[LLMBridge] Ollama generation failed ({e}). Falling back to builtin generator.")
            return None

    def _generate_openai(
        self,
        user_message: str,
        detected_emotion: str,
        h_state: Dict[str, float],
        cognitive_steering: Dict[str, Any],
        history: Optional[List[Dict[str, Any]]] = None,
        system_prompt_override: Optional[str] = None,
        generation_params: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        try:
            with self._lock:
                raw_base_url = self.config.get("openai_base_url", "https://api.openai.com/v1")
                explicit_key = str(self.config.get("openai_api_key") or "").strip()
                model = self.config.get("openai_model", "gpt-4o-mini")
            base_url, pinned_host, pinned_ips = _resolve_and_validate_llm_endpoint(
                raw_base_url, allow_loopback=True, require_resolution=True
            )
            parsed = urllib.parse.urlparse(base_url)

            # Scope OPENAI_API_KEY strictly to OpenAI's official HTTPS origin so env
            # credentials are never leaked to unrelated custom endpoints.
            if explicit_key:
                api_key = explicit_key
            elif self._is_official_openai_https(base_url):
                api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            else:
                api_key = ""

            if api_key and parsed.scheme != "https":
                raise ValueError(
                    "Refusing to transmit API credentials over non-HTTPS openai_base_url."
                )

            system_prompt = system_prompt_override or self.build_affective_system_prompt(
                detected_emotion, h_state, cognitive_steering
            )
            gp = generation_params or {}
            temp = float(gp.get("temperature", cognitive_steering.get("effective_temperature", 0.70)))
            messages = self._build_chat_messages(system_prompt, user_message, history=history)

            payload: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temp,
                "top_p": float(gp.get("top_p", 0.92)),
            }
            if gp.get("max_new_tokens"):
                payload["max_tokens"] = int(gp["max_new_tokens"])

            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

            req = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
            )
            opener = _build_safe_llm_opener(pinned_host, pinned_ips)
            with opener.open(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choices = data.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    msg_obj = choices[0].get("message")
                    msg_content = msg_obj.get("content") if isinstance(msg_obj, dict) else None
                    if msg_content is not None:
                        return str(msg_content).strip() or None
                return None
        except Exception as e:
            print(f"[LLMBridge] OpenAI generation failed ({e}). Falling back to builtin generator.")
            return None
