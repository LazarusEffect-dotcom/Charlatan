"""
Affective LLM Web Application Server
FastAPI + WebSockets server providing live conversational chat, real-time 8-neurochemical telemetry,
real-world dataset management, interactive incident stress simulation, and live training streaming.
"""

import os
import re
import sys
import json
import math
import time
import asyncio
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
import torch
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from affective_response_system import AffectiveResponseSystem, RECEPTOR_NAMES
from ai_architecture import UnifiedAISystem
from enhanced_dataset_manager import EnhancedDatasetManager
from enhanced_training_engine import EnhancedTrainingEngine
from streaming_dataset_engine import StreamingDatasetEngine
from kaggle_cloud_runner import (
    KaggleCloudRunner,
    validate_kaggle_kernel_id,
    validate_kaggle_username,
)
from llm_steering_bridge import LLMSteeringBridge
from real_world_datasets import REAL_INCIDENT_TIMELINES, EMOTION_LABEL_MAP, validate_public_http_url
from affective_ann_core import (
    AffectiveANNModel,
    EMOTION_NAMES,
    CHECKPOINT_FORMAT_VERSION,
    get_device,
    load_checkpoint,
    save_checkpoint
)

WORKSPACE_ROOT = Path(__file__).resolve().parent
DATA_EXPORT_DIR = (WORKSPACE_ROOT / "data" / "exports").resolve()
MAX_UPLOAD_BYTES = 256 * 1024 * 1024  # 256 MiB
UPLOAD_CHUNK_BYTES = 1024 * 1024      # 1 MiB streaming chunks

# Background event loop helper for syncing thread events with async WebSockets
_event_loop = None


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    global _event_loop
    _event_loop = asyncio.get_running_loop()
    print("[Server] Affective LLM Web App initialized successfully.")
    yield
    _event_loop = None


app = FastAPI(
    title="Affective LLM Neural System & Training Studio",
    version="3.0",
    lifespan=_app_lifespan,
)

LOCAL_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$", re.IGNORECASE)

# Restrict CORS origins to localhost/127.0.0.1 without credentialed cross-origin cookies
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _enforce_csrf_and_upload_limits(request: Request, call_next):
    """Block cross-site browser CSRF requests and oversized checkpoint uploads at ingress."""
    if request.method in ("POST", "PUT", "PATCH", "DELETE") and request.url.path.startswith("/api/"):
        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sec_fetch_site == "cross-site":
            return JSONResponse(
                status_code=403,
                content={"detail": "Cross-site state-changing requests are forbidden."},
            )
        origin = (request.headers.get("origin") or "").strip()
        if origin and not LOCAL_ORIGIN_RE.match(origin):
            return JSONResponse(
                status_code=403,
                content={"detail": f"Origin {origin!r} is not permitted for state-changing requests."},
            )

    if request.url.path == "/api/training/upload_checkpoint":
        raw_len = request.headers.get("content-length")
        if raw_len is not None:
            try:
                if int(raw_len) > MAX_UPLOAD_BYTES + (2 * 1024 * 1024):
                    return JSONResponse(
                        status_code=413,
                        content={"detail": "Uploaded checkpoint exceeds 256 MB limit."},
                    )
            except ValueError:
                pass
    return await call_next(request)


def _resolve_confined_path(raw_path: str, base_dir: Path, label: str) -> Path:
    """Resolve `raw_path` and verify it remains strictly within `base_dir`."""
    candidate = Path(raw_path)
    resolved = (candidate if candidate.is_absolute() else (WORKSPACE_ROOT / candidate)).resolve()
    base_resolved = base_dir.resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"{label} must reside inside {base_resolved}",
        ) from exc
    return resolved


async def _read_json_object(request: Request, *, allow_empty: bool = False) -> Dict[str, Any]:
    """Parse request body strictly as a JSON object, returning HTTP 400 on malformed or non-dict JSON."""
    body = await request.body()
    if not body or not body.strip():
        if allow_empty:
            return {}
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")
    try:
        parsed = json.loads(body)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Malformed JSON body: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")
    return parsed


def _parse_int_field(
    payload: Dict[str, Any],
    key: str,
    default: Optional[int] = None,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> Optional[int]:
    raw = payload.get(key, default)
    if raw is None:
        if default is None:
            return None
        raw = default
    if isinstance(raw, bool):
        raise HTTPException(status_code=400, detail=f"Field {key!r} must be an integer.")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Field {key!r} must be a valid integer.") from exc
    if min_val is not None:
        val = max(min_val, val)
    if max_val is not None:
        val = min(max_val, val)
    return val


def _parse_float_field(
    payload: Dict[str, Any],
    key: str,
    default: float,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> float:
    raw = payload.get(key, default)
    if raw is None:
        raw = default
    if isinstance(raw, bool):
        raise HTTPException(status_code=400, detail=f"Field {key!r} must be a finite number.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Field {key!r} must be a finite number.") from exc
    if not math.isfinite(val):
        raise HTTPException(status_code=400, detail=f"Field {key!r} must be finite.")
    if min_val is not None and val < min_val:
        raise HTTPException(status_code=400, detail=f"Field {key!r} must be >= {min_val}.")
    if max_val is not None and val > max_val:
        raise HTTPException(status_code=400, detail=f"Field {key!r} must be <= {max_val}.")
    return val


def _normalize_session_scope(
    user_key: Optional[str],
    conversation_id: Optional[str],
    *,
    default_user: str = "local_user",
    default_conversation: str = "default",
) -> tuple[str, str]:
    uk = str(user_key).strip() if user_key is not None else ""
    cid = str(conversation_id).strip() if conversation_id is not None else ""
    return (uk or default_user, cid or default_conversation)


def _consume_detached_future_exception(fut: asyncio.Future) -> None:
    if not fut.cancelled():
        try:
            fut.exception()
        except Exception:
            pass


def _clamp_limit(limit: int, default: int = 50, max_limit: int = 500) -> int:
    try:
        val = int(limit)
    except (TypeError, ValueError):
        val = default
    return max(1, min(max_limit, val))


def _is_allowed_ws_origin(websocket: WebSocket) -> bool:
    """Block cross-site WebSocket handshakes (CSWSH) before accepting connections."""
    sec_fetch_site = (websocket.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site == "cross-site":
        return False
    origin = (websocket.headers.get("origin") or "").strip()
    if origin and not LOCAL_ORIGIN_RE.match(origin):
        return False
    return True


# Initialize unified singletons (eliminating split-brain state across components)
dataset_manager = EnhancedDatasetManager.get_instance()
training_engine = EnhancedTrainingEngine.get_instance()
llm_bridge = LLMSteeringBridge.get_instance()
unified_system = UnifiedAISystem(llm_bridge=llm_bridge)
memory_engine = unified_system.memory_engine
behaviour_engine = unified_system.behaviour_engine
feedback_engine = unified_system.feedback_engine

# Backward-compatible facade sharing the exact same AffectiveANNModel instance (no duplicate load)
response_system = AffectiveResponseSystem(model=behaviour_engine.model)
response_system.h = behaviour_engine.h


class _UnifiedHotReloadTarget:
    """Hot-reloads the shared AffectiveANNModel across unified_system and response_system."""

    def load_model_weights(self) -> None:
        with behaviour_engine._lock:
            behaviour_engine.reload_weights()
            response_system.model = behaviour_engine.model
            memory_engine.set_embedder(behaviour_engine.model.encode_text)


training_engine.set_hot_reload_target(_UnifiedHotReloadTarget())

# WebSocket connection managers with per-socket locks, session scoping, and bounded send timeouts
class _SocketEntry:
    __slots__ = ("lock", "removed", "pending", "scope")

    def __init__(self, scope: Optional[tuple[str, str]] = None):
        self.lock = asyncio.Lock()
        self.removed = False
        self.pending = 0
        self.scope = scope


class WebSocketBroadcaster:
    def __init__(self, send_timeout: float = 2.0, max_pending_sends: int = 4):
        self.send_timeout = float(send_timeout)
        self.max_pending_sends = int(max_pending_sends)
        self.training_sockets: Dict[WebSocket, _SocketEntry] = {}
        self.telemetry_sockets: Dict[WebSocket, _SocketEntry] = {}

    async def connect_training(self, websocket: WebSocket):
        await websocket.accept()
        self.training_sockets[websocket] = _SocketEntry()

    def disconnect_training(self, websocket: WebSocket):
        entry = self.training_sockets.pop(websocket, None)
        if entry is not None:
            entry.removed = True

    async def connect_telemetry(
        self,
        websocket: WebSocket,
        user_key: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ):
        scope = _normalize_session_scope(user_key, conversation_id)
        await websocket.accept()
        self.telemetry_sockets[websocket] = _SocketEntry(scope=scope)

    def disconnect_telemetry(self, websocket: WebSocket):
        entry = self.telemetry_sockets.pop(websocket, None)
        if entry is not None:
            entry.removed = True

    async def _remove_and_close(
        self,
        pool: Dict[WebSocket, _SocketEntry],
        ws: WebSocket,
        entry: Optional[_SocketEntry] = None,
    ) -> None:
        popped = pool.pop(ws, None)
        if popped is not None:
            popped.removed = True
        if entry is not None:
            entry.removed = True
        try:
            await asyncio.wait_for(ws.close(), timeout=min(1.0, self.send_timeout))
        except Exception:
            pass

    async def send_to_socket(
        self, pool: Dict[WebSocket, _SocketEntry], ws: WebSocket, data: Dict[str, Any]
    ) -> bool:
        entry = pool.get(ws)
        if entry is None or entry.removed:
            return False
        if entry.pending >= self.max_pending_sends:
            return False
        entry.pending += 1
        try:
            async def _locked_send() -> bool:
                async with entry.lock:
                    if entry.removed or pool.get(ws) is not entry:
                        return False
                    await ws.send_json(data)
                    return True

            return await asyncio.wait_for(_locked_send(), timeout=self.send_timeout)
        except Exception:
            await self._remove_and_close(pool, ws, entry)
            return False
        finally:
            entry.pending = max(0, entry.pending - 1)

    async def _broadcast_pool(
        self,
        pool: Dict[WebSocket, _SocketEntry],
        data: Dict[str, Any],
        *,
        scope: Optional[tuple[str, str]] = None,
    ) -> None:
        if scope is None:
            sockets = [ws for ws, ent in list(pool.items()) if not ent.removed]
        else:
            sockets = [ws for ws, ent in list(pool.items()) if not ent.removed and ent.scope == scope]
        if not sockets:
            return
        await asyncio.gather(
            *(self.send_to_socket(pool, ws, data) for ws in sockets),
            return_exceptions=True,
        )

    async def broadcast_training(self, data: Dict[str, Any]):
        await self._broadcast_pool(self.training_sockets, data)

    async def broadcast_telemetry(
        self,
        data: Dict[str, Any],
        user_key: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ):
        scope = (
            _normalize_session_scope(user_key, conversation_id)
            if (user_key is not None or conversation_id is not None)
            else None
        )
        await self._broadcast_pool(self.telemetry_sockets, data, scope=scope)

broadcaster = WebSocketBroadcaster()

# Background event loop callback for syncing training thread events with async WebSockets
def training_step_callback(update_dict: Dict[str, Any]):
    if _event_loop and _event_loop.is_running():
        asyncio.run_coroutine_threadsafe(broadcaster.broadcast_training(update_dict), _event_loop)

training_engine.register_callback(training_step_callback)


def _sync_response_facade(
    user_key: str = "local_user", conversation_id: str = "default"
) -> None:
    with behaviour_engine._lock:
        h_cur, h_prev, _, step_cnt = behaviour_engine._get_session_state(
            user_key=user_key, conversation_id=conversation_id
        )
        response_system.model = behaviour_engine.model
        response_system.h = h_cur.copy()
        response_system.h_prev = h_prev.copy()
        response_system.step_count = int(step_cnt)


def _resolve_session_affect(
    user_key: Optional[str] = None, conversation_id: Optional[str] = None
) -> tuple[str, List[float]]:
    if user_key and conversation_id:
        sess = memory_engine.get_session_affect(user_key, conversation_id)
        if sess is not None:
            return str(sess["last_emotion"]), list(sess["h_state"])
        return "CALM_EQUILIBRIUM", behaviour_engine.h_baseline.tolist()
    with behaviour_engine._lock:
        return str(behaviour_engine.last_emotion), behaviour_engine.h.tolist()


# -------------------------------------------------------------
# REST ENDPOINTS: CHAT & STATE (UNIFIED 4-COMPONENT PIPELINE)
# -------------------------------------------------------------

@app.post("/api/chat")
async def chat_endpoint(request: Request):
    """Processes a conversational turn through the unified 4-component pipeline off the event loop."""
    payload = await _read_json_object(request)
    message = str(payload.get("message", "")).strip()
    if not message:
        raise HTTPException(status_code=400, detail="Empty message")

    user_key, conversation_id = _normalize_session_scope(
        payload.get("user_key"), payload.get("conversation_id")
    )
    style_override = payload.get("style_override") or None

    turn_result = await asyncio.to_thread(
        unified_system.chat,
        user_message=message,
        conversation_id=conversation_id,
        user_key=user_key,
        style_override=style_override,
    )
    _sync_response_facade(user_key=user_key, conversation_id=conversation_id)
    telemetry = await asyncio.to_thread(
        behaviour_engine.get_affective_telemetry,
        user_key=user_key,
        conversation_id=conversation_id,
    )
    await broadcaster.broadcast_telemetry(
        telemetry, user_key=user_key, conversation_id=conversation_id
    )
    return turn_result


@app.get("/api/state")
async def get_state_endpoint(
    user_key: Optional[str] = None,
    conversation_id: Optional[str] = None,
):
    """Returns current live 8-receptor state and cognitive parameters for the active session."""
    uk, cid = _normalize_session_scope(user_key, conversation_id)
    return await asyncio.to_thread(
        behaviour_engine.get_affective_telemetry,
        user_key=uk,
        conversation_id=cid,
    )


@app.post("/api/reset")
async def reset_endpoint(request: Request):
    """Resets the 8 receptors to homeostatic equilibrium for the active (or specified) session."""
    payload = await _read_json_object(request, allow_empty=True)
    raw_uk = payload.get("user_key")
    raw_cid = payload.get("conversation_id")
    uk, cid = _normalize_session_scope(raw_uk, raw_cid)

    def _do_reset():
        if raw_uk is None and raw_cid is None:
            # Reset both the default Studio session and the unscoped global state
            behaviour_engine.reset_affect_to_homeostasis(user_key=None, conversation_id=None)
            return behaviour_engine.reset_affect_to_homeostasis(
                user_key="local_user", conversation_id="default"
            )
        return behaviour_engine.reset_affect_to_homeostasis(
            user_key=uk,
            conversation_id=cid,
        )

    telemetry = await asyncio.to_thread(_do_reset)
    _sync_response_facade(user_key=uk, conversation_id=cid)
    await broadcaster.broadcast_telemetry(telemetry, user_key=uk, conversation_id=cid)
    return {"status": "ok", "message": "Reset to homeostatic equilibrium.", "state": telemetry}


@app.post("/api/inject")
async def inject_endpoint(request: Request):
    """Manually perturbs 8-neurochemical state with stimulus deltas."""
    payload = await _read_json_object(request)
    raw_deltas = payload.get("deltas", {})
    if not isinstance(raw_deltas, dict):
        raise HTTPException(status_code=400, detail="deltas must be a JSON object mapping receptor names to numbers.")
    deltas: Dict[str, float] = {}
    for k, v in raw_deltas.items():
        if isinstance(v, bool):
            raise HTTPException(status_code=400, detail=f"Delta for {k!r} must be a finite number.")
        try:
            fv = float(v)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Delta for {k!r} must be a finite number.") from exc
        if not math.isfinite(fv):
            raise HTTPException(status_code=400, detail=f"Delta for {k!r} must be finite.")
        deltas[str(k)] = fv
    user_key, conversation_id = _normalize_session_scope(
        payload.get("user_key"), payload.get("conversation_id")
    )
    updated = await asyncio.to_thread(
        behaviour_engine.inject_affect_stimulus,
        deltas,
        user_key=user_key,
        conversation_id=conversation_id,
    )
    _sync_response_facade(user_key=user_key, conversation_id=conversation_id)
    await broadcaster.broadcast_telemetry(
        updated, user_key=user_key, conversation_id=conversation_id
    )
    return {"status": "ok", "state": updated}


# -------------------------------------------------------------
# REST ENDPOINTS: DATASETS & SCRAPING
# -------------------------------------------------------------

@app.get("/api/datasets/stats")
async def datasets_stats_endpoint():
    """Returns real-world dataset counts and category distribution."""
    return await asyncio.to_thread(dataset_manager.get_statistics)


@app.get("/api/datasets/samples")
async def datasets_samples_endpoint(source: Optional[str] = None, limit: int = 50):
    """Returns dataset samples filtered by source."""
    safe_limit = _clamp_limit(limit, default=50, max_limit=500)
    sources_filter = [source] if source else None
    samples = await asyncio.to_thread(dataset_manager.get_combined_dataset, sources_filter)
    return {"total": len(samples), "samples": samples[:safe_limit]}


@app.post("/api/datasets/scrape")
async def scrape_url_endpoint(request: Request):
    """Scrapes clean text paragraphs from a validated public website URL (SSRF-protected)."""
    payload = await _read_json_object(request)
    url = str(payload.get("url", "")).strip()
    max_p = _parse_int_field(payload, "max_paragraphs", 10, min_val=1, max_val=50)
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")
    try:
        await asyncio.to_thread(validate_public_http_url, url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    samples = await asyncio.to_thread(dataset_manager.scrape_url, url, max_paragraphs=max_p)
    return {"status": "ok", "scraped_count": len(samples), "samples": samples}


@app.post("/api/datasets/fetch_hn")
async def fetch_hn_endpoint(request: Request):
    """Fetches live top stories from Hacker News Firebase API off the event loop."""
    payload = await _read_json_object(request, allow_empty=True)
    limit = _parse_int_field(payload, "limit", 15, min_val=1, max_val=50)
    items = await asyncio.to_thread(dataset_manager.fetch_hacker_news, limit=limit)
    return {"status": "ok", "fetched_count": len(items), "samples": items}


@app.post("/api/datasets/add_sample")
async def add_sample_endpoint(request: Request):
    """Adds a custom user sample to the training corpus."""
    payload = await _read_json_object(request)
    text = str(payload.get("text", "")).strip()
    emotion = str(payload.get("emotion", "CALM_EQUILIBRIUM"))
    threat = _parse_float_field(payload, "threat", 0.1, min_val=0.0, max_val=1.0)
    reward = _parse_float_field(payload, "reward", 0.5, min_val=0.0, max_val=1.0)
    source = str(payload.get("source", "Custom User Sample"))

    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    sample = await asyncio.to_thread(
        dataset_manager.add_custom_sample, text, emotion, threat, reward, source
    )
    return {"status": "ok", "sample": sample}


@app.post("/api/feedback")
async def feedback_endpoint(request: Request):
    """Records reinforcement feedback or emotion corrections from interactive chat."""
    payload = await _read_json_object(request)
    turn_id = _parse_int_field(payload, "turn_id", 0)
    user_message = str(payload.get("user_message", ""))
    response_text = str(payload.get("response_text", ""))
    detected_emotion = str(payload.get("detected_emotion", ""))
    corrected_emotion = payload.get("corrected_emotion")
    is_positive = bool(payload.get("is_positive", True))
    user_key = str(payload.get("user_key", "local_user")).strip() or "local_user"
    conversation_id = str(payload.get("conversation_id", "default")).strip() or "default"

    entry = await asyncio.to_thread(
        dataset_manager.record_feedback,
        turn_id=turn_id,
        user_message=user_message,
        response_text=response_text,
        detected_emotion=detected_emotion,
        corrected_emotion=corrected_emotion,
        is_positive=is_positive,
    )
    fb_record = None
    if user_message.strip() and response_text.strip():
        _, sess_h = await asyncio.to_thread(_resolve_session_affect, user_key, conversation_id)
        fb_record = await asyncio.to_thread(
            feedback_engine.record_rating,
            prompt=user_message,
            response=response_text,
            rating=1 if is_positive else -1,
            is_positive=is_positive,
            conversation_id=conversation_id,
            user_key=user_key,
            detected_emotion=detected_emotion,
            corrected_emotion=corrected_emotion,
            h_state=sess_h,
        )
    return {"status": "ok", "feedback": entry, "feedback_engine_record": fb_record}


# -------------------------------------------------------------
# REST ENDPOINTS: TRAINING STUDIO
# -------------------------------------------------------------

@app.get("/api/training/status")
async def training_status_endpoint():
    """Returns current active training status and telemetry."""
    status = training_engine.get_status()
    # Ensure parameter counts and architecture metadata are always populated
    if not status.get("parameter_counts"):
        status["parameter_counts"] = response_system.model.get_parameter_counts()
    status["hardware_device"] = str(get_device())
    return status


def _build_transformer_spec(preset: str = "sweet_spot") -> Dict[str, Any]:
    from transformer_language_model import TransformerConfig

    cfg = TransformerConfig.from_preset(preset)
    p = cfg.compute_parameter_count()
    total = p["total_parameters"]
    return {
        **p,
        "preset": preset,
        "vocab_size": cfg.vocab_size,
        "dimensions": cfg.hidden_dim,
        "hidden_dim": cfg.hidden_dim,
        "intermediate_dim": cfg.intermediate_dim,
        "num_layers": cfg.num_layers,
        "n_heads": cfg.n_heads,
        "n_kv_heads": cfg.n_kv_heads,
        "max_seq_len": cfg.max_seq_len,
        "estimated_fp16_mb": round((total * 2) / (1024 ** 2), 2),
        "estimated_fp32_mb": round((total * 4) / (1024 ** 2), 2),
    }


@app.get("/api/training/model_architecture")
async def model_architecture_endpoint():
    """Returns exact parameter counts, layer breakdown, quantization status, and Transformer LM spec."""
    counts = response_system.model.get_parameter_counts()
    config = response_system.model.get_architecture_config()
    return {
        "status": "ok",
        "architecture_version": CHECKPOINT_FORMAT_VERSION,
        "hardware_device": str(get_device()),
        "cuda_available": torch.cuda.is_available(),
        "parameter_counts": counts,
        "configuration": config,
        "ann_quantized": response_system.model.is_quantized,
        "ann_quantization_config": response_system.model.quantization_config,
        "transformer_lm_spec": _build_transformer_spec(),
        "transformer_lm_status": llm_bridge.get_transformer_status(),
    }


@app.get("/api/model/transformer/spec")
async def model_transformer_spec_endpoint(preset: str = "sweet_spot"):
    """Returns Causal Transformer language model specification and runtime status."""
    try:
        spec = _build_transformer_spec(preset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "status": "ok",
        "spec": spec,
        "runtime": llm_bridge.get_transformer_status(),
    }


@app.post("/api/model/transformer/initialize")
async def model_transformer_initialize_endpoint(request: Request):
    """Initializes or loads a Causal Transformer language model (with optional LoRA adapters)."""
    payload = await _read_json_object(request, allow_empty=True)
    preset = str(payload.get("preset", "sweet_spot"))
    vocab_size = _parse_int_field(payload, "vocab_size", None)
    max_seq_len = _parse_int_field(payload, "max_seq_len", None)
    raw_ckpt = str(payload.get("checkpoint_path") or "").strip() or None
    raw_lora = str(payload.get("lora_path") or "").strip() or None
    if payload.get("use_configured_paths"):
        saved_cfg = llm_bridge.get_config()
        if not raw_ckpt:
            raw_ckpt = str(saved_cfg.get("transformer_checkpoint_path") or "").strip() or None
        if not raw_lora:
            raw_lora = str(saved_cfg.get("transformer_lora_path") or "").strip() or None
    checkpoint_path = (
        str(_resolve_confined_path(str(raw_ckpt), WORKSPACE_ROOT, "checkpoint_path"))
        if raw_ckpt
        else None
    )
    lora_path = (
        str(_resolve_confined_path(str(raw_lora), WORKSPACE_ROOT, "lora_path"))
        if raw_lora
        else None
    )
    try:
        status = await asyncio.to_thread(
            llm_bridge.load_transformer_model,
            preset=preset,
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            checkpoint_path=checkpoint_path,
            lora_path=lora_path,
        )
        return {"status": "ok", "runtime": status}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except MemoryError as exc:
        raise HTTPException(status_code=507, detail=str(exc))


@app.post("/api/model/transformer/generate")
async def model_transformer_generate_endpoint(request: Request):
    """Generates text using the currently loaded Causal Transformer model off the event loop."""
    payload = await _read_json_object(request)
    prompt = str(payload.get("prompt", "")).strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required.")
    max_new_tokens = _parse_int_field(payload, "max_new_tokens", 64, min_val=1, max_val=512)
    temperature = _parse_float_field(payload, "temperature", 0.8, min_val=0.0, max_val=5.0)
    top_k = _parse_int_field(payload, "top_k", 40, min_val=0, max_val=10000)
    top_p = _parse_float_field(payload, "top_p", 0.92, min_val=0.0, max_val=1.0)
    try:
        text = await asyncio.to_thread(
            llm_bridge.generate_transformer_text,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        return {"status": "ok", "prompt": prompt, "generated_text": text}
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/model/transformer/unload")
async def model_transformer_unload_endpoint():
    """Unloads the local Transformer model and frees memory."""
    runtime = await asyncio.to_thread(llm_bridge.unload_transformer_model)
    return {"status": "ok", "runtime": runtime}


@app.post("/api/model/ann/quantize")
async def model_ann_quantize_endpoint(request: Request):
    """Switches AffectiveANNModel linear layers between 4bit, 8bit, and fp32 safely under lock."""
    payload = await _read_json_object(request)
    mode = str(payload.get("mode", "")).strip().lower()
    if mode not in ("4bit", "8bit", "fp32", "none", "dequantize"):
        raise HTTPException(status_code=400, detail="mode must be '4bit', '8bit', or 'fp32'")

    def _apply_quant() -> Dict[str, Any]:
        with behaviour_engine._lock:
            target = behaviour_engine.model
            if mode == "4bit":
                res = target.quantize_4bit()
            elif mode == "8bit":
                res = target.quantize_8bit()
            else:
                res = target.dequantize()
            response_system.model = target
            memory_engine.set_embedder(target.encode_text)
            return {
                "status": "ok",
                "result": res,
                "ann_quantized": target.is_quantized,
                "ann_quantization_config": target.quantization_config,
                "parameter_counts": target.get_parameter_counts(),
            }

    return await asyncio.to_thread(_apply_quant)


@app.post("/api/training/start")
async def training_start_endpoint(request: Request):
    """Starts training the Affective ANN on selected real-world datasets."""
    payload = await _read_json_object(request)
    epochs = _parse_int_field(payload, "epochs", 25)
    batch_size = _parse_int_field(payload, "batch_size", 16)
    batches_per_epoch = _parse_int_field(payload, "batches_per_epoch", 8)
    lr = _parse_float_field(payload, "lr", 0.0015)
    seed = _parse_int_field(payload, "seed", 42)

    sources = payload.get("sources", ['incidents', 'interactions', 'hacker_news', 'scraped_web', 'online_streaming', 'custom', 'feedback'])
    if not isinstance(sources, list) or not all(isinstance(item, str) for item in sources):
        raise HTTPException(status_code=400, detail="sources must be a list of dataset source names.")
    include_procedural = bool(payload.get("include_procedural", True))
    if not sources and not include_procedural:
        raise HTTPException(status_code=400, detail="Select at least one dataset source or enable procedural samples.")
    if not (1 <= epochs <= 10000 and 1 <= batch_size <= 512 and 1 <= batches_per_epoch <= 1000 and 0 < lr <= 1):
        raise HTTPException(status_code=400, detail="Training settings are outside the supported range.")

    try:
        success = training_engine.start_training_async(
            epochs=epochs,
            batch_size=batch_size,
            batches_per_epoch=batches_per_epoch,
            lr=lr,
            sources=sources,
            include_procedural=include_procedural,
            seed=seed
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not success:
        if training_engine.is_checkpoint_io_active():
            return JSONResponse(
                status_code=409,
                content={"status": "error", "message": "Checkpoint upload or Kaggle pull is in progress. Retry once it finishes."},
            )
        return JSONResponse(status_code=400, content={"status": "error", "message": "Training already in progress."})

    return {"status": "ok", "message": "Training initiated.", "config": payload}


@app.post("/api/training/stop")
async def training_stop_endpoint():
    """Requests a graceful stop and returns the actual worker state."""
    status = training_engine.stop_training()
    return {"status": "ok", "message": "Training stop signal dispatched.", "trainer_status": status}


@app.post("/api/training/reset")
async def training_reset_endpoint():
    """Resets training engine state back to idle if stuck."""
    try:
        status = training_engine.reset_engine()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"status": "ok", "message": "Trainer reset to idle.", "trainer_status": status}


# -------------------------------------------------------------
# REST ENDPOINTS: LOCAL TRANSFORMER STATUS
# -------------------------------------------------------------

@app.get("/api/training/neural/status")
async def neural_status_endpoint():
    """Returns current local Transformer language model status."""
    status = llm_bridge.get_transformer_status()
    return {
        "loaded": status["loaded"],
        "source": status.get("source"),
        "parameter_counts": status.get("parameter_counts"),
        "message": (
            "Local Transformer loaded"
            if status["loaded"]
            else "No local Transformer loaded — using Affective ANN / configured LLM backend"
        ),
    }


@app.post("/api/training/neural/train")
async def neural_train_endpoint(request: Request):
    """Legacy endpoint replaced by Stage 1 pre-training + Stage 2 LoRA fine-tuning scripts."""
    raise HTTPException(
        status_code=400,
        detail=(
            "Legacy RNN training has been replaced. Run `train_language_model.py` for pre-training "
            "and `finetune_lora.py` for LoRA fine-tuning."
        ),
    )


@app.post("/api/training/upload_checkpoint")
async def upload_checkpoint_endpoint(request: Request, file: UploadFile = File(...)):
    """Streams, validates (weights_only=True), migrates off-live, and atomically publishes an uploaded checkpoint."""
    dest_path = WORKSPACE_ROOT / "trained_dynamic_affective_ann.pt"
    upload_tmp_path: Optional[str] = None
    reserved = False
    handed_off = False
    try:
        raw_content_len = request.headers.get("content-length")
        if raw_content_len is not None:
            try:
                # Reject clearly oversized requests before reading the multipart body
                if int(raw_content_len) > MAX_UPLOAD_BYTES + (2 * 1024 * 1024):
                    raise HTTPException(status_code=413, detail="Uploaded checkpoint exceeds 256 MB limit.")
            except ValueError:
                pass
        if (
            training_engine.is_training
            or training_engine._starting
            or training_engine.is_checkpoint_io_active()
        ):
            raise HTTPException(
                status_code=409,
                detail="Cannot upload checkpoint while training or another checkpoint operation is running.",
            )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        total_bytes = 0
        with tempfile.NamedTemporaryFile(
            dir=str(dest_path.parent), prefix=".upload_", suffix=".pt.tmp", delete=False
        ) as tmp:
            upload_tmp_path = tmp.name
            while True:
                chunk = await file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413, detail="Uploaded checkpoint exceeds 256 MB limit."
                    )
                tmp.write(chunk)

        if total_bytes < 1000:
            raise HTTPException(
                status_code=400, detail="Uploaded file is too small to be a valid model checkpoint."
            )

        if not training_engine.try_acquire_checkpoint_io():
            raise HTTPException(
                status_code=409,
                detail="Cannot upload checkpoint while training or another checkpoint operation is running.",
            )
        reserved = True

        filename = file.filename
        staged_upload_path = upload_tmp_path

        # Worker owns reservation release and temp-file cleanup once scheduled, so even
        # HTTP request cancellation cannot release the reservation or delete files mid-publish.
        def _validate_publish_and_swap() -> Dict[str, Any]:
            migrated_tmp_path: Optional[str] = None
            leftover_upload: Optional[str] = staged_upload_path
            try:
                candidate = AffectiveANNModel(vocab_size=8192, embed_dim=128, hidden_dim=128).to(
                    behaviour_engine.device
                )
                raw_ckpt, migration = load_checkpoint(
                    candidate,
                    staged_upload_path,
                    device=behaviour_engine.device,
                    weights_only=True,
                )
                if int(migration.get("transferred_parameters", 0)) <= 0:
                    raise ValueError(
                        "Checkpoint contains zero compatible AffectiveANNModel parameters; "
                        "refusing to overwrite active weights."
                    )
                candidate.eval()
                if migration["architecture_changed"]:
                    fd, migrated_tmp_path = tempfile.mkstemp(
                        prefix=".migrated_", suffix=".pt.tmp", dir=str(dest_path.parent)
                    )
                    os.close(fd)
                    save_checkpoint(
                        model=candidate,
                        filepath=migrated_tmp_path,
                        epoch=raw_ckpt.get("epoch", 0) if isinstance(raw_ckpt, dict) else 0,
                        training_loss=(
                            raw_ckpt.get("final_loss", raw_ckpt.get("training_loss", 0.0))
                            if isinstance(raw_ckpt, dict)
                            else 0.0
                        ),
                        validation_metrics=(
                            raw_ckpt.get("validation_metrics", {}) if isinstance(raw_ckpt, dict) else {}
                        ),
                    )

                publish_source = migrated_tmp_path if migrated_tmp_path is not None else staged_upload_path
                os.replace(publish_source, dest_path)
                if publish_source == migrated_tmp_path:
                    migrated_tmp_path = None
                else:
                    leftover_upload = None

                with behaviour_engine._lock:
                    behaviour_engine.model = candidate
                    response_system.model = candidate
                    memory_engine.set_embedder(candidate.encode_text)

                return {
                    "status": "ok",
                    "message": f"Successfully imported '{filename}' ({total_bytes / 1024:.1f} KB). {migration['summary']}",
                    "migration": migration,
                    "parameter_counts": candidate.get_parameter_counts(),
                }
            finally:
                for leftover in (leftover_upload, migrated_tmp_path):
                    if leftover and os.path.exists(leftover):
                        try:
                            os.remove(leftover)
                        except OSError:
                            pass
                training_engine.release_checkpoint_io()

        loop = asyncio.get_running_loop()
        worker_future = loop.run_in_executor(None, _validate_publish_and_swap)
        worker_future.add_done_callback(_consume_detached_future_exception)
        handed_off = True
        return await asyncio.shield(worker_future)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Checkpoint rejected or invalid: {str(e)}")
    finally:
        if not handed_off:
            if upload_tmp_path and os.path.exists(upload_tmp_path):
                try:
                    os.remove(upload_tmp_path)
                except OSError:
                    pass
            if reserved:
                training_engine.release_checkpoint_io()


@app.get("/api/training/download/kaggle_script")
async def download_kaggle_script_endpoint():
    """Downloads standalone Python training script for Kaggle."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_train_script.py")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Kaggle script file not found.")
    return FileResponse(path, filename="kaggle_train_script.py", media_type="text/x-python")


@app.get("/api/training/download/kaggle_notebook")
async def download_kaggle_notebook_endpoint():
    """Downloads Jupyter Notebook for Kaggle."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_affective_trainer.ipynb")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Kaggle notebook file not found.")
    return FileResponse(path, filename="kaggle_affective_trainer.ipynb", media_type="application/x-ipynb+json")


# -------------------------------------------------------------
# REST ENDPOINTS: ZERO-DISK ONLINE & KAGGLE DATASET STREAMING
# -------------------------------------------------------------

@app.get("/api/streaming/presets")
async def streaming_presets_endpoint():
    """Returns curated list of zero-disk streaming datasets (Hugging Face, Kaggle, Web)."""
    engine = StreamingDatasetEngine.get_instance()
    return {"presets": engine.get_presets(), "active_stream_count": len(dataset_manager.streaming_samples)}


@app.post("/api/streaming/preview")
async def streaming_preview_endpoint(request: Request):
    """Fetches a lightweight preview of online samples without saving anything to disk."""
    payload = await _read_json_object(request)
    source_type = str(payload.get("source_type", "huggingface")).strip().lower()
    if source_type not in {"huggingface", "web_url", "kaggle"}:
        raise HTTPException(status_code=400, detail=f"Unsupported source_type: {source_type!r}")
    path = str(payload.get("path", "dair-ai/emotion")).strip()
    subset = payload.get("subset")
    limit = _parse_int_field(payload, "limit", 6, min_val=1, max_val=50)
    if source_type == "web_url":
        try:
            await asyncio.to_thread(validate_public_http_url, path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    engine = StreamingDatasetEngine.get_instance()
    samples = await asyncio.to_thread(
        engine.fetch_samples_streaming, source_type=source_type, path=path, subset=subset, limit=limit
    )
    return {"status": "ok", "source_type": source_type, "path": path, "preview_count": len(samples), "samples": samples}


@app.post("/api/streaming/ingest")
async def streaming_ingest_endpoint(request: Request):
    """Streams online samples directly into active RAM buffer for training without disk storage."""
    payload = await _read_json_object(request)
    source_type = str(payload.get("source_type", "huggingface")).strip().lower()
    if source_type not in {"huggingface", "web_url", "kaggle"}:
        raise HTTPException(status_code=400, detail=f"Unsupported source_type: {source_type!r}")
    path = str(payload.get("path", "dair-ai/emotion")).strip()
    subset = payload.get("subset")
    count = _parse_int_field(payload, "count", 150, min_val=1, max_val=1000)
    if source_type == "web_url":
        try:
            await asyncio.to_thread(validate_public_http_url, path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    new_samples = await asyncio.to_thread(
        dataset_manager.stream_online_dataset, source_type=source_type, path=path, subset=subset, limit=count
    )
    return {
        "status": "ok",
        "streamed_count": len(new_samples),
        "total_streaming_buffer": len(dataset_manager.streaming_samples),
        "samples": new_samples[:10]
    }


@app.post("/api/streaming/clear")
async def streaming_clear_endpoint():
    """Clears in-memory streamed dataset samples."""
    dataset_manager.clear_streaming_buffer()
    return {"status": "ok", "message": "Streaming memory buffer cleared."}


# -------------------------------------------------------------
# REST ENDPOINTS: KAGGLE CLOUD GPU INTEGRATION
# -------------------------------------------------------------

@app.get("/api/kaggle/auth_status")
async def kaggle_auth_status_endpoint():
    """Returns current Kaggle CLI authentication state."""
    runner = KaggleCloudRunner.get_instance()
    is_auth = await asyncio.to_thread(runner.is_authenticated)
    username = await asyncio.to_thread(runner.get_kaggle_username) if is_auth else None
    return {"authenticated": is_auth, "username": username}


@app.post("/api/kaggle/login")
async def kaggle_login_endpoint():
    """Launches Kaggle browser OAuth flow."""
    runner = KaggleCloudRunner.get_instance()
    return await asyncio.to_thread(runner.trigger_login)


@app.post("/api/kaggle/push")
async def kaggle_push_endpoint(request: Request):
    """Dispatches notebook to Kaggle for GPU execution."""
    payload = await _read_json_object(request, allow_empty=True)
    raw_username = payload.get("username")
    username: Optional[str] = None
    if raw_username is not None and str(raw_username).strip():
        try:
            username = validate_kaggle_username(str(raw_username))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    runner = KaggleCloudRunner.get_instance()
    try:
        return await asyncio.to_thread(runner.push_kernel, username=username)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/kaggle/status")
async def kaggle_status_endpoint(kernel_id: Optional[str] = None):
    """Polls Kaggle kernel execution state."""
    validated_id: Optional[str] = None
    if kernel_id is not None and str(kernel_id).strip():
        try:
            validated_id = validate_kaggle_kernel_id(str(kernel_id))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    runner = KaggleCloudRunner.get_instance()
    try:
        return await asyncio.to_thread(runner.get_status, kernel_id=validated_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/kaggle/pull")
async def kaggle_pull_endpoint(request: Request):
    """Pulls trained model weights from Kaggle output and hot-reloads them under exclusive reservation."""
    payload = await _read_json_object(request, allow_empty=True)
    raw_kernel_id = payload.get("kernel_id")
    kernel_id: Optional[str] = None
    if raw_kernel_id is not None and str(raw_kernel_id).strip():
        try:
            kernel_id = validate_kaggle_kernel_id(str(raw_kernel_id))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    if not training_engine.try_acquire_checkpoint_io():
        raise HTTPException(
            status_code=409,
            detail="Cannot pull Kaggle checkpoint while training or another checkpoint operation is running.",
        )

    handed_off = False
    try:
        runner = KaggleCloudRunner.get_instance()

        def _pull_and_hot_reload() -> Dict[str, Any]:
            try:
                res = runner.pull_checkpoint(kernel_id=kernel_id)
                if res.get("status") == "ok":
                    try:
                        with behaviour_engine._lock:
                            behaviour_engine.reload_weights()
                            response_system.model = behaviour_engine.model
                            memory_engine.set_embedder(behaviour_engine.model.encode_text)
                        res["hot_reload"] = "success"
                        res["message"] += " Live model hot-reloaded with Kaggle trained weights!"
                    except Exception as e:
                        res["hot_reload"] = f"Warning: {e}"
                return res
            finally:
                training_engine.release_checkpoint_io()

        loop = asyncio.get_running_loop()
        worker_future = loop.run_in_executor(None, _pull_and_hot_reload)
        worker_future.add_done_callback(_consume_detached_future_exception)
        handed_off = True
        try:
            return await asyncio.shield(worker_future)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    finally:
        if not handed_off:
            training_engine.release_checkpoint_io()


# -------------------------------------------------------------
# REST ENDPOINTS: INCIDENT STRESS SIMULATOR
# -------------------------------------------------------------

@app.get("/api/incidents")
async def list_incidents_endpoint():
    """Returns all available real-world incident simulations."""
    return {"incidents": REAL_INCIDENT_TIMELINES}


@app.post("/api/incidents/step")
async def incident_step_endpoint(request: Request):
    """Processes a single event from an incident through the unified affective pipeline."""
    payload = await _read_json_object(request)
    event_text = str(payload.get("text", "")).strip()
    incident_name = str(payload.get("incident_name", "")).strip()
    if not event_text:
        raise HTTPException(status_code=400, detail="Event text cannot be empty")
    user_key, conversation_id = _normalize_session_scope(
        payload.get("user_key"),
        payload.get("conversation_id"),
        default_user="local_user",
        default_conversation="incident_sim",
    )

    msg = f"[{incident_name}] {event_text}" if incident_name else event_text
    turn_result = await asyncio.to_thread(
        unified_system.chat,
        user_message=msg,
        conversation_id=conversation_id,
        user_key=user_key,
    )
    _sync_response_facade(user_key=user_key, conversation_id=conversation_id)
    telemetry = await asyncio.to_thread(
        behaviour_engine.get_affective_telemetry,
        user_key=user_key,
        conversation_id=conversation_id,
    )
    await broadcaster.broadcast_telemetry(
        telemetry, user_key=user_key, conversation_id=conversation_id
    )
    return turn_result


# -------------------------------------------------------------
# REST ENDPOINTS: LLM BACKEND CONFIGURATION
# -------------------------------------------------------------

@app.get("/api/llm/config")
async def get_llm_config_endpoint(
    user_key: Optional[str] = None,
    conversation_id: Optional[str] = None,
):
    """Returns active LLM backend configuration and dynamic system prompt for the active session."""
    uk, cid = _normalize_session_scope(user_key, conversation_id)
    telemetry = await asyncio.to_thread(
        behaviour_engine.get_affective_telemetry,
        user_key=uk,
        conversation_id=cid,
    )
    system_prompt = llm_bridge.build_affective_system_prompt(
        detected_emotion=telemetry.get("last_emotion", "CALM_EQUILIBRIUM"),
        h_state=telemetry["h_state"],
        cognitive_steering=telemetry["cognitive_steering"]
    )
    return {
        "config": llm_bridge.get_config(),
        "preview_system_prompt": system_prompt
    }


@app.post("/api/llm/config")
async def set_llm_config_endpoint(request: Request):
    """Updates active LLM backend settings (Builtin / Ollama / OpenAI / Local Transformer)."""
    payload = await _read_json_object(request)
    sanitized = dict(payload)
    for key in ("transformer_checkpoint_path", "transformer_lora_path"):
        raw_val = str(sanitized.get(key) or "").strip()
        if raw_val:
            sanitized[key] = str(_resolve_confined_path(raw_val, WORKSPACE_ROOT, key))
        elif key in sanitized:
            sanitized[key] = ""
    try:
        await asyncio.to_thread(llm_bridge.save_config, sanitized)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"status": "ok", "message": "Configuration saved.", "config": llm_bridge.get_config()}


# -------------------------------------------------------------
# REST ENDPOINTS: 4-COMPONENT ARCHITECTURE (MEMORY / BEHAVIOUR / FEEDBACK)
# -------------------------------------------------------------

@app.get("/api/architecture/overview")
async def architecture_overview_endpoint(
    user_key: Optional[str] = None,
    conversation_id: Optional[str] = None,
):
    """Returns unified status across all 4 architectural components for the active session."""
    uk, cid = _normalize_session_scope(user_key, conversation_id)
    mem_stats, beh_status, fb_stats = await asyncio.gather(
        asyncio.to_thread(memory_engine.get_stats),
        asyncio.to_thread(behaviour_engine.get_status, uk, cid),
        asyncio.to_thread(feedback_engine.get_statistics),
    )
    return {
        "status": "ok",
        "1_core_transformer": {
            "spec": _build_transformer_spec(),
            "runtime": llm_bridge.get_transformer_status(),
        },
        "2_memory_engine": mem_stats,
        "3_behaviour_engine": beh_status,
        "4_feedback_engine": fb_stats,
    }


@app.get("/api/memory/preferences")
async def get_memory_preferences_endpoint(user_key: str = "local_user"):
    prefs = await asyncio.to_thread(memory_engine.get_preferences, user_key)
    return {"status": "ok", "user_key": user_key, "preferences": prefs}


@app.post("/api/memory/preferences")
async def set_memory_preferences_endpoint(request: Request):
    payload = await _read_json_object(request)
    user_key = str(payload.get("user_key", "local_user"))
    pref_key = str(payload.get("pref_key", "")).strip()
    pref_value = str(payload.get("pref_value", "")).strip()
    category = str(payload.get("category", "general"))
    try:
        res = await asyncio.to_thread(
            memory_engine.set_preference, user_key, pref_key, pref_value, category=category
        )
        return {"status": "ok", "preference": res}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/memory/list")
async def list_memories_endpoint(user_key: str = "local_user", limit: int = 50):
    safe_limit = _clamp_limit(limit, default=50, max_limit=500)
    mems = await asyncio.to_thread(memory_engine.list_memories, user_key, limit=safe_limit)
    return {"status": "ok", "memories": mems}


@app.post("/api/memory/remember")
async def remember_endpoint(request: Request):
    payload = await _read_json_object(request)
    user_key = str(payload.get("user_key", "local_user"))
    conversation_id = str(payload.get("conversation_id", "default"))
    content = str(payload.get("content", "")).strip()
    category = str(payload.get("category", "fact"))
    importance = _parse_float_field(payload, "importance", 0.6, min_val=0.0, max_val=1.0)
    sess_emo, _ = await asyncio.to_thread(_resolve_session_affect, user_key, conversation_id)
    try:
        mem_id = await asyncio.to_thread(
            memory_engine.remember,
            user_key=user_key,
            content=content,
            category=category,
            importance=importance,
            emotion=sess_emo,
        )
        return {"status": "ok", "id": mem_id}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/memory/retrieve")
async def retrieve_memory_endpoint(request: Request):
    payload = await _read_json_object(request)
    user_key = str(payload.get("user_key", "local_user"))
    conversation_id = str(payload.get("conversation_id", "default"))
    query = str(payload.get("query", "")).strip()
    limit = _parse_int_field(payload, "limit", 5, min_val=1, max_val=500)
    sess_emo, _ = await asyncio.to_thread(_resolve_session_affect, user_key, conversation_id)
    mems = await asyncio.to_thread(
        memory_engine.retrieve_memories,
        user_key,
        query,
        limit=limit,
        current_emotion=sess_emo,
    )
    return {"status": "ok", "memories": mems}


@app.get("/api/behaviour/status")
async def behaviour_status_endpoint(
    user_key: Optional[str] = None,
    conversation_id: Optional[str] = None,
):
    uk, cid = _normalize_session_scope(user_key, conversation_id)
    beh = await asyncio.to_thread(behaviour_engine.get_status, uk, cid)
    return {"status": "ok", "behaviour": beh}


@app.post("/api/behaviour/style")
async def behaviour_style_endpoint(request: Request):
    payload = await _read_json_object(request)
    style = str(payload.get("style", "")).strip()
    try:
        active = behaviour_engine.set_style(style)
        return {"status": "ok", "default_style": active}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/feedback/preference")
async def feedback_preference_endpoint(request: Request):
    payload = await _read_json_object(request)
    user_key = str(payload.get("user_key", "local_user"))
    conversation_id = str(payload.get("conversation_id", "default"))
    rating = _parse_int_field(payload, "rating", 1)
    sess_emo, sess_h = await asyncio.to_thread(_resolve_session_affect, user_key, conversation_id)
    try:
        rec = await asyncio.to_thread(
            feedback_engine.record_preference_pair,
            prompt=str(payload.get("prompt", "")),
            preferred_response=str(payload.get("preferred_response", "")),
            rejected_response=str(payload.get("rejected_response", "")),
            rating=rating,
            conversation_id=conversation_id,
            user_key=user_key,
            detected_emotion=payload.get("detected_emotion") or sess_emo,
            corrected_emotion=payload.get("corrected_emotion"),
            h_state=payload.get("h_state") or sess_h,
        )
        return {"status": "ok", "record": rec}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/feedback/list")
async def feedback_list_endpoint(status: Optional[str] = None, limit: int = 100):
    safe_limit = _clamp_limit(limit, default=100, max_limit=500)
    stats, records = await asyncio.gather(
        asyncio.to_thread(feedback_engine.get_statistics),
        asyncio.to_thread(feedback_engine.list_feedback, status=status, limit=safe_limit),
    )
    return {
        "status": "ok",
        "stats": stats,
        "records": records,
    }


@app.post("/api/feedback/approve")
async def feedback_approve_endpoint(request: Request):
    payload = await _read_json_object(request)
    fid = _parse_int_field(payload, "id", 0)
    ok = await asyncio.to_thread(feedback_engine.approve_feedback, fid)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Feedback record {fid} not found")
    return {"status": "ok", "id": fid}


@app.post("/api/feedback/export")
async def feedback_export_endpoint(request: Request):
    payload = await _read_json_object(request, allow_empty=True)
    raw_out = str(payload.get("output_path") or "data/exports/feedback_sft.jsonl").strip()
    if not raw_out:
        raise HTTPException(status_code=400, detail="output_path must be non-empty.")
    raw_candidate = Path(raw_out)
    raw_full = raw_candidate if raw_candidate.is_absolute() else (WORKSPACE_ROOT / raw_candidate)
    if raw_full.is_symlink():
        raise HTTPException(status_code=400, detail="output_path must not be a symlink.")
    safe_out = _resolve_confined_path(raw_out, DATA_EXPORT_DIR, "output_path")
    if safe_out.suffix.lower() != ".jsonl":
        raise HTTPException(status_code=400, detail="output_path must have a .jsonl extension.")
    if safe_out.exists() and (safe_out.is_dir() or safe_out.is_symlink()):
        raise HTTPException(status_code=400, detail="output_path must refer to a regular .jsonl file.")
    approved_only = bool(payload.get("approved_only", True))
    count = await asyncio.to_thread(
        feedback_engine.export_sft_jsonl, safe_out, approved_only=approved_only
    )
    return {"status": "ok", "exported": count, "output_path": str(safe_out)}


# -------------------------------------------------------------
# WEBSOCKET ENDPOINTS
# -------------------------------------------------------------

@app.websocket("/ws/training")
async def ws_training_endpoint(websocket: WebSocket):
    if not _is_allowed_ws_origin(websocket):
        await websocket.close(code=1008)
        return
    await broadcaster.connect_training(websocket)
    try:
        # Send current status through the locked broadcaster helper; abort if initial send fails
        sent = await broadcaster.send_to_socket(
            broadcaster.training_sockets, websocket, training_engine.get_status()
        )
        if not sent:
            return
        while True:
            await websocket.receive_text()
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        broadcaster.disconnect_training(websocket)


@app.websocket("/ws/telemetry")
async def ws_telemetry_endpoint(
    websocket: WebSocket,
    user_key: Optional[str] = None,
    conversation_id: Optional[str] = None,
):
    if not _is_allowed_ws_origin(websocket):
        await websocket.close(code=1008)
        return
    uk, cid = _normalize_session_scope(user_key, conversation_id)
    await broadcaster.connect_telemetry(websocket, user_key=uk, conversation_id=cid)
    try:
        telemetry = await asyncio.to_thread(
            behaviour_engine.get_affective_telemetry,
            user_key=uk,
            conversation_id=cid,
        )
        sent = await broadcaster.send_to_socket(
            broadcaster.telemetry_sockets, websocket, telemetry
        )
        if not sent:
            return
        while True:
            await websocket.receive_text()
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        broadcaster.disconnect_telemetry(websocket)


# -------------------------------------------------------------
# EMBEDDED WEB UI HTML INTERFACE
# -------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Serves the complete Single Page Application (SPA) Web UI."""
    # Check if external HTML template file exists, otherwise load embedded HTML
    template_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui_template.html")
    if os.path.exists(template_path):
        with open(template_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Affective LLM UI Template Missing</h1>"


if __name__ == "__main__":
    uvicorn.run("web_ui_app:app", host="127.0.0.1", port=8000, reload=False)
