"""
Affective LLM Web Application Server
FastAPI + WebSockets server providing live conversational chat, real-time 8-neurochemical telemetry,
real-world dataset management, interactive incident stress simulation, and live training streaming.
"""

import os
import sys
import json
import time
import asyncio
import shutil
import torch
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from affective_response_system import AffectiveResponseSystem, RECEPTOR_NAMES
from enhanced_dataset_manager import EnhancedDatasetManager
from enhanced_training_engine import EnhancedTrainingEngine
from streaming_dataset_engine import StreamingDatasetEngine
from kaggle_cloud_runner import KaggleCloudRunner
from llm_steering_bridge import LLMSteeringBridge
from memory_engine import MemoryEngine
from behaviour_engine import BehaviourEngine
from feedback_engine import FeedbackEngine
from real_world_datasets import REAL_INCIDENT_TIMELINES, EMOTION_LABEL_MAP
from affective_ann_core import (
    EMOTION_NAMES,
    CHECKPOINT_FORMAT_VERSION,
    get_device,
    load_checkpoint,
    save_checkpoint
)

app = FastAPI(title="Affective LLM Neural System & Training Studio", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize singletons
response_system = AffectiveResponseSystem()
dataset_manager = EnhancedDatasetManager.get_instance()
training_engine = EnhancedTrainingEngine.get_instance()
llm_bridge = LLMSteeringBridge.get_instance()
memory_engine = MemoryEngine()
behaviour_engine = BehaviourEngine(affective_model=response_system.model)
feedback_engine = FeedbackEngine()

# Link training engine to response system for hot-reloading
training_engine.set_hot_reload_target(response_system)

# WebSocket connection managers
class WebSocketBroadcaster:
    def __init__(self):
        self.training_sockets: List[WebSocket] = []
        self.telemetry_sockets: List[WebSocket] = []

    async def connect_training(self, websocket: WebSocket):
        await websocket.accept()
        self.training_sockets.append(websocket)

    def disconnect_training(self, websocket: WebSocket):
        if websocket in self.training_sockets:
            self.training_sockets.remove(websocket)

    async def broadcast_training(self, data: Dict[str, Any]):
        for ws in list(self.training_sockets):
            try:
                await ws.send_json(data)
            except Exception:
                self.disconnect_training(ws)

    async def connect_telemetry(self, websocket: WebSocket):
        await websocket.accept()
        self.telemetry_sockets.append(websocket)

    def disconnect_telemetry(self, websocket: WebSocket):
        if websocket in self.telemetry_sockets:
            self.telemetry_sockets.remove(websocket)

    async def broadcast_telemetry(self, data: Dict[str, Any]):
        for ws in list(self.telemetry_sockets):
            try:
                await ws.send_json(data)
            except Exception:
                self.disconnect_telemetry(ws)

broadcaster = WebSocketBroadcaster()

# Background event loop helper for syncing thread events with async WebSockets
_event_loop = None

def training_step_callback(update_dict: Dict[str, Any]):
    global _event_loop
    if _event_loop and _event_loop.is_running():
        asyncio.run_coroutine_threadsafe(broadcaster.broadcast_training(update_dict), _event_loop)

training_engine.register_callback(training_step_callback)


# -------------------------------------------------------------
# REST ENDPOINTS: CHAT & STATE
# -------------------------------------------------------------

@app.post("/api/chat")
async def chat_endpoint(request: Request):
    """Processes a conversational turn through the affective ANN and SIMD assembly engine."""
    payload = await request.json()
    message = payload.get("message", "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="Empty message")

    turn_result = response_system.process_user_turn(message)
    # Broadcast updated telemetry to connected clients
    await broadcaster.broadcast_telemetry(response_system.get_telemetry())
    return turn_result


@app.get("/api/state")
async def get_state_endpoint():
    """Returns current live 8-receptor state and cognitive parameters."""
    return response_system.get_telemetry()


@app.post("/api/reset")
async def reset_endpoint():
    """Resets the 8 receptors to homeostatic equilibrium."""
    response_system.reset_to_homeostasis()
    telemetry = response_system.get_telemetry()
    await broadcaster.broadcast_telemetry(telemetry)
    return {"status": "ok", "message": "Reset to homeostatic equilibrium.", "state": telemetry}


@app.post("/api/inject")
async def inject_endpoint(request: Request):
    """Manually perturbs 8-neurochemical state with stimulus deltas."""
    payload = await request.json()
    deltas = payload.get("deltas", {})
    updated = response_system.inject_stimulus(deltas)
    await broadcaster.broadcast_telemetry(updated)
    return {"status": "ok", "state": updated}


# -------------------------------------------------------------
# REST ENDPOINTS: DATASETS & SCRAPING
# -------------------------------------------------------------

@app.get("/api/datasets/stats")
async def datasets_stats_endpoint():
    """Returns real-world dataset counts and category distribution."""
    return dataset_manager.get_statistics()


@app.get("/api/datasets/samples")
async def datasets_samples_endpoint(source: Optional[str] = None, limit: int = 50):
    """Returns dataset samples filtered by source."""
    sources_filter = [source] if source else None
    samples = dataset_manager.get_combined_dataset(sources_filter)
    return {"total": len(samples), "samples": samples[:limit]}


@app.post("/api/datasets/scrape")
async def scrape_url_endpoint(request: Request):
    """Scrapes clean text paragraphs from any website URL and extracts affective data."""
    payload = await request.json()
    url = payload.get("url", "").strip()
    max_p = int(payload.get("max_paragraphs", 10))
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")

    samples = dataset_manager.scrape_url(url, max_paragraphs=max_p)
    return {"status": "ok", "scraped_count": len(samples), "samples": samples}


@app.post("/api/datasets/fetch_hn")
async def fetch_hn_endpoint(request: Request):
    """Fetches live top stories from Hacker News Firebase API."""
    payload = await request.json()
    limit = int(payload.get("limit", 15))
    items = dataset_manager.fetch_hacker_news(limit=limit)
    return {"status": "ok", "fetched_count": len(items), "samples": items}


@app.post("/api/datasets/add_sample")
async def add_sample_endpoint(request: Request):
    """Adds a custom user sample to the training corpus."""
    payload = await request.json()
    text = payload.get("text", "").strip()
    emotion = payload.get("emotion", "CALM_EQUILIBRIUM")
    threat = float(payload.get("threat", 0.1))
    reward = float(payload.get("reward", 0.5))
    source = payload.get("source", "Custom User Sample")

    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    sample = dataset_manager.add_custom_sample(text, emotion, threat, reward, source)
    return {"status": "ok", "sample": sample}


@app.post("/api/feedback")
async def feedback_endpoint(request: Request):
    """Records reinforcement feedback or emotion corrections from interactive chat."""
    payload = await request.json()
    turn_id = payload.get("turn_id", 0)
    user_message = payload.get("user_message", "")
    response_text = payload.get("response_text", "")
    detected_emotion = payload.get("detected_emotion", "")
    corrected_emotion = payload.get("corrected_emotion")
    is_positive = bool(payload.get("is_positive", True))

    entry = dataset_manager.record_feedback(
        turn_id=turn_id,
        user_message=user_message,
        response_text=response_text,
        detected_emotion=detected_emotion,
        corrected_emotion=corrected_emotion,
        is_positive=is_positive
    )
    fb_record = None
    if user_message.strip() and response_text.strip():
        fb_record = feedback_engine.record_rating(
            prompt=user_message,
            response=response_text,
            rating=1 if is_positive else -1,
            is_positive=is_positive,
            detected_emotion=detected_emotion,
            corrected_emotion=corrected_emotion,
            h_state=response_system.h.tolist(),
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
    body = await request.body()
    payload = json.loads(body) if body else {}
    preset = str(payload.get("preset", "sweet_spot"))
    vocab_size = int(payload["vocab_size"]) if payload.get("vocab_size") is not None else None
    max_seq_len = int(payload["max_seq_len"]) if payload.get("max_seq_len") is not None else None
    checkpoint_path = payload.get("checkpoint_path") or None
    lora_path = payload.get("lora_path") or None
    try:
        status = llm_bridge.load_transformer_model(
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
    except MemoryError as exc:
        raise HTTPException(status_code=507, detail=str(exc))


@app.post("/api/model/transformer/generate")
async def model_transformer_generate_endpoint(request: Request):
    """Generates text using the currently loaded Causal Transformer model."""
    payload = await request.json()
    prompt = str(payload.get("prompt", "")).strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required.")
    max_new_tokens = int(payload.get("max_new_tokens", 64))
    temperature = float(payload.get("temperature", 0.8))
    top_k = int(payload.get("top_k", 40))
    top_p = float(payload.get("top_p", 0.92))
    try:
        text = llm_bridge.generate_transformer_text(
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
    return {"status": "ok", "runtime": llm_bridge.unload_transformer_model()}


@app.post("/api/model/ann/quantize")
async def model_ann_quantize_endpoint(request: Request):
    """Switches AffectiveANNModel linear layers between 4bit, 8bit, and fp32."""
    payload = await request.json()
    mode = str(payload.get("mode", "")).strip().lower()
    if mode == "4bit":
        res = response_system.model.quantize_4bit()
    elif mode == "8bit":
        res = response_system.model.quantize_8bit()
    elif mode in ("fp32", "none", "dequantize"):
        res = response_system.model.dequantize()
    else:
        raise HTTPException(status_code=400, detail="mode must be '4bit', '8bit', or 'fp32'")
    return {
        "status": "ok",
        "result": res,
        "ann_quantized": response_system.model.is_quantized,
        "ann_quantization_config": response_system.model.quantization_config,
        "parameter_counts": response_system.model.get_parameter_counts(),
    }


@app.post("/api/training/start")
async def training_start_endpoint(request: Request):
    """Starts training the Affective ANN on selected real-world datasets."""
    payload = await request.json()
    try:
        epochs = int(payload.get("epochs", 25))
        batch_size = int(payload.get("batch_size", 16))
        batches_per_epoch = int(payload.get("batches_per_epoch", 8))
        lr = float(payload.get("lr", 0.0015))
        seed = int(payload.get("seed", 42))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Training settings must be valid numbers.")

    sources = payload.get("sources", ['incidents', 'interactions', 'hacker_news', 'online_streaming', 'custom', 'feedback'])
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
async def upload_checkpoint_endpoint(file: UploadFile = File(...)):
    """Receives a trained model checkpoint (.pt) from Kaggle or local training, safely migrates it, and hot-reloads it immediately."""
    try:
        dest_path = "trained_dynamic_affective_ann.pt"
        contents = await file.read()
        if len(contents) < 1000:
            raise HTTPException(status_code=400, detail="Uploaded file is too small to be a valid model checkpoint.")
        
        with open(dest_path, "wb") as f:
            f.write(contents)

        # Migrate and hot-reload the live response system
        raw_ckpt, migration = load_checkpoint(response_system.model, dest_path, device=response_system.device)
        response_system.model.eval()

        # If architecture migration was performed, save upgraded model in v2.0 format
        if migration["architecture_changed"]:
            save_checkpoint(
                model=response_system.model,
                filepath=dest_path,
                epoch=raw_ckpt.get("epoch", 0) if isinstance(raw_ckpt, dict) else 0,
                training_loss=raw_ckpt.get("final_loss", raw_ckpt.get("training_loss", 0.0)) if isinstance(raw_ckpt, dict) else 0.0,
                validation_metrics=raw_ckpt.get("validation_metrics", {}) if isinstance(raw_ckpt, dict) else {}
            )

        param_counts = response_system.model.get_parameter_counts()
        return {
            "status": "ok",
            "message": f"Successfully imported '{file.filename}' ({len(contents) / 1024:.1f} KB). {migration['summary']}",
            "migration": migration,
            "parameter_counts": param_counts
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Checkpoint import failed: {str(e)}")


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
    payload = await request.json()
    source_type = payload.get("source_type", "huggingface")
    path = payload.get("path", "dair-ai/emotion").strip()
    subset = payload.get("subset")
    limit = int(payload.get("limit", 6))

    engine = StreamingDatasetEngine.get_instance()
    samples = engine.fetch_samples_streaming(source_type=source_type, path=path, subset=subset, limit=limit)
    return {"status": "ok", "source_type": source_type, "path": path, "preview_count": len(samples), "samples": samples}


@app.post("/api/streaming/ingest")
async def streaming_ingest_endpoint(request: Request):
    """Streams online samples directly into active RAM buffer for training without disk storage."""
    payload = await request.json()
    source_type = payload.get("source_type", "huggingface")
    path = payload.get("path", "dair-ai/emotion").strip()
    subset = payload.get("subset")
    count = int(payload.get("count", 150))

    new_samples = dataset_manager.stream_online_dataset(source_type=source_type, path=path, subset=subset, limit=count)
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
    is_auth = runner.is_authenticated()
    username = runner.get_kaggle_username() if is_auth else None
    return {"authenticated": is_auth, "username": username}


@app.post("/api/kaggle/login")
async def kaggle_login_endpoint():
    """Launches Kaggle browser OAuth flow."""
    runner = KaggleCloudRunner.get_instance()
    res = runner.trigger_login()
    return res


@app.post("/api/kaggle/push")
async def kaggle_push_endpoint(request: Request):
    """Dispatches notebook to Kaggle for GPU execution."""
    payload = await request.json() if (await request.body()) else {}
    username = payload.get("username")
    runner = KaggleCloudRunner.get_instance()
    res = runner.push_kernel(username=username)
    return res


@app.get("/api/kaggle/status")
async def kaggle_status_endpoint(kernel_id: Optional[str] = None):
    """Polls Kaggle kernel execution state."""
    runner = KaggleCloudRunner.get_instance()
    res = runner.get_status(kernel_id=kernel_id)
    return res


@app.post("/api/kaggle/pull")
async def kaggle_pull_endpoint(request: Request):
    """Pulls trained model weights from Kaggle output and hot-reloads them."""
    payload = await request.json() if (await request.body()) else {}
    kernel_id = payload.get("kernel_id")
    runner = KaggleCloudRunner.get_instance()
    res = runner.pull_checkpoint(kernel_id=kernel_id)
    if res.get("status") == "ok":
        try:
            response_system.load_model_weights()
            res["hot_reload"] = "success"
            res["message"] += " Live model hot-reloaded with Kaggle trained weights!"
        except Exception as e:
            res["hot_reload"] = f"Warning: {e}"
    return res


# -------------------------------------------------------------
# REST ENDPOINTS: INCIDENT STRESS SIMULATOR
# -------------------------------------------------------------

@app.get("/api/incidents")
async def list_incidents_endpoint():
    """Returns all available real-world incident simulations."""
    return {"incidents": REAL_INCIDENT_TIMELINES}


@app.post("/api/incidents/step")
async def incident_step_endpoint(request: Request):
    """Processes a single event from an incident through the affective LLM."""
    payload = await request.json()
    event_text = payload.get("text", "")
    incident_name = payload.get("incident_name", "")
    
    msg = f"[{incident_name}] {event_text}"
    turn_result = response_system.process_user_turn(msg)
    await broadcaster.broadcast_telemetry(response_system.get_telemetry())
    return turn_result


# -------------------------------------------------------------
# REST ENDPOINTS: LLM BACKEND CONFIGURATION
# -------------------------------------------------------------

@app.get("/api/llm/config")
async def get_llm_config_endpoint():
    """Returns active LLM backend configuration and dynamic system prompt."""
    telemetry = response_system.get_telemetry()
    system_prompt = llm_bridge.build_affective_system_prompt(
        detected_emotion="CALM_EQUILIBRIUM",
        h_state=telemetry["h_state"],
        cognitive_steering=telemetry["cognitive_steering"]
    )
    return {
        "config": llm_bridge.get_config(),
        "preview_system_prompt": system_prompt
    }


@app.post("/api/llm/config")
async def set_llm_config_endpoint(request: Request):
    """Updates active LLM backend settings (Ollama / OpenAI / Builtin)."""
    payload = await request.json()
    llm_bridge.save_config(payload)
    return {"status": "ok", "message": "Configuration saved.", "config": llm_bridge.get_config()}


# -------------------------------------------------------------
# REST ENDPOINTS: 4-COMPONENT ARCHITECTURE (MEMORY / BEHAVIOUR / FEEDBACK)
# -------------------------------------------------------------

@app.get("/api/architecture/overview")
async def architecture_overview_endpoint():
    """Returns unified status across all 4 architectural components."""
    return {
        "status": "ok",
        "1_core_transformer": {
            "spec": _build_transformer_spec(),
            "runtime": llm_bridge.get_transformer_status(),
        },
        "2_memory_engine": memory_engine.get_stats(),
        "3_behaviour_engine": behaviour_engine.get_status(),
        "4_feedback_engine": feedback_engine.get_statistics(),
    }


@app.get("/api/memory/preferences")
async def get_memory_preferences_endpoint(user_key: str = "local_user"):
    return {"status": "ok", "user_key": user_key, "preferences": memory_engine.get_preferences(user_key)}


@app.post("/api/memory/preferences")
async def set_memory_preferences_endpoint(request: Request):
    payload = await request.json()
    user_key = str(payload.get("user_key", "local_user"))
    pref_key = str(payload.get("pref_key", "")).strip()
    pref_value = str(payload.get("pref_value", "")).strip()
    category = str(payload.get("category", "general"))
    try:
        res = memory_engine.set_preference(user_key, pref_key, pref_value, category=category)
        return {"status": "ok", "preference": res}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/memory/list")
async def list_memories_endpoint(user_key: str = "local_user", limit: int = 50):
    return {"status": "ok", "memories": memory_engine.list_memories(user_key, limit=limit)}


@app.post("/api/memory/remember")
async def remember_endpoint(request: Request):
    payload = await request.json()
    user_key = str(payload.get("user_key", "local_user"))
    content = str(payload.get("content", "")).strip()
    category = str(payload.get("category", "fact"))
    importance = float(payload.get("importance", 0.6))
    try:
        mem_id = memory_engine.remember(
            user_key=user_key,
            content=content,
            category=category,
            importance=importance,
            emotion=behaviour_engine.last_emotion,
        )
        return {"status": "ok", "id": mem_id}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/memory/retrieve")
async def retrieve_memory_endpoint(request: Request):
    payload = await request.json()
    user_key = str(payload.get("user_key", "local_user"))
    query = str(payload.get("query", "")).strip()
    limit = int(payload.get("limit", 5))
    return {
        "status": "ok",
        "memories": memory_engine.retrieve_memories(
            user_key, query, limit=limit, current_emotion=behaviour_engine.last_emotion
        ),
    }


@app.get("/api/behaviour/status")
async def behaviour_status_endpoint():
    return {"status": "ok", "behaviour": behaviour_engine.get_status()}


@app.post("/api/behaviour/style")
async def behaviour_style_endpoint(request: Request):
    payload = await request.json()
    style = str(payload.get("style", "")).strip()
    try:
        active = behaviour_engine.set_style(style)
        return {"status": "ok", "default_style": active}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/feedback/preference")
async def feedback_preference_endpoint(request: Request):
    payload = await request.json()
    try:
        rec = feedback_engine.record_preference_pair(
            prompt=str(payload.get("prompt", "")),
            preferred_response=str(payload.get("preferred_response", "")),
            rejected_response=str(payload.get("rejected_response", "")),
            rating=int(payload.get("rating", 1)),
            conversation_id=str(payload.get("conversation_id", "default")),
            user_key=str(payload.get("user_key", "local_user")),
            detected_emotion=payload.get("detected_emotion") or behaviour_engine.last_emotion,
            corrected_emotion=payload.get("corrected_emotion"),
            h_state=payload.get("h_state") or response_system.h.tolist(),
        )
        return {"status": "ok", "record": rec}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/feedback/list")
async def feedback_list_endpoint(status: Optional[str] = None, limit: int = 100):
    return {
        "status": "ok",
        "stats": feedback_engine.get_statistics(),
        "records": feedback_engine.list_feedback(status=status, limit=limit),
    }


@app.post("/api/feedback/approve")
async def feedback_approve_endpoint(request: Request):
    payload = await request.json()
    fid = int(payload.get("id", 0))
    if not feedback_engine.approve_feedback(fid):
        raise HTTPException(status_code=404, detail=f"Feedback record {fid} not found")
    return {"status": "ok", "id": fid}


@app.post("/api/feedback/export")
async def feedback_export_endpoint(request: Request):
    payload = await request.json()
    out_path = str(payload.get("output_path", "data/feedback_sft.jsonl"))
    approved_only = bool(payload.get("approved_only", True))
    count = feedback_engine.export_sft_jsonl(out_path, approved_only=approved_only)
    return {"status": "ok", "exported": count, "output_path": out_path}


# -------------------------------------------------------------
# WEBSOCKET ENDPOINTS
# -------------------------------------------------------------

@app.websocket("/ws/training")
async def ws_training_endpoint(websocket: WebSocket):
    await broadcaster.connect_training(websocket)
    try:
        # Send current status immediately upon connection
        await websocket.send_json(training_engine.get_status())
        while True:
            await websocket.receive_text()
    except (WebSocketDisconnect, Exception):
        broadcaster.disconnect_training(websocket)


@app.websocket("/ws/telemetry")
async def ws_telemetry_endpoint(websocket: WebSocket):
    await broadcaster.connect_telemetry(websocket)
    try:
        await websocket.send_json(response_system.get_telemetry())
        while True:
            await websocket.receive_text()
    except (WebSocketDisconnect, Exception):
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


@app.on_event("startup")
async def on_startup():
    global _event_loop
    _event_loop = asyncio.get_running_loop()
    print("[Server] Affective LLM Web App initialized successfully.")


if __name__ == "__main__":
    uvicorn.run("web_ui_app:app", host="127.0.0.1", port=8000, reload=False)
