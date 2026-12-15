# TRYING_AGI: 4-Component Affective Transformer & Web Studio

A modular 4-component AI platform combining a **Causal Decoder-Only Transformer with built-in LoRA**, **SQLite Hybrid Memory Engine**, **v3.0 Transformer Affective ANN (`AffectiveANNModel`) + 8-Receptor ODE Behaviour Engine**, and **Human-Governed Feedback Engine**, served through a real-time FastAPI Web Studio.

---

## Quick Start: Launch the Web Studio

1. Open this project folder in VS Code or a terminal (Python 3.10+).
2. Install dependencies and launch the server:

```bash
python -m pip install -r requirements.txt
python run_ui.py
```

3. Open the URL printed by `run_ui.py` (normally `http://127.0.0.1:8000`). Do not open `ui_template.html` or `index.html` directly from disk; the studio requires the FastAPI API and WebSocket server.

Options:
```bash
python run_ui.py --port 8080 --no-browser
```

---

## 4-Component Architecture

1. **Core Model (`transformer_language_model.py`, `bpe_tokenizer.py`)**:
   - Decoder-only Causal Transformer with Pre-RMSNorm, RoPE, Grouped-Query Attention (GQA), SwiGLU MLP, pre-allocated `StaticKVCache`, zero-gated `AffectiveConditioningBridge` (AdaLN-Zero), and built-in LoRA adapters.
   - Presets: `tiny` (~4.2M), `small` (~28.3M), `sweet_spot`/`medium` (~65.9M), `large` (~101.9M).
2. **Memory Engine (`memory_engine.py`, `autonomous_memory.py`)**:
   - Per-user & per-conversation SQLite WAL persistence for conversation turns, user preferences, long-term semantic memories (hybrid lexical + cosine embedding retrieval), and per-session affective state.
3. **Behaviour & Affective Engine (`behaviour_engine.py`, `affective_ann_core.py`, `neural_assembly.py`, `nsfw_constitutional_guard.py`)**:
   - v3.0 Transformer `AffectiveANNModel` (1,489,749 parameters: CRC32 `SubwordHashTokenizer`, 2-layer Pre-Norm Transformer Encoder, Emotion / Drive / Cognitive Steering heads, self-contained 4-bit & 8-bit quantization).
   - Continuous 8-receptor RK4 ODE (`Dopamine, Serotonin, Oxytocin, Endorphins, Adrenaline, Norepinephrine, Cortisol, GABA`) with optional native Windows DLL acceleration (`neural_core.dll`).
   - Constitutional NSFW & self-harm crisis guardrail (`NSFWConstitutionalGuard`) with obfuscation detection and safe-context handling.
4. **Feedback & Learning Engine (`feedback_engine.py`, `enhanced_training_engine.py`)**:
   - Human-reviewed ratings, emotion corrections, DPO-style preference pairs, and JSONL export for Stage-2 LoRA fine-tuning.

---

## Causal Transformer Pre-Training, LoRA SFT & Inference

### Stage 1: Base Pre-Training (`train_language_model.py`)
```bash
python train_language_model.py \
  --preset tiny \
  --data sample_general_language.jsonl \
  --epochs 3 --batch-size 4 --block-size 256 --vocab-size 2048 \
  --output checkpoints_transformer
```

### Stage 2: Assistant-Masked LoRA Fine-Tuning (`finetune_lora.py`)
```bash
python finetune_lora.py \
  --base-checkpoint checkpoints_transformer/base_pretrained.pt \
  --data train_conversations.jsonl \
  --epochs 5 --batch-size 4 --lora-rank 8 \
  --output lora_output \
  --merge-output lora_output/merged_checkpoint.pt
```

### CLI Generation & Stateful Chat (`generate_language.py`, `transformer_chat.py`)
```bash
python generate_language.py \
  --checkpoint checkpoints_transformer/base_pretrained.pt \
  --lora lora_output/lora_adapter.pt \
  --prompt "Explain rotary positional embeddings concisely."
```

---

## Web Studio Modules

- **Affective Chat & Real-Time Telemetry**: Live conversation with built-in affective generator, local Transformer+LoRA, Ollama, or OpenAI-compatible API; live 8-receptor gauges, radar chart, stimulus injection, and thumbs-up/down feedback.
- **Training Studio**: Asynchronous background training of the v3.0 Transformer `AffectiveANNModel` with live WebSocket loss curves, quantization controls (`4bit`/`8bit`/`fp32`), local Transformer lifecycle controls, and Kaggle GPU cloud push/pull.
- **Real-World Datasets Hub**: Live Hacker News ingestion, SSRF-protected website scraper, streaming Hugging Face / Kaggle / web presets, and custom sample editor.
- **Incident Outage Stress Simulator**: Interactive playback of real infrastructure incidents (CrowdStrike, Cloudflare, GitLab, AWS S3, Apollo 13).
- **LLM Steering & Neuro Settings**: Multi-backend routing and live affective system-prompt preview.

---

## Core Workspace Files

- [`run_ui.py`](run_ui.py): Launcher and server initializer.
- [`web_ui_app.py`](web_ui_app.py): FastAPI & WebSocket server for the Web Studio.
- [`ui_template.html`](ui_template.html) / [`index.html`](index.html): Single-page Web Studio frontend.
- [`ai_architecture.py`](ai_architecture.py): Unified 4-component orchestration (`UnifiedAISystem`).
- [`transformer_language_model.py`](transformer_language_model.py): Causal Transformer LM + LoRA + `AffectiveConditioningBridge`.
- [`bpe_tokenizer.py`](bpe_tokenizer.py): Byte-level BPE tokenizer (`tokenizers`).
- [`train_language_model.py`](train_language_model.py): Stage-1 memmap pre-training with document-boundary causal masking.
- [`finetune_lora.py`](finetune_lora.py): Stage-2 assistant-masked LoRA fine-tuning & weight merging.
- [`generate_language.py`](generate_language.py) & [`transformer_chat.py`](transformer_chat.py): Inference CLI and stateful multi-turn wrapper.
- [`affective_ann_core.py`](affective_ann_core.py): v3.0 Transformer `AffectiveANNModel`, quantization, and checkpoint migration.
- [`neural_assembly.py`](neural_assembly.py): 8-receptor RK4 ODE integrator (with opt-in `neural_core.dll` SIMD path).
- [`behaviour_engine.py`](behaviour_engine.py) & [`nsfw_constitutional_guard.py`](nsfw_constitutional_guard.py): Session-isolated affective planning and constitutional safety guard.
- [`memory_engine.py`](memory_engine.py), [`feedback_engine.py`](feedback_engine.py), [`autonomous_memory.py`](autonomous_memory.py): SQLite memory & feedback stores.
- [`enhanced_dataset_manager.py`](enhanced_dataset_manager.py), [`enhanced_training_engine.py`](enhanced_training_engine.py), [`streaming_dataset_engine.py`](streaming_dataset_engine.py), [`real_world_datasets.py`](real_world_datasets.py): Dataset ingestion, streaming, and background ANN training.
- [`kaggle_train_script.py`](kaggle_train_script.py), [`kaggle_affective_trainer.ipynb`](kaggle_affective_trainer.ipynb), [`kaggle_cloud_runner.py`](kaggle_cloud_runner.py): Kaggle GPU training scripts and CLI dispatch.
- [`llm_steering_bridge.py`](llm_steering_bridge.py): Multi-backend LLM routing (Built-in, Local Transformer, Ollama, OpenAI-compatible).

---

## Running Tests

```bash
python -m pytest -v
```
