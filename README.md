# Affective Neural Core: LLM Web Studio & Real-World Training Platform

A continuous neuromodulatory architecture accelerated via native **x86-64 SSE SIMD assembly (`neural_core.dll`)** combined with a deep neural affective encoder (**`AffectiveANNModel`**), multi-task loss training engine, and real-time Web UI studio.

---

## 🚀 Quick Start: Launch the UI

### VS Code (Windows, macOS, or Linux)

1. Open this project folder in VS Code (open the folder, not just `ui_template.html`).
2. Create/select a Python 3.10+ environment.
3. In the VS Code terminal, run:

```bash
python -m pip install -r requirements.txt
python run_ui.py
```

4. Keep that terminal running and open the exact URL printed by the launcher (normally `http://127.0.0.1:8000`). Do not open `index.html` or `ui_template.html` directly; the Training Studio needs the Python API and WebSocket server.

The launcher resolves project data/checkpoint paths relative to `run_ui.py` and selects an available port. The native `neural_core.dll` is an optional Windows acceleration path. If it cannot be loaded (including on macOS/Linux), the application uses the portable Python ODE implementation instead. Training itself uses PyTorch and runs on CPU by default.

Options:
```bash
python run_ui.py --port 8080 --no-browser
```

---

## 🌟 Platform Capabilities & Architecture

```
                                  [ User Input / Incident Event / Web News ]
                                                     │
                                                     ▼
                                        ┌─────────────────────────┐
                                        │  NSFW Constitutional    │
                                        │        Guard            │
                                        └────────────┬────────────┘
                                                     │ (Safe)
                                                     ▼
                                        ┌─────────────────────────┐
                                        │   Affective ANN Core    │
                                        │  Subword Hash Encoder   │
                                        │  Emotion Head (7 Class) │
                                        │  Drive Head (R, T, ...) │
                                        └────────────┬────────────┘
                                                     │
                                                     ▼
                                        ┌─────────────────────────┐
                                        │ Native x86-64 SSE SIMD  │
                                        │ Assembly Dynamical Cell │
                                        │    (neural_core.dll)    │
                                        │  8 Coupled Receptor ODE │
                                        └────────────┬────────────┘
                                                     │
                                                     ▼
                                        ┌─────────────────────────┐
                                        │ Neuromodulatory Stance  │
                                        │  & Cognitive Steering   │
                                        │  (Temp, Empathy, Urg.)  │
                                        └────────────┬────────────┘
                                                     │
                         ┌───────────────────────────┴───────────────────────────┐
                         ▼                                                       ▼
            ┌─────────────────────────┐                             ┌─────────────────────────┐
            │   Built-in Affective    │                             │  External LLM Bridge    │
            │   Response Generator    │                             │   (Ollama / OpenAI API) │
            └─────────────────────────┘                             └─────────────────────────┘
```

---

## 🎛️ Web Studio Modules (Tabs)

### 1. 💬 Affective Chat & Real-Time Telemetry
- **Live Conversational Dialogue**: Converse directly with the emotion-steered LLM.
- **Per-Turn Affective Badges**: Every message displays:
  - Detected Emotion with confidence percentage (e.g. `[CRISIS_PANIC] 96%`).
  - Cognitive Stance (e.g. `CRISIS_VIGILANT`, `FLOW_HIGH_AGENCY`, `BURNOUT_GENTLE_SUPPORT`).
  - Trajectory Momentum shift (e.g. `Adrenaline Surge (+0.058), Cortisol Accumulation (+0.176)`).
- **Expandable Telemetry Drawer**: Inspect raw 8 receptors ($D, S, O, E, A, N, C, G$), drives ($R, T$), and safety status.
- **Active Reinforcement & Learning**:
  - 👍 / 👎: Record direct reward/penalty feedback.
  - **Correct Emotion Dropdown**: Instantly relabel any turn and click to add to the active training set!
- **Live 8-Receptor Gauges & Radar Chart**: Animated color-coded progress bars and real-time Chart.js spiderweb chart.
- **Manual Stimulus Injector**: Perturb receptors on-the-fly (e.g. inject crisis shock, euphoria, or burnout).

### 2. 🧠 Training Studio & Live Loss Dashboard
- **Configurable Hyperparameters**:
  - Epochs ($5$ to $100$)
  - Batch Size ($8$, $16$, $32$, $64$)
  - Batches per Epoch ($4$ to $16$)
  - Learning Rate ($0.001$ to $0.006$ with Cosine Annealing)
- **Dataset Stream Selectors**:
  - Real Incident Postmortems (CrowdStrike, Cloudflare, GitLab, AWS, Apollo 13)
  - Real Technical Dialogues & Engineering Interactions
  - Live Hacker News API Stream
  - Scraped Web Paragraphs
  - Active User Feedback & Corrections
  - Combinatorial Procedural Regularization
- **Real-Time Multi-Curve Chart.js Loss Graph**:
  - Watch Total Loss, Cross-Entropy Emotion Loss, and Drive MSE Loss curves update per step.
  - Real-time Accuracy % metric.
  - Live Batch Sample Ingestion Stream showing text currently being trained on.
- **Zero-Downtime Hot-Reload**: As soon as training finishes, new model weights are instantly loaded into the live chat engine!

### 3. 📚 Real-World Datasets Hub & Scrapers
- **Live Arbitrary Website Scraper**:
  - Enter any URL (e.g., incident report, blog post, documentation) $\to$ automatically extracts clean text paragraphs and computes baseline affect ratings.
- **Live Hacker News Ingestion**:
  - Pull live top stories directly via the official Firebase API.
- **Custom Sample Creator**:
  - Add custom technical dialogues with emotion labels and threat/reward sliders.
- **Corpus Browser**:
  - Filter and inspect all dataset samples in a search-friendly table.

### 4. ⚡ Incident Outage Stress Simulator
- Play back catastrophic real-world outages:
  1. **CrowdStrike Falcon Channel 291 Global Outage (2024)** (BSOD 0x50 failure to recovery)
  2. **Cloudflare BGP Route Leak Outage** (Transit route leak dropping 15% of global traffic)
  3. **GitLab 300GB Database Deletion & Recovery** (Accidental rm -rf on production primary DB)
  4. **AWS S3 US-East-1 Collapse** (Typo taking down billing and metadata subsystems)
  5. **Apollo 13 Mission Control Crisis** (Oxygen tank rupture in deep space)
- Click **"Step Next Event ▶"** to step through each incident milestone and watch the LLM adapt its neurochemistry and synthesize incident triage directives.

### 5. ⚙️ LLM Steering & Neuro Settings
- **Backend Selection**:
  - **Built-in Affective Generator**: Instant, offline, zero API keys required.
  - **Ollama Local LLM**: Connects to `http://localhost:11434` with your installed models (`llama3:latest`, `mistral`, `phi3`).
  - **OpenAI-Compatible API**: Connects to OpenAI, Gemini, Groq, LM Studio, or vLLM.
- **Live Affective System Prompt Preview**:
  - Displays the exact dynamic system prompt injected into the LLM based on live receptor levels and cognitive stance.

---

## 🧬 The 8 Neurochemicals

| Symbol | Neurochemical | Primary Physiological Function | Cognitive Modulation |
|:------:|:-------------|:------------------------------|:---------------------|
| **D** | **Dopamine** | Reward & Goal Pursuit | Exploration Temperature & Agency |
| **S** | **Serotonin** | Mood & Equilibrium | Cognitive Stability & Calibrated Optimism |
| **O** | **Oxytocin** | Prosocial Bonding & Trust | Empathy, Warmth & Pair-Programming Cadence |
| **E** | **Endorphins**| Pain/Stress Buffering | Distress Mitigation & Perseverance |
| **A** | **Adrenaline**| Acute Threat & Mobilization | Urgency, Decisive Focus, Reduced Latency |
| **N** | **Norepinephrine**| Vigilance & Selective Attention| Sharpness & Error Boundary Enforcement |
| **C** | **Cortisol** | Chronic Stress & Fatigue | Refusal Thresholds & Decompression Mode |
| **G** | **GABA** | Inhibitory Calming | Homeostatic Equilibrium & De-escalation |

---

## 📂 Core Workspace Files

- [`run_ui.py`](file:///d:/FunPlus/Desktop/Trying%20AGI/run_ui.py): Master browser launcher and server initializer.
- [`web_ui_app.py`](file:///d:/FunPlus/Desktop/Trying%20AGI/web_ui_app.py): FastAPI & WebSocket server with all REST and streaming endpoints.
- [`ui_template.html`](file:///d:/FunPlus/Desktop/Trying%20AGI/ui_template.html): Modern dark-mode single-page web interface (Tailwind CSS + Chart.js).
- [`streaming_dataset_engine.py`](file:///d:/FunPlus/Desktop/Trying%20AGI/streaming_dataset_engine.py): Zero-disk online streaming from HuggingFace, Kaggle, and Web URLs.
- [`kaggle_train_script.py`](file:///d:/FunPlus/Desktop/Trying%20AGI/kaggle_train_script.py): Standalone Python script for training on Kaggle's free GPU with zero local download.
- [`kaggle_affective_trainer.ipynb`](file:///d:/FunPlus/Desktop/Trying%20AGI/kaggle_affective_trainer.ipynb): 1-click ready-to-run Jupyter notebook for Kaggle cloud training.
- [`enhanced_dataset_manager.py`](file:///d:/FunPlus/Desktop/Trying%20AGI/enhanced_dataset_manager.py): Unified real-world dataset ingestion, live scrapers, and batch streamer.
- [`enhanced_training_engine.py`](file:///d:/FunPlus/Desktop/Trying%20AGI/enhanced_training_engine.py): Asynchronous background training engine with real-time WebSocket telemetry.
- [`llm_steering_bridge.py`](file:///d:/FunPlus/Desktop/Trying%20AGI/llm_steering_bridge.py): Multi-backend LLM integration (Built-in, Ollama, OpenAI-compatible).
- [`affective_response_system.py`](file:///d:/FunPlus/Desktop/Trying%20AGI/affective_response_system.py): Core conversational pipeline orchestrating ANN, SIMD assembly kernel, and NSFW guard.
- [`real_world_datasets.py`](file:///d:/FunPlus/Desktop/Trying%20AGI/real_world_datasets.py): Incident timelines and curated engineering dialogue corpus.
- [`neural_core.dll`](file:///d:/FunPlus/Desktop/Trying%20AGI/neural_core.dll): Hardware-accelerated x86-64 SSE SIMD assembly kernel.


## Training Studio troubleshooting

- Start the app with `python run_ui.py`, not VS Code's Live Server and not by opening the HTML file directly.
- Open the Training Studio tab and start with a small test run (5 epochs, batch size 8, 4 batches/epoch).
- The API now reports HTTP errors in the UI, prevents reset while a worker thread is still active, and only reports a completed run after the worker exits and the checkpoint is saved.
- The local checkpoint is written to `trained_dynamic_affective_ann.pt` in the project folder.
- If startup fails, copy the complete VS Code terminal traceback; it identifies missing dependencies or environment-specific issues.


## Coding-focused Kaggle RNN training (new)
See `KAGGLE_GUIDE.md` and `kaggle_coding_rnn.ipynb`. The new `kaggle_train.py` loads paired coding examples from JSON/JSONL/CSV under `/kaggle/input`, creates a reproducible train/validation split, trains the existing GRU encoder-decoder in mini-batches, and exports a bridge-compatible inference checkpoint. `coding_dataset.py` normalizes instruction/answer schemas. `download_public_coding_data.py` optionally downloads a public Hugging Face dataset when Kaggle Internet is enabled. `autonomous_memory.py` provides SQLite conversation history, user-scoped long-term memories, and a human-reviewed feedback queue. Feedback is not silently used for weight updates; approved examples can be exported for a later training run.

**Limitations:** the current model uses a UTF-8 byte tokenizer, making long code sequences expensive and the architecture a research baseline. Validation loss/perplexity are not proof of code correctness. Inspect generated code and test it in a sandbox. The memory subsystem is provided as a reusable module and is not yet wired into every existing chat UI route.


## General-purpose English GRU language model (new)

The new general-language training track is separate from the legacy affect-conditioned
seq2seq model. It uses a decoder-only autoregressive GRU with BPE tokenization and
next-token prediction. Start with `GENERAL_LANGUAGE_KAGGLE_GUIDE.md` and
`kaggle_general_gru.ipynb`. Core files: `gru_language_model.py`, `language_data.py`,
`prepare_public_data.py`, `train_language_model.py`, and `generate_language.py`.
The first curriculum targets English conversational text. Keep `tokenizer.json`
with its matching `trying_agi_gru_language_model.pt` checkpoint.
The trained general-language checkpoint can be used with `generate_language.py` for
single-turn generation or `chat_language_model.py` for multi-turn dialogue and optional
SQLite memory. This new model is not automatically substituted into the legacy UI bridge.

---

## Quantized 3B GRU Language Model (3.085B Parameters · 32,500 Tokens · 4,096 Dimensions)

`gru_language_model.py` supports scaling up to the full **3,085,508,608-parameter** GRU architecture (`vocab_size=32500`, `embedding_dim=4096`, `hidden_dim=4096`, `num_layers=28`, untied output projection) with native 4-bit (`INT4`, ~1.52 GiB resident) and 8-bit (`INT8`, ~2.87 GiB resident) quantization across embeddings (`QuantizedEmbedding4bit`/`8bit`), stacked recurrent layers (`QuantizedGRU4bit`/`8bit`), and output projection (`QuantizedLinear4bit`/`8bit`).

### Initialize & Verify a Quantized 3B Model Locally
```bash
python quantize_checkpoint_int4.py --init-3b --output trying_agi_3b.int4.pt --bits 4 --verify
```

### Quantize Any Trained Checkpoint & Run Inference / Chat
```bash
# Export packed INT4 checkpoint from a float checkpoint
python quantize_checkpoint_int4.py --input full_model_checkpoint.pt --output full_model_checkpoint.int4.pt --group-size 128

# Generate or chat using 4-bit / 8-bit quantization (supports v1, v2, FSDP, and packed INT4)
python generate_language.py --checkpoint full_model_checkpoint.int4.pt --prompt "Hello!" --info
python chat_language_model.py --checkpoint full_model_checkpoint.pt --quantize 4bit
```

### Multi-GPU FSDP Training (Kaggle Dual-T4+)
See [`KAGGLE_3B_FSDP_GUIDE.md`](KAGGLE_3B_FSDP_GUIDE.md) and `KAGGLE_3B_FSDP_TRAINING.ipynb` (`train_fsdp_3b.py --activation-checkpointing --export-int4`).
