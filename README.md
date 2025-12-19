# FOS Transcription API

Production-grade AI-powered call transcription and complaint extraction system.

## Features

- 🎙️ **Audio Processing**: Noise reduction, normalization, format conversion
- 🗣️ **Urdu Transcription**: Faster-Whisper Large-v3 with word-level timestamps
- 👥 **Speaker Diarization**: PyAnnote 3.1 for Agent/Worker separation
- 🧠 **AI Extraction**: Qwen 2.5 via Ollama for structured complaint data
- 🚀 **FastAPI Backend**: Async, production-ready REST API
- 🔒 **Fully Local**: No data leaves your servers

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Pull LLM model
ollama pull qwen2.5:14b

# 3. Set environment variables
cp .env.example .env
# Edit .env with your HuggingFace token

# 4. Run API
python -m uvicorn app.main:app --reload --port 8000
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/transcribe` | POST | Upload and process audio file |
| `/api/complaints` | GET | List all processed complaints |
| `/api/complaints/{id}` | GET | Get specific complaint |
| `/api/health` | GET | Health check |

## Hardware Requirements

- **RAM**: 32GB recommended (16GB minimum)
- **GPU**: RTX 3060 12GB+ (or CPU-only mode)
- **Storage**: 50GB+ for models
