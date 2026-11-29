<div align="center">

![mypdfrag](assets/images/mypdfrag.png)

# mypdfrag

### Local-first PDF Intelligence. Simple, Lightweight, Private.

[![Test](https://github.com/rafterkode/mypdfrag/actions/workflows/test.yml/badge.svg)](https://github.com/rafterkode/mypdfrag/actions/workflows/test.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Platform](https://img.shields.io/badge/Platform-Linux-lightgrey?logo=linux&logoColor=black)](https://www.linux.org/)
[![GitHub last commit](https://img.shields.io/github/last-commit/rafterkode/mypdfrag)](https://github.com/rafterkode/mypdfrag/commits/main)

A lightweight Retrieval-Augmented Generation (RAG) application for querying PDF documents using locally hosted language models.

[Features](#features) · [Architecture](#architecture) · [Installation](#installation) · [Usage](#usage) · [API Reference](#api-reference)

</div>

---

## Overview

**mypdfrag** is a personal document assistant built with Python, Ollama, ChromaDB, and FastAPI.

It transforms PDF documents into a searchable knowledge base and uses locally hosted language models to generate context-aware answers with source references.

**Designed around three principles:**

- **Local-first:** Documents, embeddings, and queries stay on your machine.
- **Lightweight:** Designed to operate with modest hardware and without a dedicated GPU.
- **Private:** No external LLM API required.

## Features

| Feature | Description |
|:--|:--|
| PDF Ingestion | Extract and process PDF documents using PyMuPDF |
| Semantic Search | Retrieve relevant content using vector similarity |
| Local Embeddings | Generate embeddings with EmbeddingGemma |
| Local AI | Generate answers using Qwen 2.5 |
| Source References | Return document names and corresponding page numbers |
| REST API | Access the application through FastAPI |
| Persistent Storage | Store document embeddings in ChromaDB |
| Containerized Setup | Run both the API and Ollama seamlessly via Docker Compose |

## Commercial Version

Looking for a ready-to-use Windows/macOS version with a graphical interface?

Check out the **full version on Gumroad**.

> The open-source version is fully functional. The commercial version adds convenience features for non-developer users.

---

## Architecture

mypdfrag uses a straightforward Retrieval-Augmented Generation pipeline.

### Technology Stack

| Component | Technology |
|:--|:--|
| LLM Runtime | Ollama |
| Language Model | Qwen 2.5 1.5B |
| Embedding Model | EmbeddingGemma 300M QAT Q4_0 |
| PDF Extraction | PyMuPDF |
| Vector Database | ChromaDB |
| API Framework | FastAPI |
| Containerization | Docker & Docker Compose |

### RAG Pipeline

```text
             DOCUMENT INGESTION
             ──────────────────

  PDF Documents
       │
       ▼
  Text Extraction (PyMuPDF)
       │
       ▼
  Semantic-Aware Chunking
       │
       ▼
  Embeddings (EmbeddingGemma)
       │
       ▼
  ChromaDB (Vector Database)


             QUESTION & ANSWER
             ─────────────────

  User Question
       │
       ▼
  Question Embedding
       │
       ▼
  Semantic Search ◄──── ChromaDB
       │
       ▼
  Relevant Context
       │
       ▼
  Ollama (Qwen 2.5)
       │
       ▼
  Generated Answer
       │
       ▼
  Answer + Source References
```

### Main Components

- **Core (`app/core/`):** Centralized application settings and `.env` configuration loader.
- **Ingestion (`app/ingestion/`):** Extracts structured text blocks from PDFs, chunks content along paragraph and sentence boundaries, and indexes vectors in ChromaDB.
- **Retrieval (`app/retrieval/`):** Generates embeddings via Ollama and manages persistent ChromaDB vector storage.
- **Services (`app/services/`):** Handles Ollama model communications and orchestrates the end-to-end RAG pipeline.
- **API (`app/api/`):** Exposes health checks, document listings, and question-answering endpoints through FastAPI.

---

## System Requirements

### Hardware

Designed to run on relatively modest hardware.

| Resource | Requirement |
|:--|:--|
| CPU | 4–8 cores |
| RAM | 8 GB |
| GPU | Not required (optional NVIDIA GPU supported via Docker) |
| Operating System | Linux (Ubuntu / Debian) / Docker-compatible OS |

### Software

- **Option A (Docker):** Docker & Docker Compose (v2)
- **Option B (Local):** Python 3.10+, pip, Python venv, and Ollama

---

## Installation

### Option A: Using Docker (Recommended)

Docker Compose automatically sets up the FastAPI server, the Ollama runtime, persistent storage volumes, and downloads the required models (`qwen2.5:1.5b` and `embeddinggemma:300m-qat-q4_0`) on first startup.

#### 1. Clone the Repository & Configure Environment

```bash
git clone https://github.com/rafterkode/mypdfrag.git
cd mypdfrag
cp .env.example .env
```

#### 2. Start the Services

**Standard mode (CPU — Default):**

```bash
docker compose up -d --build
```

**GPU mode (NVIDIA GPU with NVIDIA Container Toolkit installed):**

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

> **Note:** On the first run, the `ollama-init` container automatically pulls the configured LLM and embedding models into a persistent Docker volume. Subsequent restarts are instantaneous.

#### 3. Verify Running Containers

```bash
docker compose ps
```

The API is accessible at `http://localhost:8000` (Swagger UI at `http://localhost:8000/docs`).

---

### Option B: Manual Local Installation

#### 1. Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Verify the installation:

```bash
ollama --version
systemctl status ollama
```

#### 2. Download the Models

```bash
ollama pull qwen2.5:1.5b
ollama pull embeddinggemma:300m-qat-q4_0
```

#### 3. Configure Ollama for Limited Resources

Create a systemd override:

```bash
sudo systemctl edit ollama
```

Add the following configuration:

```ini
[Service]
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Environment="OLLAMA_NUM_PARALLEL=1"
Environment="OLLAMA_CONTEXT_LENGTH=2048"
Environment="OLLAMA_KEEP_ALIVE=0"
```

Restart Ollama:

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

#### 4. Clone the Repository & Set Up Python Environment

```bash
git clone https://github.com/rafterkode/mypdfrag.git
cd mypdfrag
cp .env.example .env

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Start the local FastAPI server:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

---

## Usage

### 1. Add PDF Documents

Place your `.pdf` files inside the `documents/` directory:

```text
documents/
```

PDF files containing selectable text can be processed directly.

> Scanned PDFs require an additional OCR step, which is not included in the current version.

### 2. Index Documents

Run the ingestion pipeline to extract text, generate embeddings, and store vectors in ChromaDB (`database/`).

**With Docker:**

```bash
docker compose exec api python -m app.ingestion.pipeline
```

**With local Python environment:**

```bash
python -m app.ingestion.pipeline
```

*(You can also index a single specific file by passing its path: `python -m app.ingestion.pipeline documents/user_manual_coffee.pdf`.)*

Indexing only needs to be performed when documents are added or modified.

### 3. Query Your Documents

Once indexed, you can immediately ask questions about your documents in two ways:

#### Option 1: Interactive Web UI (Swagger)
1. Open **`http://localhost:8000/docs`** in your browser.
2. Expand **`POST /api/ask`** and click **Try it out**.
3. Enter your question in the request body and click **Execute**.

#### Option 2: Command Line (`curl`)

```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How do I descale the coffee machine?"
  }'
```

**Example Response:**

```json
{
  "question": "How do I descale the coffee machine?",
  "answer": "To descale the coffee machine, follow the descaling program instructions using warm water and cleaning tablets.",
  "sources": [
    {
      "source": "user_manual_coffee.pdf",
      "page": 2
    }
  ]
}
```

### 4. Update or Add New Documents Later

1. Drop new or updated `.pdf` files into `documents/`.
2. Re-run the indexing command (`docker compose exec api python -m app.ingestion.pipeline`). Obsolete chunks from modified files are automatically replaced.

---

## API Reference

| Method | Endpoint | Description |
|:--|:--|:--|
| `GET` | `/api/health` | Check API, ChromaDB, and Ollama server status |
| `GET` | `/api/models` | List available Ollama models |
| `GET` | `/api/documents` | List currently indexed PDF documents |
| `POST` | `/api/ask` | Ask a question and receive a grounded answer with sources |

---

## Performance & Resource Management

mypdfrag is designed to operate on machines with limited hardware resources and no dedicated GPU.

### Resource Optimization

- Small language model (`qwen2.5:1.5b`).
- Dedicated lightweight embedding model (`embeddinggemma:300m-qat-q4_0`).
- Sequential model loading (`OLLAMA_MAX_LOADED_MODELS=1`).
- Context length limited to 2,048 tokens.
- Single parallel request (`OLLAMA_NUM_PARALLEL=1`).

### Running Automated Tests

```bash
pytest
```

---

## Current Limitations

mypdfrag is currently a lightweight Retrieval-Augmented Generation proof of concept (POC).

Known limitations:

- Text generation speed depends on hardware capabilities when running entirely on CPU.
- Broad questions requiring comprehensive document summaries may exceed the capabilities of the current chunk retrieval strategy.
- Scanned/image-only PDFs are not supported without prior OCR preprocessing.
- No multi-turn conversation history.

---

## Privacy & Security

mypdfrag follows a local-first approach:

- Documents, embeddings, and queries are processed entirely locally.
- No external LLM API or cloud service is contacted once models and dependencies are installed.

---

## License

Personal experimental project.

Attribution is appreciated and helps support the original project and its development.

The licenses of Ollama models and third-party dependencies remain applicable independently of this project's license.