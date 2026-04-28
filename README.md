# 🤖 Scientific Research Chatbot v2.0

![Architecture diagram](./Untitled Diagram1.png)


**Corrective RAG** with **Qdrant** (Docker), **Postgres** (Your Docker), and **Mem0 Cloud**

---

## 🏗️ Architecture

The current live architecture and node-by-node flow diagrams are documented in [ARCHITECTURE.md](ARCHITECTURE.md).

```
┌─────────────────────────────────────────────────────────────┐
│  Streamlit Chatbot (localhost:8501)                         │
│  • Chat interface with history                             │
│  • Real-time status updates                                │
│  • PDF upload to Qdrant                                    │
└─────────────────────────────────────────────────────────────┘
                              ↓ HTTP/SSE
┌─────────────────────────────────────────────────────────────┐
│  FastAPI Backend (localhost:8000)                          │
│  • /chat - Main endpoint                                   │
│  • /chat/stream - Real-time streaming                      │
│  • /upload-pdf - Index documents                           │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  LangGraph: Corrective RAG Pipeline                        │
│                                                             │
│  1. RETRIEVE → Qdrant (cosine similarity, top 5)           │
│  2. EVALUATE → Score each doc (0.0-1.0)                    │
│     • CORRECT: Any doc ≥ 0.6 (LOWERED from 0.7)           │
│     • INCORRECT: All < 0.25 (LOWERED from 0.3)            │
│     • AMBIGUOUS: Mixed scores                             │
│  3. WEB SEARCH (if needed) → Tavily + Semantic Scholar     │
│  4. REFINE → Sentence decomposition + LLM filter           │
│  5. GENERATE → Groq LLM with citations                     │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────┬──────────────────┬──────────────────┐
│  Qdrant (Docker)     │  Postgres (Your) │  Mem0 Cloud      │
│  • Vector store      │  • STM: Chat     │  • LTM: Insights │
│  • 384-dim (MiniLM)  │  • Session data  │  • Cross-session │
│  • Cosine distance   │  • Retrieval meta│  • Persistent    │
└──────────────────────┴──────────────────┴──────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Docker (for Qdrant)
- Your PostgreSQL container running
- API Keys:
  - [Groq](https://console.groq.com)
  - [Tavily](https://app.tavily.com)
  - [Semantic Scholar](https://www.semanticscholar.org/product/api) (optional)
  - [Mem0](https://app.mem0.ai/dashboard/api-keys)

> Note: the app works best when you also add a Semantic Scholar API key, because research mode uses it for academic paper search.

### Local files not committed to GitHub

This project keeps the following files and folders local only:
- `venv/`
- `.env`
- `models/`

They are already listed in [`.gitignore`](.gitignore), so they will not be uploaded to GitHub.

### Download the SentenceTransformer model locally

The app uses the `all-MiniLM-L6-v2` embedding model to create document embeddings for Qdrant. If the `models/` folder is empty on a fresh machine, create it by downloading the model locally and saving it into the project folder:

```bash
python -c "from sentence_transformers import SentenceTransformer; model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); model.save('models/all-MiniLM-L6-v2')"
```

After that, the backend will load the model from `models/all-MiniLM-L6-v2` automatically and use it to convert text chunks into embeddings before storing them in Qdrant.

### 1. Setup

```bash
cd scientific-research-agent-chatbot

# Copy environment file
cp .env.example .env

# Edit .env with your keys
nano .env  # or notepad .env
```

**Required in .env:**
```env
# API Keys
GROQ_API_KEY=gsk_your_key
TAVILY_API_KEY=tvly_your_key
MEM0_API_KEY=m0_your_mem0_key

# Your Postgres (already running)
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=research_agent
POSTGRES_USER=research_user
POSTGRES_PASSWORD=your_password

# Qdrant (will start with docker-compose)
QDRANT_HOST=localhost
QDRANT_PORT=6333
```

### 2. Start Qdrant (Docker)

```bash
# Using docker-compose (included)
docker-compose up -d qdrant

# Or manually
docker run -d   --name research_qdrant   -p 6333:6333   -v qdrant_storage:/qdrant/storage   qdrant/qdrant:latest
```

**Verify Qdrant:** http://localhost:6333/dashboard

### 3. Run Application

```bash
# One command (Linux/Mac)
./start.sh

# Or Windows
start.bat

# Or manually:
# Terminal 1 - API
uvicorn backend.api.main:app --reload

# Terminal 2 - Chatbot
streamlit run frontend/app.py
```

### 4. Access

- **Chatbot:** http://localhost:8501
- **API Docs:** http://localhost:8000/docs
- **Qdrant UI:** http://localhost:6333/dashboard

---

## 💬 How to Use

### Chat Interface
1. Type any research question in the chat box
2. The bot will:
   - 🔍 Retrieve from Qdrant
   - 📊 Evaluate relevance (with lowered thresholds)
   - 🌐 Search web if confidence is low
   - ✂️ Refine knowledge
   - 📝 Generate cited answer
3. View sources by expanding "📚 View Sources"

### Upload PDF
1. Use sidebar "📤 Upload PDF" 
2. Select PDF file
3. Click "Index to Qdrant"
4. Ask questions about your documents!

### View Session History
- Previous chats appear in sidebar
- Click to expand session details

---

## 🔧 Corrective RAG Thresholds (Lowered)

| Threshold | Value | Was | Effect |
|-----------|-------|-----|--------|
| **UPPER** | 0.6 | 0.7 | More lenient - easier to get CORRECT verdict |
| **LOWER** | 0.25 | 0.3 | Stricter - clearer INCORRECT detection |

**Verdict Logic:**
- **CORRECT:** At least one doc scores ≥ 0.6 → Use Qdrant docs only
- **INCORRECT:** All docs score < 0.25 → Use web search only
- **AMBIGUOUS:** Mixed scores → Combine Qdrant + web

---

## 🗄️ Database Access

### Qdrant (Vector Store)
```bash
# Web UI
http://localhost:6333/dashboard

# REST API
curl http://localhost:6333/collections/research_documents
```

### PostgreSQL (Your Container)
```bash
# Connect via psql
docker exec -it your_postgres_container psql -U research_user -d research_agent

# Or use DBeaver/pgAdmin
Host: localhost
Port: 5432
Database: research_agent
```

### Mem0 Cloud
- Dashboard: https://app.mem0.ai/dashboard
- View stored research insights

---

## 📁 Project Structure

```
scientific-research-agent-chatbot/
├── backend/
│   ├── api/main.py              # FastAPI with streaming
│   ├── graph/
│   │   ├── research_graph.py    # Corrective RAG pipeline
│   │   ├── state.py             # Graph state
│   │   └── nodes/
│   │       ├── retrieval.py     # Qdrant retrieval
│   │       ├── doc_evaluator.py # Score docs (0.6/0.25)
│   │       ├── web_search.py    # Tavily + Semantic Scholar
│   │       ├── knowledge_refiner.py # Sentence filter
│   │       └── generator.py     # Groq LLM
│   ├── memory/
│   │   ├── stm/postgres_store.py    # Chat history
│   │   ├── ltm/mem0_store.py        # Long-term memory
│   │   └── vector/qdrant_store.py   # Vector operations
│   └── config/settings.py       # Config with thresholds
├── frontend/app.py              # Streamlit chatbot
├── docker-compose.yml           # Qdrant only
├── start.sh / start.bat         # Startup scripts
├── models/                      # Local-only embedding model cache
└── requirements.txt
```

---

## 🐛 Troubleshooting

**"Qdrant connection failed"**
```bash
# Check if running
docker ps | grep qdrant

# Start if needed
docker-compose up -d qdrant
```

**"PostgreSQL connection failed"**
- Verify your Postgres container is running: `docker ps`
- Check credentials in `.env`
- Test: `docker exec your_container pg_isready -U research_user`

**"Mem0 API error"**
- Verify key starts with `m0-`
- Check at https://app.mem0.ai/dashboard/api-keys

**"No module named X"**
```bash
pip install -r requirements.txt
```

---

## 📝 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/chat` | POST | Main chat (JSON response) |
| `/chat/stream` | POST | Streaming chat (SSE) |
| `/upload-pdf` | POST | Index PDF to Qdrant |
| `/sessions` | GET | List chat sessions |
| `/qdrant-stats` | GET | Vector store stats |
| `/health` | GET | Health check |

---

## 🎯 Features

✅ **Corrective RAG** with lowered thresholds (0.6/0.25)  
✅ **Qdrant** vector database (Docker)  
✅ **all-MiniLM-L6-v2** local embeddings  
✅ **Tavily + Semantic Scholar** web search  
✅ **Sentence-level** knowledge refinement  
✅ **Postgres** STM (your container)  
✅ **Mem0 Cloud** LTM  
✅ **Streaming** responses  
✅ **PDF upload** with auto-chunking  
✅ **Chat history** with session management  

---

**Built with:** LangGraph • FastAPI • Streamlit • Qdrant • PostgreSQL • Mem0 • Groq
