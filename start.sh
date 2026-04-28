#!/bin/bash

echo "🤖 Research Chatbot - Corrective RAG"
echo "===================================="
echo "Stack: Qdrant + PostgreSQL (Docker) + Mem0 Cloud"
echo ""

# Check virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -q -r requirements.txt

# Check .env
if [ ! -f ".env" ]; then
    echo "❌ .env not found! Copying from .env.example..."
    cp .env.example .env
    echo "⚠️  Please edit .env and add your API keys"
    exit 1
fi

# Start Docker services (PostgreSQL + Qdrant)
echo ""
echo "🐘 Starting PostgreSQL and Qdrant..."
docker-compose up -d

# Wait for services
echo ""
echo "⏳ Waiting for services to be ready..."
sleep 10

# Verify PostgreSQL
echo "Checking PostgreSQL..."
until docker exec research_postgres pg_isready -U research_user -d research_agent > /dev/null 2>&1; do
    echo "  Waiting for Postgres..."
    sleep 2
done
echo "✅ PostgreSQL is ready"

# Verify Qdrant
echo "Checking Qdrant..."
until curl -s http://localhost:6333/healthz > /dev/null 2>&1; do
    echo "  Waiting for Qdrant..."
    sleep 2
done
echo "✅ Qdrant is ready"

echo ""
echo "🚀 Starting application..."
echo ""

# Start API in background
echo "📡 API starting at http://localhost:8000"
uvicorn backend.api.main:app --reload &
API_PID=$!

sleep 3

# Start Streamlit
echo "💬 Chatbot starting at http://localhost:8501"
echo ""
streamlit run frontend/app.py

# Cleanup on exit
kill $API_PID 2>/dev/null
