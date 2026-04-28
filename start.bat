@echo off
echo 🤖 Research Chatbot - Corrective RAG
echo ====================================
echo Stack: Qdrant + PostgreSQL (Docker) + Mem0 Cloud
echo.

REM Check venv
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

call venv\Scripts\activate

echo Installing dependencies...
pip install -q -r requirements.txt

if not exist ".env" (
    echo ❌ .env not found! Copying from .env.example...
    copy .env.example .env
    echo ⚠️  Please edit .env and add your API keys
    pause
    exit /b 1
)

echo.
echo 🐘 Starting PostgreSQL and Qdrant...
docker-compose up -d

echo.
echo ⏳ Waiting for services...
timeout /t 10 /nobreak >nul

echo Checking PostgreSQL...
:check_postgres
docker exec research_postgres pg_isready -U research_user >nul 2>&1
if errorlevel 1 (
    echo   Waiting for Postgres...
    timeout /t 2 /nobreak >nul
    goto check_postgres
)
echo ✅ PostgreSQL is ready

echo Checking Qdrant...
:check_qdrant
curl -s http://localhost:6333/healthz >nul 2>&1
if errorlevel 1 (
    echo   Waiting for Qdrant...
    timeout /t 2 /nobreak >nul
    goto check_qdrant
)
echo ✅ Qdrant is ready

echo.
echo 🚀 Starting application...
echo.

echo 📡 API starting at http://localhost:8000
start "API" cmd /k "uvicorn backend.api.main:app --reload"

timeout /t 3 /nobreak >nul

echo 💬 Chatbot starting at http://localhost:8501
echo.
streamlit run frontend/app.py
