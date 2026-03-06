#!/usr/bin/env bash
set -e

echo "=== Elyot Market Sentiment Engine ==="

# Backend
echo "[1/2] Starting backend on :8000 ..."
uvicorn api:app --host 127.0.0.1 --port 8000 --reload &
BACKEND_PID=$!

# Frontend
echo "[2/2] Starting frontend on :5173 ..."
cd frontend && npm run dev &
FRONTEND_PID=$!

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null" EXIT

wait
