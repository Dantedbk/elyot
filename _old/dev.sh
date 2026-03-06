#!/usr/bin/env bash
# Run backend (FastAPI) and frontend (Vite) from project root.
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Default ports (frontend proxy expects API at 8000)
API_PORT="${API_PORT:-8000}"

cleanup() {
  echo
  echo "Shutting down..."
  kill "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null || true
  exit 0
}
trap cleanup SIGINT SIGTERM

# Backend: uvicorn
echo "Starting API on http://127.0.0.1:$API_PORT"
uvicorn api:app --host 127.0.0.1 --port "$API_PORT" --reload &
BACKEND_PID=$!

# Give backend a moment to bind
sleep 2

# Frontend: Vite
echo "Starting frontend (Vite)..."
cd frontend && npm run dev &
FRONTEND_PID=$!
cd "$ROOT"

echo
echo "Backend:  http://127.0.0.1:$API_PORT"
echo "Frontend: http://localhost:5173 (or check Vite output above)"
echo "Press Ctrl+C to stop both."
wait
