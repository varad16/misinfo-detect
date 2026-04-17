#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

echo "==> Setting up misinfo-detect"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo "==> Created .env (mock mode enabled by default)"
fi

echo "==> Done. Try:"
echo "   source .venv/bin/activate"
echo "   python -m src.pipeline 'Drinking bleach cures viruses'"
echo "   pytest tests/"
