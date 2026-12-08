#!/bin/bash
# Double-click this file in Finder to start Perlustro in your browser.
# The first start sets everything up and takes a few minutes.
cd "$(dirname "$0")" || exit 1

# Pick up the latest version of Perlustro, if online.
if [ -d .git ]; then
  git pull --ff-only -q 2>/dev/null && echo "Perlustro is up to date."
fi

# MediaPipe needs Python 3.9 to 3.12; use the newest suitable one we can find.
PY=""
for c in python3.12 python3.11 python3.10 python3 python3.9; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(not ((3,9) <= sys.version_info[:2] <= (3,12)))' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Perlustro needs Python 3.9-3.12. Install Python 3.12 from https://www.python.org/downloads/macos/ and double-click this file again."
  read -r -p "Press Return to close."
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "First start: setting up Perlustro with $($PY --version). This takes a few minutes..."
  "$PY" -m venv .venv || exit 1
fi
if [ requirements.txt -nt .venv/.installed ] || [ requirements-accurate.txt -nt .venv/.installed ] || [ ! -f .venv/.installed ]; then
  echo "Installing updates (the first time this includes the high-accuracy model libraries, about 1 GB)..."
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install -r requirements.txt || { read -r -p "Setup failed. Press Return to close."; exit 1; }
  .venv/bin/python -m pip install -r requirements-accurate.txt || echo "High-accuracy option could not be installed; the app still works without it."
  touch .venv/.installed
fi

echo "Starting Perlustro. Your browser will open. Close this window to stop it."
exec .venv/bin/python -m streamlit run app.py --server.headless false
