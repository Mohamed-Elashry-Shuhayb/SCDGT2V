#!/bin/bash
# SCDG-T2V environment setup script
# Works on Ubuntu/Debian, macOS, any Python 3.9+ system

echo "=== SCDG-T2V Setup ==="

# 1. Check Python version
python3 -c "import sys; v=sys.version_info; assert v>=(3,9), f'Need Python 3.9+, got {v.major}.{v.minor}'" \
  && echo "[OK] Python 3.9+ found" \
  || { echo "[FAIL] Install Python 3.9 or higher"; exit 1; }

# 2. Install dependencies
echo "Installing dependencies..."
pip3 install --break-system-packages -q \
  networkx>=3.0 \
  matplotlib>=3.7 \
  numpy>=1.24 \
  scikit-learn>=1.2 \
  scipy>=1.10 \
  && echo "[OK] All packages installed"

# 3. Create output directory
mkdir -p output
echo "[OK] output/ directory ready"

# 4. Smoke test
python3 -c "
from semantic_parser import SemanticParser
f = SemanticParser().parse('John gives Mary a book.')
assert f.frames[0].primitive == 'ATRANS'
print('[OK] Pipeline smoke test passed')
" && echo "=== Setup complete. Run: python3 main.py ==="
