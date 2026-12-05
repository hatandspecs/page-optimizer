#!/usr/bin/env bash
# Non-Python dependency for page-optimizer's --lexicon and --stages:
# Tesseract OCR with English data (Apache-2.0), as system packages.
# Python packages, including wordfreq, come from environment.yaml.
#
# Usage, from the repository root:  ./install_deps.sh   (uses sudo)
set -euo pipefail

if command -v tesseract >/dev/null && tesseract --list-langs 2>/dev/null | grep -qx eng; then
    echo "tesseract with English data already installed"
elif command -v dnf >/dev/null; then
    sudo dnf install -y tesseract tesseract-langpack-eng
elif command -v apt-get >/dev/null; then
    sudo apt-get install -y tesseract-ocr tesseract-ocr-eng
else
    echo "Install tesseract and its English data with your package manager." >&2
    exit 1
fi

tesseract --version 2>&1 | head -1
tesseract --list-langs 2>&1 | grep -x eng
