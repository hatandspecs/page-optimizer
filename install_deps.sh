#!/usr/bin/env bash
# Non-Python dependency for page-optimizer's --lexicon, --retype and --stages:
# the Tesseract OCR program with English data (Apache-2.0), as system
# packages. Python packages, including wordfreq, come from environment.yaml.
#
# Usage, from the repository root, in a terminal (sudo asks for a password):
#     ./install_deps.sh
#
# Fedora splits Tesseract into the program (tesseract), its libraries
# (tesseract-libs) and language data (tesseract-langpack-eng). Installing
# the language pack alone pulls in the libraries but not the program, so
# both packages are named explicitly and the result is checked.
set -euo pipefail

if command -v dnf >/dev/null; then
    sudo dnf install -y tesseract tesseract-langpack-eng
elif command -v apt-get >/dev/null; then
    sudo apt-get update
    sudo apt-get install -y tesseract-ocr tesseract-ocr-eng
else
    echo "Install the tesseract program and its English data with your package manager." >&2
    exit 1
fi

if ! command -v tesseract >/dev/null; then
    echo "tesseract program still not on PATH after install" >&2
    exit 1
fi
if ! tesseract --list-langs 2>/dev/null | grep -qx eng; then
    echo "tesseract is installed but has no English data (eng)" >&2
    exit 1
fi

tesseract --version 2>&1 | head -1
echo "eng data: OK"
