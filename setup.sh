#!/usr/bin/env bash
# Hugging Face Spaces setup: install CPU-only PyTorch before requirements.txt.
# This keeps the free Space build small and avoids downloading CUDA libraries.
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"
