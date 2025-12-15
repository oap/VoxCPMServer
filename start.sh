#!/bin/bash
export DYLD_LIBRARY_PATH=/opt/homebrew/lib:$DYLD_LIBRARY_PATH # If ffmpeg is installed via Homebrew on macOS but not found
source venv/bin/activate
uvicorn server:app --host 0.0.0.0 --port 8000