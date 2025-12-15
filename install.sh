#!/bin/bash

echo "🚀 Setting up VoxCPM Server for M4..."

# 1. Check for Homebrew / FFmpeg
if ! command -v ffmpeg &> /dev/null; then
    echo "📦 Installing FFmpeg (System Requirement)..."
    brew install ffmpeg
else
    echo "✅ FFmpeg found."
fi

# 2. Python Environment
if [ ! -d "venv" ]; then
    echo "🐍 Creating Virtual Environment..."
    python3 -m venv venv
fi

source venv/bin/activate

# 3. Install Python Libraries
echo "⬇️  Installing Python Dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo "------------------------------------------------"
echo "✅ Setup Complete!"
echo "   Run the server with: ./start.sh"
echo "------------------------------------------------"