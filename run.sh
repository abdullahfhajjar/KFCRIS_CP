#!/bin/bash

# KFCRIS Research Copilot - Quick Start Script

set -e

echo "🚀 KFCRIS Research Copilot - Quick Start"
echo "========================================"

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is required but not installed."
    exit 1
fi

# Check if pip is installed
if ! command -v pip &> /dev/null; then
    echo "❌ pip is required but not installed."
    exit 1
fi

# Check if Ollama is installed
if ! command -v ollama &> /dev/null; then
    echo "❌ Ollama is required but not installed."
    echo "   Please install from: https://ollama.ai"
    exit 1
fi

# Check if Ollama server is running
if ! curl -s http://localhost:11434/api/tags > /dev/null; then
    echo "⚠️  Ollama server not running."
    echo "   Please start Ollama: ollama serve"
    read -p "Press Enter when Ollama is running..."
fi

# Install Python dependencies
echo "📦 Installing Python dependencies..."
pip install -r requirements.txt

# Setup environment
if [ ! -f .env ]; then
    echo "⚙️  Creating environment file..."
    cp .env.example .env
fi

# Create directories
echo "📁 Creating directories..."
mkdir -p data index

# Check and pull Ollama models
echo "🤖 Checking Ollama models..."
if ! ollama list | grep -q "gpt-oss:20b"; then
    echo "📥 Downloading gpt-oss:20b model (this may take a while)..."
    ollama pull gpt-oss:20b
fi

# Check if documents exist
if [ -z "$(find data -name '*.pdf' -o -name '*.docx' -o -name '*.txt' -o -name '*.md' -o -name '*.xlsx' 2>/dev/null)" ]; then
    echo "⚠️  No documents found in data/ directory."
    echo "   Please add your documents to the data/ folder."
    read -p "Press Enter when you've added documents..."
fi

# Build document index
echo "📚 Building document index..."
python build_index.py

# Start the application
echo "🎯 Starting KFCRIS Research Copilot..."
echo "   Open your browser to: http://localhost:8008"
echo "   Press Ctrl+C to stop"
echo ""

python app.py