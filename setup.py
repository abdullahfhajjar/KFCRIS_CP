#!/usr/bin/env python3
"""
KFCRIS Research Copilot Setup Script
Automates the complete setup process
"""

import os
import subprocess
import sys
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"❌ Error: {result.stderr}")
            return False
        else:
            print(f"✅ {description} completed")
            return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def check_ollama():
    """Check if Ollama is installed and running"""
    print("🔍 Checking Ollama installation...")
    
    # Check if Ollama is installed
    if not run_command("ollama --version", "Checking Ollama version"):
        print("❌ Ollama not found. Please install from https://ollama.ai")
        return False
    
    # Check if Ollama server is running
    if not run_command("curl -s http://localhost:11434/api/tags", "Checking Ollama server"):
        print("⚠️  Ollama server not running. Starting...")
        print("Please run: ollama serve")
        return False
    
    return True

def setup_environment():
    """Setup Python environment and dependencies"""
    print("🐍 Setting up Python environment...")
    
    # Install requirements
    if not run_command("pip install -r requirements.txt", "Installing Python dependencies"):
        return False
    
    return True

def setup_ollama_models():
    """Pull required Ollama models"""
    print("🤖 Setting up Ollama models...")
    
    # Pull the main model
    if not run_command("ollama pull gpt-oss:20b", "Downloading gpt-oss:20b model"):
        print("⚠️  Failed to download gpt-oss:20b. Trying fallback...")
        if not run_command("ollama pull llama3.1:8b", "Downloading llama3.1:8b model"):
            print("❌ Failed to download any model")
            return False
        else:
            # Update .env to use fallback model
            with open('.env', 'r') as f:
                content = f.read()
            content = content.replace('LLM_MODEL=gpt-oss:20b', 'LLM_MODEL=llama3.1:8b')
            with open('.env', 'w') as f:
                f.write(content)
            print("✅ Using fallback model llama3.1:8b")
    
    return True

def setup_directories():
    """Create necessary directories"""
    print("📁 Setting up directories...")
    
    dirs = ['data', 'index']
    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
        print(f"✅ Created {dir_name}/ directory")
    
    return True

def setup_env_file():
    """Setup environment file"""
    if not Path('.env').exists():
        if Path('.env.example').exists():
            subprocess.run('cp .env.example .env', shell=True)
            print("✅ Created .env file from template")
        else:
            print("❌ No .env.example file found")
            return False
    else:
        print("✅ .env file already exists")
    
    return True

def build_index():
    """Build document index"""
    print("📚 Building document index...")
    
    # Check if documents exist
    data_dir = Path('data')
    if not any(data_dir.rglob('*')):
        print("⚠️  No documents found in data/ directory")
        print("   Please add your documents to data/ folder before running the application")
        return True
    
    if not run_command("python build_index.py", "Building document index"):
        return False
    
    return True

def main():
    """Main setup process"""
    print("🚀 KFCRIS Research Copilot Setup")
    print("=" * 50)
    
    steps = [
        ("Environment file", setup_env_file),
        ("Directories", setup_directories),
        ("Ollama installation", check_ollama),
        ("Python dependencies", setup_environment),
        ("Ollama models", setup_ollama_models),
        ("Document index", build_index),
    ]
    
    failed_steps = []
    
    for step_name, step_func in steps:
        if not step_func():
            failed_steps.append(step_name)
    
    print("\n" + "=" * 50)
    if failed_steps:
        print("❌ Setup completed with issues:")
        for step in failed_steps:
            print(f"   • {step}")
        print("\nPlease resolve the issues above before running the application.")
    else:
        print("✅ Setup completed successfully!")
        print("\nTo run the application:")
        print("   python app.py")
        print("\nThen open: http://localhost:8008")
    
    print("=" * 50)

if __name__ == "__main__":
    main()