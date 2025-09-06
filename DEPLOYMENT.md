# Deployment Guide

## Quick Setup (Automated)

```bash
python setup.py
```

This will automatically:
1. Install Python dependencies
2. Check Ollama installation
3. Download required models
4. Setup directories and environment
5. Build document index

## Manual Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Ollama

Download and install from: https://ollama.ai

```bash
# Start Ollama server
ollama serve

# In another terminal, pull the model
ollama pull gpt-oss:20b

# Alternative for less powerful hardware:
# ollama pull llama3.1:8b
```

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env if needed
```

### 4. Add Documents

Place your documents in the `data/` folder:
- PDF files (.pdf)
- Word documents (.docx)  
- Text files (.txt)
- Markdown files (.md)
- Excel files (.xlsx)

Recommended folder structure:
```
data/
├── Project Management/
│   ├── Proposals/
│   ├── Meeting Minutes/
│   └── Presentations/
├── Working Files/
│   ├── Phase 1/
│   └── Phase 2/
└── Resources/
```

### 5. Build Index

```bash
python build_index.py
```

### 6. Run Application

```bash
python app.py
```

Open: http://localhost:8008

## Production Deployment

### Docker (Recommended)

```bash
# Build image
docker build -t kfcris-copilot .

# Run container
docker run -p 8008:8008 -v ./data:/app/data kfcris-copilot
```

### Systemd Service

Create `/etc/systemd/system/kfcris-copilot.service`:

```ini
[Unit]
Description=KFCRIS Research Copilot
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/kfcris-copilot
ExecStart=/opt/kfcris-copilot/venv/bin/python app.py
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable kfcris-copilot
sudo systemctl start kfcris-copilot
```

### Nginx Proxy

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:8008;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        
        # SSE support
        proxy_buffering off;
        proxy_cache off;
        proxy_set_header Connection '';
        chunked_transfer_encoding off;
    }
}
```

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM | 8GB | 16GB+ |
| CPU | 4 cores | 8+ cores |
| Storage | 20GB | 50GB+ |
| GPU | None | RTX 3080+ (optional) |

## Model Performance

| Model | Size | RAM Usage | Speed | Quality |
|-------|------|-----------|--------|---------|
| `llama3.1:8b` | 4.7GB | 6GB | Fast | Good |
| `gpt-oss:20b` | 13GB | 16GB | Medium | Better |
| `dolphin-mistral:7b` | 4.1GB | 6GB | Fast | Good |

## Troubleshooting

### Common Issues

1. **Out of Memory**
   - Use smaller model: `llama3.1:8b`
   - Reduce `CHUNK_SIZE` in .env
   - Close other applications

2. **Slow Responses**
   - Check available RAM
   - Use GPU acceleration if available
   - Reduce `TOP_K` parameter

3. **Model Not Found**
   ```bash
   ollama list  # Check available models
   ollama pull gpt-oss:20b  # Download model
   ```

4. **Port Already in Use**
   ```bash
   lsof -i :8008  # Find process using port
   kill -9 <PID>  # Kill process
   ```

### Performance Tuning

1. **Enable GPU acceleration** (if available):
   ```bash
   # Install CUDA version of PyTorch
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

2. **Optimize Ollama**:
   ```bash
   # Set environment variables
   export OLLAMA_NUM_PARALLEL=2
   export OLLAMA_MAX_LOADED_MODELS=1
   ```

3. **System optimization**:
   - Increase system swap file
   - Use SSD storage for index
   - Close unnecessary applications