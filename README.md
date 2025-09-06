# KFCRIS Research Copilot

A powerful RAG (Retrieval-Augmented Generation) system for the WRTH Research Methodology project that provides intelligent document search and question answering capabilities.

## Features

- **Intelligent Document Routing**: Automatically prioritizes relevant documents based on query type
- **Smart Prioritization**: Newer documents and project schedules get priority
- **Arabic/English Support**: Fully bilingual with proper language detection
- **Anti-Hallucination**: Strict prompts ensure responses use only document content
- **Technical Proposal Boosting**: Summary queries prioritize technical proposal documents
- **Real-time Streaming**: Server-sent events for responsive user experience

## Quick Start

### Prerequisites

- Python 3.8+
- Ollama installed and running
- At least 8GB RAM (16GB+ recommended for better models)

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd KFCRIS_Copiolt
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install and setup Ollama**
   ```bash
   # Install Ollama from https://ollama.ai
   
   # Pull the default model
   ollama pull llama3.1:8b
   
   # For better quality (requires more powerful hardware):
   # ollama pull gpt-oss:20b
   ```

4. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env file with your settings
   ```

5. **Add your documents**
   - Place PDF, DOCX, TXT, MD, XLSX files in the `data/` folder
   - Organize in folders for better routing (e.g., `data/Project Management/Proposals/`)

6. **Build the document index**
   ```bash
   python build_index.py
   ```

7. **Run the application**
   ```bash
   python app.py
   ```

8. **Open in browser**
   - Go to `http://localhost:8008`

## Configuration

### Environment Variables (.env)

```bash
DOCS_DIR=./data                    # Documents directory
INDEX_DIR=./index                  # Vector index storage
OLLAMA_URL=http://127.0.0.1:11434  # Ollama API URL
LLM_MODEL=llama3.1:8b              # Model to use (llama3.1:8b, gpt-oss:20b)
CHUNK_SIZE=1200                    # Document chunk size
CHUNK_OVERLAP=200                  # Chunk overlap
TOP_K=6                           # Initial search results
RETURN_K=4                        # Final contexts to use
```

### Recommended Models

| Model | Size | Speed | Quality | Use Case |
|-------|------|-------|---------|----------|
| `llama3.1:8b` | 4.7GB | Fast | Good | Development, testing |
| `gpt-oss:20b` | 13GB | Slower | Better | Production, powerful hardware |
| `dolphin-mistral:7b` | 4.1GB | Fast | Good | Alternative option |

## Document Organization

For best results, organize documents in folders that match the routing logic:

```
data/
├── WRTH - Research Methodology/
│   ├── 1. Project Management/
│   │   ├── A. Proposal/           # Technical proposals
│   │   ├── B. Presentations/
│   │   └── C. Meeting Minutes/
│   ├── 2. Working Files/
│   │   ├── Phase 1 - Planning/
│   │   └── Phase 2 - Development/
│   ├── 3. Project Schedule/       # Timeline documents
│   └── 4. Resources/
```

## API Endpoints

- `GET /` - Web interface
- `POST /api/ask` - JSON API
- `GET /api/ask_stream` - Streaming SSE API

### API Usage

```bash
curl -X POST http://localhost:8008/api/ask \
  -H "Content-Type: application/json" \
  -d '{"q": "Give me a summary of the WRTH project"}'
```

## Architecture

- **Flask**: Web framework
- **FastEmbed**: Multilingual embeddings
- **FAISS**: Vector similarity search
- **Ollama**: Local LLM inference
- **Waitress**: Production WSGI server

## Folder Context Mapping

The system automatically detects document types based on folder structure:

- `PROJECT_SCHEDULE` - Timeline and schedule documents
- `PROPOSAL` - Technical proposals and project scoping
- `MEETING_MINUTES` - Meeting notes and decisions  
- `PHASE1_WORKING` / `PHASE2_WORKING` - Development documents
- `REFERENCE_MATERIAL` - Background resources

## Troubleshooting

### Model Issues
- Ensure Ollama is running: `ollama serve`
- Check available models: `ollama list`
- Pull missing models: `ollama pull llama3.1:8b`

### Performance Issues
- Use smaller models on limited hardware
- Reduce `CHUNK_SIZE` and `TOP_K` for faster search
- Ensure adequate RAM (8GB+ recommended)

### Document Issues
- Rebuild index after adding documents: `python build_index.py`
- Check document formats are supported
- Verify file permissions

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

[Your License Here]