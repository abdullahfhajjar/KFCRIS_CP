import os
import time
import json
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string, Response, stream_with_context
from dotenv import load_dotenv
from rag import VectorStore, get_embedder, embed_texts, call_ollama, format_citations
from folder_mapping import get_relevant_folders
import numpy as np

load_dotenv()
INDEX_DIR = Path(os.getenv("INDEX_DIR"))
TOP_K = int(os.getenv("TOP_K", "6"))
RETURN_K = int(os.getenv("RETURN_K", "4"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b-instruct")

app = Flask(__name__)
vs = VectorStore(INDEX_DIR); vs.load()
embedder = get_embedder()

SYSTEM_PROMPT = (
    "You are a helpful KFCRIS research assistant with knowledge of project folder structure. "
    "The project follows a standard structure:\n"
    "- Project Management: schedules, meeting minutes, presentations, proposals\n"
    "- Working Files: active phase documents (Phase 1: Planning, Phase 2: Methodology)\n"
    "- Final Reports: completed deliverables\n"
    "- Exchanged Documents: client correspondence (In/Out folders)\n"
    "- Templates: client-provided templates\n"
    "- Resources: reference materials\n\n"
    "For greetings and casual conversation, respond naturally without citations. "
    "For research questions, answer from the provided context with citations. "
    "Pay attention to document types (MEETING_MINUTES, PROJECT_SCHEDULE, etc.) in the context. "
    "If asked about timelines, focus on schedule documents. "
    "If asked about decisions, focus on meeting minutes. "
    "Always respond in the user's language (Arabic or English)."
)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>KFCRIS Copilot</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: #0a0a0a;
            color: #e3e3e3;
            height: 100vh;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }

        .header {
            background: #1a1a1a;
            padding: 1rem 2rem;
            border-bottom: 1px solid #2a2a2a;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .header h1 {
            font-size: 1.25rem;
            font-weight: 600;
            color: #e3e3e3;
        }

        .chat-container {
            flex: 1;
            overflow-y: auto;
            padding: 2rem 1rem;
            scroll-behavior: smooth;
        }

        .chat-messages {
            max-width: 48rem;
            margin: 0 auto;
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
        }

        .message {
            display: flex;
            gap: 1rem;
            padding: 0 1rem;
            animation: fadeIn 0.3s ease-in;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .message-icon {
            width: 32px;
            height: 32px;
            border-radius: 6px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            font-weight: bold;
        }

        .user-message .message-icon {
            background: #2563eb;
            color: white;
        }

        .assistant-message .message-icon {
            background: #10a37f;
            color: white;
        }

        .message-content {
            flex: 1;
            line-height: 1.6;
        }

        .message-content p {
            margin-bottom: 0.5rem;
        }

        .message-content p:last-child {
            margin-bottom: 0;
        }

        .sources {
            margin-top: 1rem;
            padding: 0.75rem;
            background: #1a1a1a;
            border-radius: 8px;
            border: 1px solid #2a2a2a;
            font-size: 0.875rem;
        }

        .sources-title {
            font-weight: 600;
            margin-bottom: 0.5rem;
            color: #a0a0a0;
        }

        .source-item {
            color: #888;
            margin-bottom: 0.25rem;
        }

        .thinking-indicator {
            display: none;
            align-items: center;
            gap: 0.5rem;
            color: #888;
            font-size: 0.875rem;
            padding: 0.5rem 0;
        }

        .thinking-indicator.active {
            display: flex;
        }
        
        .debug-panel {
            background: #0d0d0d;
            border: 1px solid #2a2a2a;
            border-radius: 8px;
            padding: 1rem;
            margin-top: 0.5rem;
            font-family: 'Monaco', 'Menlo', monospace;
            font-size: 0.75rem;
            max-height: 300px;
            overflow-y: auto;
        }
        
        .debug-entry {
            margin-bottom: 0.5rem;
            padding: 0.5rem;
            background: #1a1a1a;
            border-radius: 4px;
            border-left: 3px solid #4a4a4a;
        }
        
        .debug-entry.analyzing { border-left-color: #2563eb; }
        .debug-entry.found { border-left-color: #10a37f; }
        .debug-entry.processing { border-left-color: #f59e0b; }
        .debug-entry.complete { border-left-color: #10a37f; }
        
        .debug-time {
            color: #666;
            font-size: 0.7rem;
            margin-right: 0.5rem;
        }
        
        .debug-label {
            color: #888;
            font-weight: 600;
            margin-right: 0.5rem;
        }
        
        .debug-value {
            color: #e3e3e3;
        }
        
        .debug-document {
            background: #151515;
            padding: 0.5rem;
            margin-top: 0.25rem;
            border-radius: 4px;
            font-size: 0.7rem;
        }
        
        .debug-score {
            color: #10a37f;
            font-weight: bold;
        }
        
        .debug-toggle {
            position: fixed;
            bottom: 1rem;
            right: 1rem;
            background: #2a2a2a;
            border: 1px solid #3a3a3a;
            border-radius: 8px;
            padding: 0.5rem 1rem;
            color: #888;
            cursor: pointer;
            font-size: 0.875rem;
            transition: all 0.2s;
        }
        
        .debug-toggle:hover {
            background: #3a3a3a;
            color: #e3e3e3;
        }
        
        .debug-toggle.active {
            background: #2563eb;
            color: white;
            border-color: #2563eb;
        }

        .thinking-dots {
            display: flex;
            gap: 0.25rem;
        }

        .thinking-dots span {
            width: 8px;
            height: 8px;
            background: #888;
            border-radius: 50%;
            animation: pulse 1.4s infinite;
        }

        .thinking-dots span:nth-child(2) {
            animation-delay: 0.2s;
        }

        .thinking-dots span:nth-child(3) {
            animation-delay: 0.4s;
        }

        @keyframes pulse {
            0%, 60%, 100% { opacity: 0.3; transform: scale(0.8); }
            30% { opacity: 1; transform: scale(1); }
        }

        .input-container {
            background: #1a1a1a;
            border-top: 1px solid #2a2a2a;
            padding: 1rem;
        }

        .input-wrapper {
            max-width: 48rem;
            margin: 0 auto;
            position: relative;
        }

        .input-form {
            display: flex;
            gap: 0.5rem;
            background: #2a2a2a;
            border: 1px solid #3a3a3a;
            border-radius: 12px;
            padding: 0.75rem;
            transition: border-color 0.2s;
        }

        .input-form:focus-within {
            border-color: #4a4a4a;
        }

        #chat-input {
            flex: 1;
            background: transparent;
            border: none;
            color: #e3e3e3;
            font-size: 1rem;
            outline: none;
            resize: none;
            font-family: inherit;
            line-height: 1.5;
            max-height: 200px;
            overflow-y: auto;
        }

        #chat-input::placeholder {
            color: #666;
        }

        #send-button {
            background: #2563eb;
            color: white;
            border: none;
            border-radius: 8px;
            padding: 0.5rem 1rem;
            cursor: pointer;
            font-weight: 500;
            transition: background 0.2s;
            align-self: flex-end;
        }

        #send-button:hover:not(:disabled) {
            background: #1d4ed8;
        }

        #send-button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }

        .empty-state {
            text-align: center;
            color: #666;
            padding: 4rem 2rem;
        }

        .empty-state h2 {
            font-size: 1.5rem;
            margin-bottom: 0.5rem;
            color: #888;
        }

        .empty-state p {
            font-size: 0.95rem;
        }

        @media (max-width: 768px) {
            .header {
                padding: 1rem;
            }
            
            .chat-container {
                padding: 1rem 0.5rem;
            }
            
            .message {
                padding: 0 0.5rem;
            }
        }

        pre {
            background: #1a1a1a;
            border: 1px solid #2a2a2a;
            border-radius: 6px;
            padding: 0.75rem;
            overflow-x: auto;
            margin: 0.5rem 0;
        }

        code {
            background: #1a1a1a;
            padding: 0.2rem 0.4rem;
            border-radius: 4px;
            font-size: 0.875rem;
        }

        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }

        ::-webkit-scrollbar-track {
            background: #1a1a1a;
        }

        ::-webkit-scrollbar-thumb {
            background: #3a3a3a;
            border-radius: 4px;
        }

        ::-webkit-scrollbar-thumb:hover {
            background: #4a4a4a;
        }
    </style>
</head>
<body>
    <div class="header">
        <div class="message-icon" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">K</div>
        <h1>KFCRIS Research Copilot <span style="font-size: 0.75rem; color: #888; margin-left: 0.5rem;">(Llama 3.1)</span></h1>
    </div>

    <div class="chat-container" id="chat-container">
        <div class="chat-messages" id="chat-messages">
            <div class="empty-state" id="empty-state">
                <h2>Welcome to KFCRIS Copilot</h2>
                <p>Ask questions about your research documents in Arabic or English</p>
            </div>
        </div>
    </div>

    <div class="input-container">
        <div class="input-wrapper">
            <form class="input-form" id="chat-form">
                <textarea 
                    id="chat-input" 
                    placeholder="Ask a question about your documents..."
                    rows="1"
                    autofocus
                ></textarea>
                <button type="submit" id="send-button">Send</button>
            </form>
        </div>
    </div>
    
    <div class="debug-toggle" id="debug-toggle" onclick="toggleDebugMode()">
        🔍 Debug: <span id="debug-status">OFF</span>
    </div>

    <script>
        const chatContainer = document.getElementById('chat-container');
        const chatMessages = document.getElementById('chat-messages');
        const chatForm = document.getElementById('chat-form');
        const chatInput = document.getElementById('chat-input');
        const sendButton = document.getElementById('send-button');
        const emptyState = document.getElementById('empty-state');
        const debugToggle = document.getElementById('debug-toggle');
        const debugStatus = document.getElementById('debug-status');
        
        let debugMode = false;
        
        function toggleDebugMode() {
            debugMode = !debugMode;
            debugToggle.classList.toggle('active');
            debugStatus.textContent = debugMode ? 'ON' : 'OFF';
        }

        chatInput.addEventListener('input', function() {
            this.style.height = 'auto';
            this.style.height = Math.min(this.scrollHeight, 200) + 'px';
        });

        chatInput.addEventListener('keydown', function(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                chatForm.dispatchEvent(new Event('submit'));
            }
        });

        function addMessage(content, isUser = false, sources = null) {
            if (emptyState) {
                emptyState.style.display = 'none';
            }

            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${isUser ? 'user-message' : 'assistant-message'}`;

            const icon = document.createElement('div');
            icon.className = 'message-icon';
            icon.textContent = isUser ? 'U' : 'L3';

            const contentDiv = document.createElement('div');
            contentDiv.className = 'message-content';
            
            const textP = document.createElement('p');
            textP.textContent = content;
            contentDiv.appendChild(textP);

            if (sources && sources.length > 0) {
                const sourcesDiv = document.createElement('div');
                sourcesDiv.className = 'sources';
                
                const sourcesTitle = document.createElement('div');
                sourcesTitle.className = 'sources-title';
                sourcesTitle.textContent = 'Sources:';
                sourcesDiv.appendChild(sourcesTitle);

                sources.forEach(source => {
                    const sourceItem = document.createElement('div');
                    sourceItem.className = 'source-item';
                    sourceItem.textContent = `• ${source.source} (chunk ${source.chunk_id})`;
                    sourcesDiv.appendChild(sourceItem);
                });

                contentDiv.appendChild(sourcesDiv);
            }

            messageDiv.appendChild(icon);
            messageDiv.appendChild(contentDiv);
            chatMessages.appendChild(messageDiv);

            chatContainer.scrollTop = chatContainer.scrollHeight;
        }

        function showThinking(withDebug = false) {
            const thinkingDiv = document.createElement('div');
            thinkingDiv.className = 'message assistant-message';
            thinkingDiv.id = 'thinking-message';

            const icon = document.createElement('div');
            icon.className = 'message-icon';
            icon.textContent = 'L3';

            const contentDiv = document.createElement('div');
            contentDiv.className = 'message-content';
            
            const indicator = document.createElement('div');
            indicator.className = 'thinking-indicator active';
            
            const text = document.createElement('span');
            text.textContent = 'Thinking';
            
            const dots = document.createElement('div');
            dots.className = 'thinking-dots';
            dots.innerHTML = '<span></span><span></span><span></span>';
            
            indicator.appendChild(text);
            indicator.appendChild(dots);
            contentDiv.appendChild(indicator);

            thinkingDiv.appendChild(icon);
            thinkingDiv.appendChild(contentDiv);
            
            if (withDebug) {
                const debugPanel = document.createElement('div');
                debugPanel.className = 'debug-panel';
                debugPanel.id = 'debug-panel';
                contentDiv.appendChild(debugPanel);
            }
            
            chatMessages.appendChild(thinkingDiv);
            chatContainer.scrollTop = chatContainer.scrollHeight;
        }
        
        function addDebugEntry(type, data, timestamp) {
            const debugPanel = document.getElementById('debug-panel');
            if (!debugPanel) return;
            
            const entry = document.createElement('div');
            entry.className = 'debug-entry';
            
            const timeStr = timestamp ? `[${timestamp.toFixed(2)}s]` : '';
            
            switch(type) {
                case 'start':
                    entry.className += ' analyzing';
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span><span class="debug-label">QUERY:</span><span class="debug-value">${data.query}</span>`;
                    break;
                    
                case 'analyzing_folders':
                    entry.className += ' analyzing';
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span><span class="debug-label">STEP:</span><span class="debug-value">${data.status}</span>`;
                    break;
                    
                case 'folders_identified':
                    entry.className += ' found';
                    let folderHtml = `<span class="debug-time">${timeStr}</span><span class="debug-label">FOLDERS:</span>`;
                    data.folders.forEach(f => {
                        folderHtml += `<div class="debug-document">📁 ${f.category} (relevance: ${f.score})</div>`;
                    });
                    entry.innerHTML = folderHtml;
                    break;
                    
                case 'searching':
                    entry.className += ' processing';
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span><span class="debug-label">SEARCH:</span><span class="debug-value">${data.status}</span>`;
                    break;
                    
                case 'document_analyzed':
                    entry.className += ' found';
                    entry.innerHTML = `
                        <span class="debug-time">${timeStr}</span>
                        <span class="debug-label">DOC ${data.rank}:</span>
                        <span class="debug-value">${data.source}</span>
                        <span class="debug-score"> [${data.score.toFixed(3)}]</span>
                        <div class="debug-document">
                            Type: ${data.folder_type.join(', ') || 'General'}<br>
                            Chunk: ${data.chunk_id}<br>
                            Preview: ${data.text_preview}
                        </div>
                    `;
                    break;
                    
                case 'generating':
                    entry.className += ' processing';
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span><span class="debug-label">LLM:</span><span class="debug-value">${data.status}</span>`;
                    break;
                    
                case 'llm_complete':
                    entry.className += ' complete';
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span><span class="debug-label">LLM TIME:</span><span class="debug-value">${data.llm_time.toFixed(2)}s</span>`;
                    break;
                    
                case 'complete':
                    entry.className += ' complete';
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span><span class="debug-label">TOTAL TIME:</span><span class="debug-value">${data.total_time.toFixed(2)}s</span>`;
                    break;
                    
                default:
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span><span class="debug-label">${type}:</span><span class="debug-value">${JSON.stringify(data)}</span>`;
            }
            
            debugPanel.appendChild(entry);
            debugPanel.scrollTop = debugPanel.scrollHeight;
        }

        function removeThinking() {
            const thinkingMessage = document.getElementById('thinking-message');
            if (thinkingMessage) {
                thinkingMessage.remove();
            }
        }

        chatForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const question = chatInput.value.trim();
            if (!question) return;

            addMessage(question, true);
            chatInput.value = '';
            chatInput.style.height = 'auto';
            
            sendButton.disabled = true;
            chatInput.disabled = true;
            
            showThinking(debugMode);

            try {
                if (debugMode) {
                    // Use EventSource for streaming debug info
                    const response = await fetch('/api/ask', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({ q: question, debug: true })
                    });
                    
                    const reader = response.body.getReader();
                    const decoder = new TextDecoder();
                    let buffer = '';
                    let finalAnswer = null;
                    let finalSources = [];
                    
                    while (true) {
                        const { done, value } = await reader.read();
                        if (done) break;
                        
                        buffer += decoder.decode(value, { stream: true });
                        const lines = buffer.split('\n\n');
                        buffer = lines.pop() || '';
                        
                        for (const line of lines) {
                            if (line.startsWith('data: ')) {
                                try {
                                    const event = JSON.parse(line.slice(6));
                                    addDebugEntry(event.type, event.data, event.timestamp);
                                    
                                    if (event.type === 'answer') {
                                        finalAnswer = event.data.answer;
                                        finalSources = event.data.sources;
                                    }
                                } catch (e) {
                                    console.error('Parse error:', e);
                                }
                            }
                        }
                    }
                    
                    removeThinking();
                    if (finalAnswer) {
                        addMessage(finalAnswer, false, finalSources);
                    } else {
                        addMessage('Sorry, I could not find an answer to your question.', false);
                    }
                } else {
                    // Normal mode without debug
                    const response = await fetch('/api/ask', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({ q: question, debug: false })
                    });

                    const data = await response.json();
                    
                    removeThinking();
                    
                    if (data.answer) {
                        addMessage(data.answer, false, data.sources);
                    } else {
                        addMessage('Sorry, I could not find an answer to your question.', false);
                    }
                }
            } catch (error) {
                removeThinking();
                addMessage('Error: Could not connect to the server. Please try again.', false);
                console.error('Error:', error);
            } finally {
                sendButton.disabled = false;
                chatInput.disabled = false;
                chatInput.focus();
            }
        });
    </script>
</body>
</html>
"""

@app.get("/")
def home():
    return render_template_string(HTML)

@app.post("/ask")
def ask_form():
    q = request.form.get("q","").strip()
    return ask_api_impl(q, html=True)

@app.post("/api/ask")
def ask_api():
    data = request.get_json(force=True)
    q = data.get("q","").strip()
    debug = data.get("debug", False)
    
    if debug:
        return Response(stream_with_context(ask_api_debug_stream(q)), 
                       mimetype='text/event-stream',
                       headers={'Cache-Control': 'no-cache',
                               'X-Accel-Buffering': 'no'})
    
    return ask_api_impl(q, html=False)

def ask_api_debug_stream(q):
    """Stream debug information and results in real-time"""
    start_time = time.time()
    
    def send_event(event_type, data):
        """Send Server-Sent Event"""
        return f"data: {json.dumps({'type': event_type, 'data': data, 'timestamp': time.time() - start_time})}\n\n"
    
    yield send_event('start', {'query': q})
    
    # Check if it's a greeting
    greetings = ['hi', 'hello', 'hey', 'good morning', 'good afternoon', 'good evening', 
                 'مرحبا', 'السلام عليكم', 'صباح الخير', 'مساء الخير', 'اهلا']
    q_lower = q.lower().strip()
    
    if any(greeting in q_lower for greeting in greetings) or len(q_lower.split()) <= 3:
        yield send_event('greeting_detected', {'is_greeting': True})
        simple_prompt = f"User says: {q}\n\nRespond naturally and friendly as a research assistant. Be brief."
        answer = call_ollama(
            "You are a friendly KFCRIS research assistant. Respond naturally to greetings and simple queries.",
            simple_prompt, 
            LLM_MODEL, 
            OLLAMA_URL
        )
        yield send_event('answer', {'answer': answer, 'sources': []})
        yield send_event('complete', {'total_time': time.time() - start_time})
        return
    
    # For research questions
    yield send_event('analyzing_folders', {'status': 'Analyzing relevant folders...'})
    relevant_folders = get_relevant_folders(q)
    yield send_event('folders_identified', {
        'folders': [{'category': f['category'], 'score': f['score'], 'paths': f['paths']} 
                   for f in relevant_folders[:3]]
    })
    
    yield send_event('embedding', {'status': 'Creating query embeddings...'})
    q_emb = embed_texts(embedder, [q])
    
    yield send_event('searching', {'status': f'Searching top {TOP_K} documents...'})
    hits = vs.search(q_emb, top_k=TOP_K)
    
    yield send_event('documents_found', {'count': len(hits)})
    
    contexts = []
    chosen = []
    for rank, (i, score) in enumerate(hits):
        meta = vs.meta[i]
        folder_info = meta.get('folder_context', [])
        
        doc_info = {
            'rank': rank + 1,
            'source': meta['source'],
            'chunk_id': meta['chunk_id'],
            'score': float(score),
            'folder_type': folder_info,
            'text_preview': meta['text'][:200] + '...' if len(meta['text']) > 200 else meta['text']
        }
        
        yield send_event('document_analyzed', doc_info)
        
        context_prefix = f"[{rank+1}] {meta['source']}"
        if folder_info:
            context_prefix += f" [Type: {', '.join(folder_info)}]"
        context_prefix += f" / chunk {meta['chunk_id']}:\n"
        contexts.append(context_prefix + meta['text'])
        chosen.append(meta)
        
        if len(contexts) >= RETURN_K:
            yield send_event('context_limit', {'selected': RETURN_K, 'reason': 'Reached context limit'})
            break
    
    yield send_event('generating', {'status': 'Generating answer with Llama 3.1...'})
    
    prompt = "Context:\n" + "\n\n".join(contexts) + f"\n\nQuestion:\n{q}\n\nAnswer based on the context. Include citations only if you used the context."
    
    llm_start = time.time()
    answer = call_ollama(SYSTEM_PROMPT, prompt, LLM_MODEL, OLLAMA_URL)
    llm_time = time.time() - llm_start
    
    yield send_event('llm_complete', {'llm_time': llm_time})
    
    sources = chosen if "[" in answer else []
    
    yield send_event('answer', {'answer': answer, 'sources': sources})
    yield send_event('complete', {'total_time': time.time() - start_time})

def ask_api_impl(q, html=False):
    if not q:
        resp = {"answer": "", "sources": []}
        return render_template_string(HTML, **resp) if html else jsonify(resp)
    
    # Check if it's a greeting or casual conversation
    greetings = ['hi', 'hello', 'hey', 'good morning', 'good afternoon', 'good evening', 
                 'مرحبا', 'السلام عليكم', 'صباح الخير', 'مساء الخير', 'اهلا']
    q_lower = q.lower().strip()
    
    if any(greeting in q_lower for greeting in greetings) or len(q_lower.split()) <= 3:
        # For greetings, just respond naturally without RAG
        simple_prompt = f"User says: {q}\n\nRespond naturally and friendly as a research assistant. Be brief."
        answer = call_ollama(
            "You are a friendly KFCRIS research assistant. Respond naturally to greetings and simple queries.",
            simple_prompt, 
            LLM_MODEL, 
            OLLAMA_URL
        )
        if html:
            return render_template_string(HTML, answer=answer, sources="")
        return jsonify({"answer": answer, "sources": []})
    
    # For research questions, use RAG
    # Get relevant folders for the query
    relevant_folders = get_relevant_folders(q)
    
    q_emb = embed_texts(embedder, [q])
    hits = vs.search(q_emb, top_k=TOP_K)
    contexts = []
    chosen = []
    for rank, (i, score) in enumerate(hits):
        meta = vs.meta[i]
        # Add folder context if available
        folder_info = meta.get('folder_context', [])
        context_prefix = f"[{rank+1}] {meta['source']}"
        if folder_info:
            context_prefix += f" [Type: {', '.join(folder_info)}]"
        context_prefix += f" / chunk {meta['chunk_id']}:\n"
        contexts.append(context_prefix + meta['text'])
        chosen.append(meta)
        if len(contexts) >= RETURN_K:
            break
    
    prompt = "Context:\n" + "\n\n".join(contexts) + f"\n\nQuestion:\n{q}\n\nAnswer based on the context. Include citations only if you used the context."
    answer = call_ollama(SYSTEM_PROMPT, prompt, LLM_MODEL, OLLAMA_URL)
    sources = format_citations(chosen) if "[" in answer else ""
    
    if html:
        return render_template_string(HTML, answer=answer, sources=sources)
    return jsonify({"answer": answer, "sources": chosen if sources else []})

if __name__ == "__main__":
    # waitress avoids Flask dev server in production; good defaults
    from waitress import serve
    serve(app, host="127.0.0.1", port=8008)