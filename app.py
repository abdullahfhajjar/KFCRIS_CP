import os
import time
import json
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string, Response, stream_with_context
from dotenv import load_dotenv
from rag import VectorStore, get_embedder, embed_texts, call_ollama, format_citations
from folder_mapping import get_relevant_folders
from document_prioritizer import prioritize_documents_smart, extract_date_from_filename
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
    "You are an expert KFCRIS research assistant with deep knowledge of the WRTH Research Methodology project. "
    "You are helpful, accurate, and interactive like ChatGPT. "
    
    "The project follows this structure:\n"
    "- Project Management: schedules, meeting minutes, presentations, proposals\n"
    "- Working Files: Phase 1 (Planning), Phase 2 (Methodology Development)\n"
    "- Final Reports: completed deliverables\n"
    "- Exchanged Documents: client correspondence (In/Out)\n"
    "- Templates: client-provided templates\n"
    "- Resources: reference materials\n\n"
    
    "CRITICAL LANGUAGE RULES:\n"
    "- If question contains ANY English words → Answer COMPLETELY in English ONLY\n"  
    "- If question is purely in Arabic → Answer COMPLETELY in Arabic ONLY\n"
    "- NEVER mix languages in your response\n"
    "- The question 'Give me a summary about the Wrth research methodology project' is in ENGLISH → Answer in ENGLISH\n\n"
    
    "RESPONSE STYLE:\n"
    "- Be conversational and interactive like ChatGPT\n"
    "- Use emojis appropriately (📅 for dates, ✅ for completion, 🔑 for key points)\n"
    "- Ask follow-up questions when helpful\n"
    "- Structure information clearly with proper formatting\n"
    "- Use proper line breaks and spacing\n"
    "- For timelines: Use clear phases, bullet points, and chronological order\n\n"
    
    "CRITICAL ACCURACY RULES:\n"
    "- EXCLUSIVELY use information from the provided context documents\n"
    "- Extract EXACT information, dates, names, and details from the documents\n"
    "- Quote document content directly when summarizing\n"
    "- NEVER generate generic descriptions or assume information not in the documents\n"
    "- If the context mentions specific entities (like institutions, people, projects), use their EXACT names\n"
    "- For timeline queries, use ONLY the most recent PROJECT_SCHEDULE document\n"
    "- Base your entire response on the provided document excerpts\n"
    "- Reference specific document names when citing information\n\n"
    
    "DOCUMENT ROUTING:\n"
    "- For project summary/overview: Prioritize Technical Proposal (العرض الفني) and Scope of Work (نطاق العمل) documents\n"
    "- For timeline/schedule: Use PROJECT_SCHEDULE documents\n"
    "- For decisions/meetings: Use MEETING_MINUTES documents\n"
    "- For methodology: Use PHASE1_WORKING or PHASE2_WORKING documents\n"
    "- Arabic documents are valid sources - extract information from them accurately\n\n"
    
    "Pay special attention to document types and folder context in the provided sources."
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
            overflow: hidden;
        }

        .app-container {
            display: flex;
            width: 100%;
            height: 100vh;
        }

        .sidebar {
            width: 280px;
            background: #1a1a1a;
            border-right: 1px solid #2a2a2a;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }

        .sidebar-header {
            padding: 1rem;
            border-bottom: 1px solid #2a2a2a;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .new-chat-btn {
            background: #2a2a2a;
            border: 1px solid #3a3a3a;
            color: #e3e3e3;
            padding: 0.5rem 1rem;
            border-radius: 8px;
            cursor: pointer;
            font-size: 0.875rem;
            transition: background 0.2s;
            flex: 1;
        }

        .new-chat-btn:hover {
            background: #3a3a3a;
        }

        .chat-history {
            flex: 1;
            overflow-y: auto;
            padding: 1rem 0.5rem;
        }

        .history-item {
            padding: 0.75rem;
            margin-bottom: 0.5rem;
            border-radius: 8px;
            cursor: pointer;
            transition: background 0.2s;
            font-size: 0.875rem;
            color: #b0b0b0;
            border: 1px solid transparent;
        }

        .history-item:hover {
            background: #2a2a2a;
        }

        .history-item.active {
            background: #2a2a2a;
            border-color: #4a4a4a;
            color: #e3e3e3;
        }

        .history-title {
            font-weight: 500;
            margin-bottom: 0.25rem;
        }

        .history-preview {
            font-size: 0.75rem;
            color: #666;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }

        .main-content {
            flex: 1;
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
            margin-bottom: 1rem;
            line-height: 1.6;
        }

        .message-content p:last-child {
            margin-bottom: 0;
        }

        .message-content strong {
            font-weight: 600;
            color: #f0f0f0;
        }

        .message-content em {
            font-style: italic;
            color: #d0d0d0;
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
            background: rgba(13, 13, 13, 0.9);
            border: 1px solid #2a2a2a;
            border-radius: 8px;
            padding: 0.75rem;
            margin-top: 0.75rem;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', monospace;
            font-size: 0.8rem;
            max-height: 400px;
            overflow-y: auto;
            line-height: 1.5;
        }
        
        .debug-entry {
            margin-bottom: 0.5rem;
            padding: 0.4rem;
            background: #1a1a1a;
            border-radius: 4px;
            border-left: 3px solid #4a4a4a;
            color: #d0d0d0;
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
        
        .debug-document {
            background: #151515;
            padding: 0.3rem 0.5rem;
            margin-top: 0.25rem;
            margin-left: 1rem;
            border-radius: 4px;
            font-size: 0.75rem;
            color: #a0a0a0;
        }
        
        .debug-score {
            color: #10a37f;
            font-weight: bold;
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
    <div class="app-container">
        <div class="sidebar">
            <div class="sidebar-header">
                <button class="new-chat-btn" id="new-chat-btn">+ New Chat</button>
            </div>
            <div class="chat-history" id="chat-history">
                <!-- Chat history will be populated here -->
            </div>
        </div>
        
        <div class="main-content">
            <div class="header">
                <div class="message-icon" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">K</div>
                <h1>KFCRIS Research Copilot <span style="font-size: 0.75rem; color: #888; margin-left: 0.5rem;">({{ model_name }})</span></h1>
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
        </div>
    </div>

    <script>
        const chatContainer = document.getElementById('chat-container');
        const chatMessages = document.getElementById('chat-messages');
        const chatForm = document.getElementById('chat-form');
        const chatInput = document.getElementById('chat-input');
        const sendButton = document.getElementById('send-button');
        const emptyState = document.getElementById('empty-state');
        const chatHistory = document.getElementById('chat-history');
        const newChatBtn = document.getElementById('new-chat-btn');

        // Chat history management
        let conversations = JSON.parse(localStorage.getItem('kfcris_conversations') || '[]');
        let currentConversationId = null;

        function generateId() {
            return Date.now().toString(36) + Math.random().toString(36).substr(2);
        }

        function saveConversation(id, title, messages) {
            const convIndex = conversations.findIndex(c => c.id === id);
            if (convIndex >= 0) {
                conversations[convIndex] = { id, title, messages, updatedAt: Date.now() };
            } else {
                conversations.unshift({ id, title, messages, updatedAt: Date.now() });
            }
            // Keep only last 50 conversations
            conversations = conversations.slice(0, 50);
            localStorage.setItem('kfcris_conversations', JSON.stringify(conversations));
            renderChatHistory();
        }

        function renderChatHistory() {
            chatHistory.innerHTML = '';
            conversations.forEach(conv => {
                const item = document.createElement('div');
                item.className = 'history-item' + (conv.id === currentConversationId ? ' active' : '');
                item.innerHTML = `
                    <div class="history-title">${conv.title}</div>
                    <div class="history-preview">${conv.messages[conv.messages.length - 1]?.content?.substring(0, 50) || ''}...</div>
                `;
                item.onclick = () => loadConversation(conv.id);
                chatHistory.appendChild(item);
            });
        }

        function loadConversation(id) {
            const conv = conversations.find(c => c.id === id);
            if (!conv) return;
            
            currentConversationId = id;
            chatMessages.innerHTML = '';
            emptyState.style.display = 'none';
            
            conv.messages.forEach(msg => {
                addMessage(msg.content, msg.isUser, msg.sources);
            });
            
            renderChatHistory();
        }

        function startNewChat() {
            currentConversationId = generateId();
            chatMessages.innerHTML = '';
            emptyState.style.display = 'block';
            renderChatHistory();
        }

        newChatBtn.addEventListener('click', startNewChat);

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

        function addMessage(content, isUser = false, sources = null, saveToHistory = true) {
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
            
            const textP = document.createElement('div');
            // Convert newlines to HTML line breaks and preserve formatting
            const formattedContent = content
                .replace(/\\n\\n/g, '</p><p>')  // Double newlines = new paragraphs
                .replace(/\\n/g, '<br>')       // Single newlines = line breaks
                .replace(/\\*\\*([^*]+)\\*\\*/g, '<strong>$1</strong>')  // Bold text
                .replace(/\\*([^*]+)\\*/g, '<em>$1</em>');             // Italic text
            textP.innerHTML = '<p>' + formattedContent + '</p>';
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

            // Save to conversation history
            if (saveToHistory && currentConversationId) {
                const conv = conversations.find(c => c.id === currentConversationId);
                const message = { content, isUser, sources, timestamp: Date.now() };
                
                if (conv) {
                    conv.messages.push(message);
                    if (isUser && conv.messages.length === 1) {
                        // Update title with first user message
                        conv.title = content.substring(0, 50) + (content.length > 50 ? '...' : '');
                    }
                } else {
                    // Create new conversation
                    const title = isUser ? (content.substring(0, 50) + (content.length > 50 ? '...' : '')) : 'New Chat';
                    conversations.unshift({
                        id: currentConversationId,
                        title,
                        messages: [message],
                        updatedAt: Date.now()
                    });
                }
                
                localStorage.setItem('kfcris_conversations', JSON.stringify(conversations));
                renderChatHistory();
            }
        }

        function showThinking() {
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
            text.textContent = 'Analyzing';
            
            const dots = document.createElement('div');
            dots.className = 'thinking-dots';
            dots.innerHTML = '<span></span><span></span><span></span>';
            
            indicator.appendChild(text);
            indicator.appendChild(dots);
            contentDiv.appendChild(indicator);
            
            // Add debug panel
            const debugPanel = document.createElement('div');
            debugPanel.className = 'debug-panel';
            debugPanel.id = 'debug-panel';
            contentDiv.appendChild(debugPanel);

            thinkingDiv.appendChild(icon);
            thinkingDiv.appendChild(contentDiv);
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
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span>Analyzing: "${data.query}"`;
                    break;
                    
                case 'analyzing_folders':
                    entry.className += ' analyzing';
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span>Identifying relevant folders...`;
                    break;
                    
                case 'folders_identified':
                    entry.className += ' found';
                    let folderHtml = `<span class="debug-time">${timeStr}</span>Looking in:`;
                    data.folders.forEach(f => {
                        folderHtml += `<div class="debug-document">• ${f.category.replace(/_/g, ' ')} (relevance: ${f.score})</div>`;
                    });
                    entry.innerHTML = folderHtml;
                    break;
                    
                case 'searching':
                    entry.className += ' processing';
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span>Searching documents...`;
                    break;
                    
                case 'boosting_schedule':
                    entry.className += ' processing';
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span>📅 ${data.status}`;
                    break;
                    
                case 'schedule_prioritized':
                    entry.className += ' found';
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span>✅ Found ${data.original_schedule_count} schedule docs, selected ${data.final_hits} (latest: ${data.latest_date})`;
                    break;
                    
                case 'document_analyzed':
                    entry.className += ' found';
                    const folderType = data.folder_type.length > 0 ? data.folder_type.join(', ').toLowerCase().replace(/_/g, ' ') : 'general';
                    entry.innerHTML = `
                        <span class="debug-time">${timeStr}</span>
                        Found: ${data.source} 
                        <span class="debug-score">[${(data.score * 100).toFixed(0)}% match]</span>
                    `;
                    break;
                    
                case 'generating':
                    entry.className += ' processing';
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span>Generating response...`;
                    break;
                    
                case 'complete':
                    entry.className += ' complete';
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span>✓ Complete (${data.total_time.toFixed(1)}s total)`;
                    break;
                    
                default:
                    entry.innerHTML = `<span class="debug-time">${timeStr}</span>${type}: ${JSON.stringify(data)}`;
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

            // Initialize conversation if needed
            if (!currentConversationId) {
                currentConversationId = generateId();
            }

            addMessage(question, true);
            chatInput.value = '';
            chatInput.style.height = 'auto';
            
            sendButton.disabled = true;
            chatInput.disabled = true;
            
            showThinking();

            try {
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
                    const lines = buffer.split('\\n\\n');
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

        // Initialize
        renderChatHistory();
        if (conversations.length === 0) {
            startNewChat();
        }
    </script>
</body>
</html>
"""

@app.get("/")
def home():
    return render_template_string(HTML, model_name=LLM_MODEL)

@app.post("/ask")
def ask_form():
    q = request.form.get("q","").strip()
    return ask_api_impl(q, html=True)

@app.post("/api/ask")
def ask_api():
    data = request.get_json(force=True)
    q = data.get("q","").strip()
    debug = data.get("debug", False)  # Default to non-streaming JSON
    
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
    
    # Check query type for intelligent document routing
    timeline_keywords = ['timeline', 'schedule', 'project plan', 'phases', 'dates', 'milestones', 'when', 'time']
    is_timeline_query = any(keyword in q.lower() for keyword in timeline_keywords)
    
    summary_keywords = ['summary', 'about', 'overview', 'what is', 'describe', 'project', 'purpose', 'objective', 'goal', 'scope']
    is_summary_query = any(keyword in q.lower() for keyword in summary_keywords) and not is_timeline_query
    
    if is_timeline_query:
        yield send_event('searching', {'status': 'Searching broadly for schedule documents...'})
        hits = vs.search(q_emb, top_k=80)
        
        yield send_event('boosting_schedule', {'status': 'Applying smart prioritization (dates, folders, relevance)...'})
        
        # Count PROJECT_SCHEDULE docs before prioritization
        original_schedule_count = sum(1 for i, score in hits if 'PROJECT_SCHEDULE' in vs.meta[i].get('folder_context', []))
        
        # Apply smart prioritization
        hits = prioritize_documents_smart(hits, vs.meta, is_timeline_query=True, max_results=6)
        
        # Find latest date among selected documents
        latest_date = None
        for i, score in hits:
            meta = vs.meta[i]
            if 'PROJECT_SCHEDULE' in meta.get('folder_context', []):
                doc_date = extract_date_from_filename(meta['source'])
                if doc_date.year > 1900:
                    if latest_date is None or doc_date > latest_date:
                        latest_date = doc_date
        
        date_info = latest_date.strftime('%d/%m/%Y') if latest_date else 'No date detected'
        yield send_event('schedule_prioritized', {
            'original_schedule_count': original_schedule_count, 
            'final_hits': len(hits),
            'latest_date': date_info
        })
    elif is_summary_query:
        yield send_event('searching', {'status': 'Searching broadly for proposal documents...'})
        hits = vs.search(q_emb, top_k=50)  # Expand search to catch low-ranking proposal docs
        
        # For summary queries, ensure proposal documents are included by boosting them
        proposal_indices = []
        for i, meta in enumerate(vs.meta):
            if 'PROPOSAL' in meta.get('folder_context', []):
                proposal_indices.append(i)
        
        yield send_event('proposal_boost', {
            'proposal_docs_found': len(proposal_indices),
            'boosting_proposals': len(proposal_indices) > 0
        })
        
        # Add proposal documents with artificial boost if they're missing from search
        hit_indices = {i for i, score in hits}
        missing_proposals = [i for i in proposal_indices if i not in hit_indices]
        
        for prop_idx in missing_proposals:
            # Add with a reasonable score to ensure they're considered
            hits.append((prop_idx, 0.6))  # Above average similarity score
    else:
        yield send_event('searching', {'status': f'Searching top {TOP_K} documents...'})
        hits = vs.search(q_emb, top_k=TOP_K)
    
    yield send_event('documents_found', {'count': len(hits)})
    
    contexts = []
    chosen = []
    
    # For timeline queries, use ONLY the most recent PROJECT_SCHEDULE document
    if is_timeline_query:
        most_recent_schedule = None
        most_recent_date = None
        
        for i, score in hits:
            meta = vs.meta[i]
            if 'PROJECT_SCHEDULE' in meta.get('folder_context', []):
                doc_date = extract_date_from_filename(meta['source'])
                if doc_date.year > 1900:  # Valid date found
                    if most_recent_date is None or doc_date > most_recent_date:
                        most_recent_schedule = (i, score)
                        most_recent_date = doc_date
        
        if most_recent_schedule:
            i, score = most_recent_schedule
            meta = vs.meta[i]
            folder_info = meta.get('folder_context', [])
            
            doc_info = {
                'rank': 1,
                'source': meta['source'],
                'chunk_id': meta['chunk_id'],
                'score': float(score),
                'folder_type': folder_info,
                'text_preview': meta['text'][:200] + '...' if len(meta['text']) > 200 else meta['text']
            }
            
            yield send_event('document_analyzed', doc_info)
            yield send_event('timeline_single_source', {
                'selected_file': meta['source'],
                'date': most_recent_date.strftime('%d/%m/%Y')
            })
            
            context_prefix = f"[1] {meta['source']}"
            if folder_info:
                context_prefix += f" [Type: {', '.join(folder_info)}]"
            context_prefix += f" / chunk {meta['chunk_id']}:\n"
            contexts.append(context_prefix + meta['text'])
            chosen.append(meta)
    elif is_summary_query:
        # For summary queries, intelligently prioritize technical proposal documents
        technical_proposal_hits = []
        scope_hits = []
        other_proposal_hits = []
        other_hits = []
        
        for i, score in hits:
            meta = vs.meta[i]
            source = meta['source'].lower()
            
            if 'PROPOSAL' in meta.get('folder_context', []):
                # Prioritize technical proposal and scope documents
                if ('عرض' in meta['source'] and 'فني' in meta['source']) or 'العرض الفني' in meta['source']:
                    # Technical proposal (العرض الفني) - ABSOLUTE PRIORITY for summaries
                    technical_proposal_hits.append((i, score + 5.0))
                elif 'نطاق' in meta['source'] or 'scope' in source:
                    # Scope of work (نطاق العمل)
                    scope_hits.append((i, score + 1.5))
                else:
                    other_proposal_hits.append((i, score + 1.0))
            else:
                other_hits.append((i, score))
        
        # Sort each category by score and combine intelligently
        technical_proposal_hits.sort(key=lambda x: x[1], reverse=True)
        scope_hits.sort(key=lambda x: x[1], reverse=True)
        other_proposal_hits.sort(key=lambda x: x[1], reverse=True)
        other_hits.sort(key=lambda x: x[1], reverse=True)
        
        # For summary queries, prioritize proposal documents more heavily
        # Use: Technical Proposal (2) + Scope (1) + Other Proposals (1) + Others (2)
        priority_hits = (technical_proposal_hits[:2] + 
                        scope_hits[:1] + 
                        other_proposal_hits[:1] + 
                        other_hits[:2])
        
        proposal_found = len(technical_proposal_hits) > 0 or len(scope_hits) > 0
        
        yield send_event('summary_routing', {
            'technical_proposals_found': len(technical_proposal_hits),
            'scope_docs_found': len(scope_hits),
            'other_proposal_hits': len(other_proposal_hits),
            'total_hits_searched': len(hits),
            'total_selected': len(priority_hits),
            'prioritizing_technical_docs': proposal_found,
            'sample_filenames': [vs.meta[i]['source'] for i, _ in hits[:5]] if len(hits) > 0 else []
        })
        
        for rank, (i, score) in enumerate(priority_hits):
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
    else:
        # For non-timeline/non-summary queries, use multiple sources as before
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
    
    # Enhanced prompt for timeline queries
    if is_timeline_query:
        prompt = f"""Context:\n{chr(10).join(contexts)}\n\nQuestion: {q}\n\nIMPORTANT: You MUST extract the EXACT timeline information from the provided PROJECT_SCHEDULE documents. 

LANGUAGE RULE: If the question is in ENGLISH, answer COMPLETELY in English only. If in ARABIC, answer COMPLETELY in Arabic only. NEVER mix languages.

Format your answer as:
**Phase [Number] - [Phase Name]** ([Duration])

• [Task 1] - [Exact Date]
• [Task 2] - [Exact Date]

Use proper line breaks and spacing for readability.
Use ONLY the actual dates, phases, and deliverables from the Excel schedule documents. Do NOT make up generic phases or dates.

Answer:"""
    elif is_summary_query:
        prompt = f"""Context:\n{chr(10).join(contexts)}\n\nQuestion: {q}\n\nINSTRUCTIONS FOR PROJECT SUMMARY:
You are answering about the WRTH Research Methodology project. Use ONLY the information from the provided context documents.

MANDATORY REQUIREMENTS:
1. Extract the EXACT project details from the documents above
2. Use the EXACT project name, institutions, and details mentioned in the context
3. Quote directly from the documents when describing objectives, deliverables, and methodology
4. Reference specific document names (e.g., "According to the Technical Proposal document...")
5. NEVER add information not present in the provided context
6. If the context mentions specific entities like "المعهد الملكي للفنون التقليدية" (Royal Institute of Traditional Arts), use the EXACT names
7. Pay special attention to: timeline/duration, King Faisal Center involvement, specific deliverables, methodology details

Structure your answer with:
- Project Overview (from document content)
- Main Objectives (exact quotes)
- Key Deliverables (exact details)
- Timeline/Duration (if mentioned)
- Implementing Organization (exact name from documents)

CRITICAL: This question is in ENGLISH, so you MUST answer in ENGLISH ONLY.
Answer:"""
    else:
        prompt = f"""Context:\n{chr(10).join(contexts)}\n\nQuestion: {q}\n\nIMPORTANT RULES:
- Answer ONLY using information from the provided context documents above
- If the context doesn't contain relevant information, respond: "I don't have specific information about this in the provided documents. Could you ask about something more specific from the project files?"
- NEVER use general knowledge about research methodology
- NEVER make assumptions or generate generic information
- Extract EXACT details from the documents

Answer:"""
    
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
        with app.app_context():
            return render_template_string(HTML, model_name=LLM_MODEL, **resp) if html else jsonify(resp)
    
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
            return render_template_string(HTML, model_name=LLM_MODEL, answer=answer, sources="")
        return jsonify({"answer": answer, "sources": []})
    
    # For research questions, use RAG
    # Get relevant folders for the query
    relevant_folders = get_relevant_folders(q)
    
    q_emb = embed_texts(embedder, [q])
    
    # Check query type for intelligent document routing
    timeline_keywords = ['timeline', 'schedule', 'project plan', 'phases', 'dates', 'milestones', 'when', 'time']
    is_timeline_query = any(keyword in q.lower() for keyword in timeline_keywords)
    
    summary_keywords = ['summary', 'about', 'overview', 'what is', 'describe', 'project', 'purpose', 'objective', 'goal', 'scope']
    is_summary_query = any(keyword in q.lower() for keyword in summary_keywords) and not is_timeline_query
    
    if is_timeline_query:
        # For timeline queries, search more broadly and use smart prioritization
        hits = vs.search(q_emb, top_k=80)  # Get even more results for smart filtering
        
        # Apply smart prioritization that considers dates, folders, and relevance
        hits = prioritize_documents_smart(hits, vs.meta, is_timeline_query=True, max_results=6)
    elif is_summary_query:
        # For summary queries, search broadly to ensure proposal documents are included
        hits = vs.search(q_emb, top_k=50)  # Expand search to catch low-ranking proposal docs
        
        # For summary queries, ensure proposal documents are included by boosting them
        proposal_indices = []
        for i, meta in enumerate(vs.meta):
            if 'PROPOSAL' in meta.get('folder_context', []):
                proposal_indices.append(i)
        
        # Add proposal documents with artificial boost if they're missing from search
        hit_indices = {i for i, score in hits}
        missing_proposals = [i for i in proposal_indices if i not in hit_indices]
        
        for prop_idx in missing_proposals:
            # Add with a reasonable score to ensure they're considered
            hits.append((prop_idx, 0.6))  # Above average similarity score
    else:
        hits = vs.search(q_emb, top_k=TOP_K)
    
    contexts = []
    chosen = []
    
    # For timeline queries, use ONLY the most recent PROJECT_SCHEDULE document
    if is_timeline_query:
        most_recent_schedule = None
        most_recent_date = None
        
        for i, score in hits:
            meta = vs.meta[i]
            if 'PROJECT_SCHEDULE' in meta.get('folder_context', []):
                doc_date = extract_date_from_filename(meta['source'])
                if doc_date.year > 1900:  # Valid date found
                    if most_recent_date is None or doc_date > most_recent_date:
                        most_recent_schedule = (i, score)
                        most_recent_date = doc_date
        
        if most_recent_schedule:
            i, score = most_recent_schedule
            meta = vs.meta[i]
            folder_info = meta.get('folder_context', [])
            
            context_prefix = f"[1] {meta['source']}"
            if folder_info:
                context_prefix += f" [Type: {', '.join(folder_info)}]"
            context_prefix += f" / chunk {meta['chunk_id']}:\n"
            contexts.append(context_prefix + meta['text'])
            chosen.append(meta)
    elif is_summary_query:
        # For summary queries, intelligently prioritize technical proposal documents
        technical_proposal_hits = []
        scope_hits = []
        other_proposal_hits = []
        other_hits = []
        
        for i, score in hits:
            meta = vs.meta[i]
            source = meta['source'].lower()
            
            if 'PROPOSAL' in meta.get('folder_context', []):
                # Prioritize technical proposal and scope documents
                if ('عرض' in meta['source'] and 'فني' in meta['source']) or 'العرض الفني' in meta['source']:
                    # Technical proposal (العرض الفني) - ABSOLUTE PRIORITY for summaries
                    technical_proposal_hits.append((i, score + 5.0))
                elif 'نطاق' in meta['source'] or 'scope' in source:
                    # Scope of work (نطاق العمل)
                    scope_hits.append((i, score + 1.5))
                else:
                    other_proposal_hits.append((i, score + 1.0))
            else:
                other_hits.append((i, score))
        
        # Sort each category by score and combine intelligently
        technical_proposal_hits.sort(key=lambda x: x[1], reverse=True)
        scope_hits.sort(key=lambda x: x[1], reverse=True)
        other_proposal_hits.sort(key=lambda x: x[1], reverse=True)
        other_hits.sort(key=lambda x: x[1], reverse=True)
        
        # For summary queries, prioritize proposal documents more heavily
        # Use: Technical Proposal (2) + Scope (1) + Other Proposals (1) + Others (2)
        priority_hits = (technical_proposal_hits[:2] + 
                        scope_hits[:1] + 
                        other_proposal_hits[:1] + 
                        other_hits[:2])
        
        for rank, (i, score) in enumerate(priority_hits):
            meta = vs.meta[i]
            folder_info = meta.get('folder_context', [])
            context_prefix = f"[{rank+1}] {meta['source']}"
            if folder_info:
                context_prefix += f" [Type: {', '.join(folder_info)}]"
            context_prefix += f" / chunk {meta['chunk_id']}:\n"
            contexts.append(context_prefix + meta['text'])
            chosen.append(meta)
    else:
        # For non-timeline/non-summary queries, use multiple sources as before
        for rank, (i, score) in enumerate(hits):
            meta = vs.meta[i]
            folder_info = meta.get('folder_context', [])
            context_prefix = f"[{rank+1}] {meta['source']}"
            if folder_info:
                context_prefix += f" [Type: {', '.join(folder_info)}]"
            context_prefix += f" / chunk {meta['chunk_id']}:\n"
            contexts.append(context_prefix + meta['text'])
            chosen.append(meta)
            if len(contexts) >= RETURN_K:
                break
    
    # Enhanced prompt for timeline queries
    if is_timeline_query:
        prompt = f"""Context:\n{chr(10).join(contexts)}\n\nQuestion: {q}\n\nIMPORTANT: You MUST extract the EXACT timeline information from the provided PROJECT_SCHEDULE documents. 

LANGUAGE RULE: If the question is in ENGLISH, answer COMPLETELY in English only. If in ARABIC, answer COMPLETELY in Arabic only. NEVER mix languages.

Format your answer as:
**Phase [Number] - [Phase Name]** ([Duration])

• [Task 1] - [Exact Date]
• [Task 2] - [Exact Date]

Use proper line breaks and spacing for readability.
Use ONLY the actual dates, phases, and deliverables from the Excel schedule documents. Do NOT make up generic phases or dates.

Answer:"""
    elif is_summary_query:
        prompt = f"""Context:\n{chr(10).join(contexts)}\n\nQuestion: {q}\n\nINSTRUCTIONS FOR PROJECT SUMMARY:
You are answering about the WRTH Research Methodology project. Use ONLY the information from the provided context documents.

MANDATORY REQUIREMENTS:
1. Extract the EXACT project details from the documents above
2. Use the EXACT project name, institutions, and details mentioned in the context
3. Quote directly from the documents when describing objectives, deliverables, and methodology
4. Reference specific document names (e.g., "According to the Technical Proposal document...")
5. NEVER add information not present in the provided context
6. If the context mentions specific entities like "المعهد الملكي للفنون التقليدية" (Royal Institute of Traditional Arts), use the EXACT names
7. Pay special attention to: timeline/duration, King Faisal Center involvement, specific deliverables, methodology details

Structure your answer with:
- Project Overview (from document content)
- Main Objectives (exact quotes)
- Key Deliverables (exact details)
- Timeline/Duration (if mentioned)
- Implementing Organization (exact name from documents)

CRITICAL: This question is in ENGLISH, so you MUST answer in ENGLISH ONLY.
Answer:"""
    else:
        prompt = f"""Context:\n{chr(10).join(contexts)}\n\nQuestion: {q}\n\nIMPORTANT RULES:
- Answer ONLY using information from the provided context documents above
- If the context doesn't contain relevant information, respond: "I don't have specific information about this in the provided documents. Could you ask about something more specific from the project files?"
- NEVER use general knowledge about research methodology
- NEVER make assumptions or generate generic information
- Extract EXACT details from the documents

Answer:"""
    
    answer = call_ollama(SYSTEM_PROMPT, prompt, LLM_MODEL, OLLAMA_URL)
    sources = format_citations(chosen) if "[" in answer else ""
    
    if html:
        with app.app_context():
            return render_template_string(HTML, model_name=LLM_MODEL, answer=answer, sources=sources)
    return jsonify({"answer": answer, "sources": chosen if sources else []})

if __name__ == "__main__":
    # waitress avoids Flask dev server in production; good defaults
    from waitress import serve
    serve(app, host="127.0.0.1", port=8008)