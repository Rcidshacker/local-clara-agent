# --- Warning Suppressors (Clean Console) ---
import warnings
import os
import logging

# Suppress Pydantic serialization warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

# Suppress deprecation warnings (duckduckgo_search renamed)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Suppress ChromaDB telemetry errors
os.environ["ANONYMIZED_TELEMETRY"] = "False"
logging.getLogger("chromadb.telemetry").setLevel(logging.ERROR)

# Suppress other noisy loggers
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

# --- Main Imports ---
import uvicorn
from fastapi import FastAPI
import gradio as gr
from agent.workflows import agent_app

app = FastAPI()

# --- 1. Premium CSS with Glassmorphism & Animations ---
custom_css = """
/* Import Google Font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* {
    font-family: 'Inter', sans-serif !important;
}

/* Dark Background with Gradient */
body, .gradio-container {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%) !important;
    min-height: 100vh;
}

/* Main Container */
.main {
    max-width: 1400px !important;
    margin: 0 auto !important;
    padding: 2rem !important;
}

/* Header Styling */
#title {
    font-size: 2.5rem !important;
    font-weight: 700 !important;
    background: linear-gradient(135deg, #58a6ff 0%, #a371f7 50%, #f778ba 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-align: center;
    margin-bottom: 0.5rem !important;
    animation: glow 3s ease-in-out infinite alternate;
}

@keyframes glow {
    from { filter: drop-shadow(0 0 5px rgba(88, 166, 255, 0.3)); }
    to { filter: drop-shadow(0 0 20px rgba(163, 113, 247, 0.5)); }
}

#subtitle {
    font-size: 1rem !important;
    color: #8b949e !important;
    text-align: center;
    margin-bottom: 2rem !important;
    font-weight: 400;
}

/* Glassmorphism Card Effect */
.glass-card {
    background: rgba(22, 27, 34, 0.8) !important;
    backdrop-filter: blur(20px) !important;
    -webkit-backdrop-filter: blur(20px) !important;
    border: 1px solid rgba(48, 54, 61, 0.8) !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3) !important;
}

/* Chat Container */
#chatbot {
    background: rgba(22, 27, 34, 0.6) !important;
    backdrop-filter: blur(10px) !important;
    border: 1px solid rgba(48, 54, 61, 0.6) !important;
    border-radius: 16px !important;
    padding: 1rem !important;
}

/* Chat Messages */
.message {
    border-radius: 12px !important;
    padding: 1rem 1.25rem !important;
    margin: 0.5rem 0 !important;
    animation: slideIn 0.3s ease-out;
}

@keyframes slideIn {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

/* User Message */
.message.user {
    background: linear-gradient(135deg, rgba(56, 139, 253, 0.15) 0%, rgba(56, 139, 253, 0.05) 100%) !important;
    border-left: 3px solid #58a6ff !important;
}

/* Bot Message */
.message.bot {
    background: linear-gradient(135deg, rgba(63, 185, 80, 0.15) 0%, rgba(63, 185, 80, 0.05) 100%) !important;
    border-left: 3px solid #3fb950 !important;
}

/* Input Field */
#msg textarea {
    background: rgba(22, 27, 34, 0.8) !important;
    border: 1px solid rgba(48, 54, 61, 0.8) !important;
    border-radius: 12px !important;
    color: #c9d1d9 !important;
    padding: 1rem !important;
    font-size: 1rem !important;
    transition: all 0.3s ease !important;
}

#msg textarea:focus {
    border-color: #58a6ff !important;
    box-shadow: 0 0 0 3px rgba(88, 166, 255, 0.2) !important;
    outline: none !important;
}

#msg textarea::placeholder {
    color: #6e7681 !important;
}

/* Primary Button */
#send-btn {
    background: linear-gradient(135deg, #238636 0%, #2ea043 100%) !important;
    border: none !important;
    border-radius: 12px !important;
    color: white !important;
    font-weight: 600 !important;
    padding: 0.75rem 2rem !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 12px rgba(46, 160, 67, 0.3) !important;
}

#send-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(46, 160, 67, 0.4) !important;
}

/* Secondary Button */
#clear-btn {
    background: rgba(110, 118, 129, 0.2) !important;
    border: 1px solid rgba(110, 118, 129, 0.4) !important;
    border-radius: 12px !important;
    color: #8b949e !important;
    font-weight: 500 !important;
    padding: 0.75rem 1.5rem !important;
    transition: all 0.3s ease !important;
}

#clear-btn:hover {
    background: rgba(110, 118, 129, 0.3) !important;
    border-color: rgba(110, 118, 129, 0.6) !important;
}

/* Thoughts Panel */
#thoughts-panel {
    background: rgba(22, 27, 34, 0.6) !important;
    backdrop-filter: blur(10px) !important;
    border: 1px solid rgba(48, 54, 61, 0.6) !important;
    border-radius: 16px !important;
    padding: 1.5rem !important;
}

#thoughts-title {
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    color: #c9d1d9 !important;
    margin-bottom: 1rem !important;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

#context-box textarea {
    background: rgba(13, 17, 23, 0.8) !important;
    border: 1px solid rgba(48, 54, 61, 0.4) !important;
    border-radius: 12px !important;
    color: #8b949e !important;
    font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
    font-size: 0.85rem !important;
    line-height: 1.6 !important;
    padding: 1rem !important;
}

/* Status Badges */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.5rem 1rem;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 500;
}

.status-local {
    background: rgba(63, 185, 80, 0.15);
    color: #3fb950;
    border: 1px solid rgba(63, 185, 80, 0.3);
}

.status-web {
    background: rgba(136, 46, 224, 0.15);
    color: #a371f7;
    border: 1px solid rgba(136, 46, 224, 0.3);
}

/* Feature Pills */
.feature-pills {
    display: flex;
    justify-content: center;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-bottom: 2rem;
}

.pill {
    background: rgba(48, 54, 61, 0.5);
    border: 1px solid rgba(48, 54, 61, 0.8);
    border-radius: 20px;
    padding: 0.5rem 1rem;
    font-size: 0.75rem;
    color: #8b949e;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}

.pill-icon {
    font-size: 0.9rem;
}

/* Responsive */
@media (max-width: 768px) {
    #title { font-size: 1.8rem !important; }
    .main { padding: 1rem !important; }
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}

::-webkit-scrollbar-track {
    background: rgba(22, 27, 34, 0.5);
    border-radius: 4px;
}

::-webkit-scrollbar-thumb {
    background: rgba(110, 118, 129, 0.5);
    border-radius: 4px;
}

::-webkit-scrollbar-thumb:hover {
    background: rgba(110, 118, 129, 0.7);
}
"""

# --- 2. The Chat Logic (Gradio 6.x format) ---
def chat_logic(message, history):
    if not message:
        return history, "", ""
    
    # Format history for LangGraph (extract from new format)
    formatted_history = []
    for msg in history:
        if isinstance(msg, dict):
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                formatted_history.append(f"User: {content}")
            elif role == "assistant":
                formatted_history.append(f"AI: {content}")
        elif isinstance(msg, (list, tuple)) and len(msg) == 2:
            formatted_history.append(f"User: {msg[0]}")
            formatted_history.append(f"AI: {msg[1]}")
    
    # Run the Agent
    inputs = {
        "question": message,
        "chat_history": formatted_history
    }
    
    try:
        result = agent_app.invoke(inputs)
    except Exception as e:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": f"⚠️ Error: {e}"})
        return history, "", f"Stack Trace: {e}"
    
    final_answer = result.get("answer", "No answer generated.")
    
    # Format the "Under the Hood" text with better structure
    rewritten = result.get("standalone_query", message)
    raw_context = result.get("context", "No context retrieved.")
    source = result.get("source", "Unknown")
    
    source_emoji = "📚" if source == "Local" else "🌐"
    thought_process = f"""━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{source_emoji} SOURCE: {source.upper()} KNOWLEDGE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🔄 REWRITTEN QUERY:
{rewritten}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📖 RETRIEVED CONTEXT:
{raw_context[:1500]}{'...' if len(raw_context) > 1500 else ''}
"""
    
    # Append in new Gradio 6.x format
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": final_answer})
    
    return history, "", thought_process

# --- 3. The Premium UI Layout ---
with gr.Blocks(
    theme=gr.themes.Base(
        primary_hue="blue",
        secondary_hue="purple",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Inter")
    ),
    css=custom_css,
    title="CLaRa Agent | Ultimate RAG"
) as demo:
    
    # Header
    gr.HTML("""
        <div style="text-align: center; padding: 1rem 0;">
            <h1 id="title">🧠 CLaRa Agent</h1>
            <p id="subtitle">Ultimate Agentic RAG with HyDE, Graph Memory & Web Search</p>
            <div class="feature-pills">
                <span class="pill"><span class="pill-icon">🔍</span> HyDE Search</span>
                <span class="pill"><span class="pill-icon">🕸️</span> Graph RAG</span>
                <span class="pill"><span class="pill-icon">💭</span> Memory</span>
                <span class="pill"><span class="pill-icon">🌐</span> Web Fallback</span>
                <span class="pill"><span class="pill-icon">⚡</span> Llama 3.1</span>
            </div>
        </div>
    """)
    
    with gr.Row():
        # Left Column: Chat
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="Conversation",
                height=550,
                elem_id="chatbot",
                show_label=False,
                avatar_images=(None, "https://api.dicebear.com/7.x/bottts/svg?seed=clara&backgroundColor=3fb950")
            )
            
            with gr.Row():
                msg = gr.Textbox(
                    placeholder="💬 Ask me anything about Quantum Computing...",
                    show_label=False,
                    elem_id="msg",
                    scale=4
                )
                submit_btn = gr.Button("Send ➜", variant="primary", elem_id="send-btn", scale=1)
            
            with gr.Row():
                clear_btn = gr.Button("🗑️ Clear Chat", elem_id="clear-btn")
                gr.HTML("<div style='flex:1'></div>")  # Spacer
        
        # Right Column: Thoughts Panel
        with gr.Column(scale=2, elem_id="thoughts-panel"):
            gr.HTML("""
                <div id="thoughts-title">
                    <span>⚙️</span> Agent Reasoning
                </div>
            """)
            thoughts = gr.TextArea(
                placeholder="The agent's thought process, retrieved context, and graph connections will appear here...",
                lines=22,
                elem_id="context-box",
                interactive=False,
                show_label=False
            )

    # Interactions
    msg.submit(chat_logic, [msg, chatbot], [chatbot, msg, thoughts])
    submit_btn.click(chat_logic, [msg, chatbot], [chatbot, msg, thoughts])
    
    def clear_memory():
        return [], "", ""
    clear_btn.click(clear_memory, None, [chatbot, msg, thoughts])
    
    # Footer
    gr.HTML("""
        <div style="text-align: center; padding: 2rem 0 1rem; color: #6e7681; font-size: 0.8rem;">
            Built with 💙 using DSPy, LangGraph, ChromaDB & NetworkX
        </div>
    """)

# Mount to FastAPI
app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
