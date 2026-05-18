import os
import sys
import requests
import streamlit as st
from dotenv import load_dotenv
from langsmith import Client
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.agents import create_react_agent, AgentExecutor
import io
from contextlib import redirect_stdout
import re

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg: #0d0d0d;
    --surface: #161616;
    --surface2: #1f1f1f;
    --border: #2a2a2a;
    --accent: #c8f542;
    --accent2: #42f5c8;
    --text: #f0f0f0;
    --muted: #666;
    --danger: #f54242;
}

html, body, .stApp {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif;
}

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* Main container padding */
.block-container { padding: 2rem 2.5rem !important; max-width: 1100px; }

/* Title */
.agent-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: -1px;
    margin-bottom: 0.2rem;
}
.agent-subtitle {
    color: var(--muted);
    font-size: 0.95rem;
    margin-bottom: 2rem;
    font-weight: 300;
}

/* Text inputs */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 1rem !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(200,245,66,0.15) !important;
}
.stTextInput label, .stTextArea label {
    color: var(--muted) !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* Buttons */
.stButton > button {
    background: var(--accent) !important;
    color: #0d0d0d !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    padding: 0.65rem 1.8rem !important;
    letter-spacing: 0.05em;
    transition: all 0.15s ease !important;
    width: 100%;
}
.stButton > button:hover {
    background: #d4ff5a !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(200,245,66,0.3) !important;
}

/* Metric cards */
.metric-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
}
.metric-icon { font-size: 1.4rem; }
.metric-label { color: var(--muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; }
.metric-value { color: var(--text); font-family: 'Space Mono', monospace; font-size: 1rem; font-weight: 700; }

/* Answer box */
.answer-box {
    background: var(--surface2);
    border: 1px solid var(--accent);
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1rem;
    position: relative;
}
.answer-box::before {
    content: 'ANSWER';
    position: absolute;
    top: -10px;
    left: 16px;
    background: var(--accent);
    color: #0d0d0d;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 4px;
    letter-spacing: 0.1em;
}
.answer-text {
    color: var(--text);
    font-size: 1rem;
    line-height: 1.7;
}

/* Thought steps */
.thought-container {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-top: 1rem;
    overflow: hidden;
}
.thought-header {
    padding: 0.75rem 1.2rem;
    border-bottom: 1px solid var(--border);
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: var(--muted);
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.thought-step {
    border-left: 3px solid var(--border);
    margin: 0.75rem 1rem;
    padding: 0.5rem 0.75rem;
    font-size: 0.85rem;
    color: #aaa;
    line-height: 1.6;
    font-family: 'Space Mono', monospace;
    white-space: pre-wrap;
    word-break: break-word;
}
.thought-step.thought { border-color: var(--accent2); color: #87e8d0; }
.thought-step.action { border-color: #f5a742; color: #f5c78a; }
.thought-step.observation { border-color: #a742f5; color: #c887e8; }

/* Section label */
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.5rem;
    margin-top: 1.5rem;
}

/* Divider */
.custom-divider {
    border: none;
    border-top: 1px solid var(--border);
    margin: 1.5rem 0;
}

/* History item */
.history-item {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    cursor: pointer;
    transition: border-color 0.15s;
}
.history-item:hover { border-color: var(--accent); }
.history-query { font-size: 0.85rem; color: var(--text); margin-bottom: 0.25rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.history-meta { font-size: 0.72rem; color: var(--muted); font-family: 'Space Mono', monospace; }

/* Status badge */
.status-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    letter-spacing: 0.05em;
}
.status-success { background: rgba(200,245,66,0.15); color: var(--accent); border: 1px solid rgba(200,245,66,0.3); }
.status-error { background: rgba(245,66,66,0.15); color: var(--danger); border: 1px solid rgba(245,66,66,0.3); }
.status-running { background: rgba(66,245,200,0.15); color: var(--accent2); border: 1px solid rgba(66,245,200,0.3); }

/* Spinner override */
.stSpinner > div { border-top-color: var(--accent) !important; }

/* Selectbox */
.stSelectbox > div > div {
    background: var(--surface2) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
}

/* Expander */
.streamlit-expanderHeader {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []
if "api_keys_set" not in st.session_state:
    st.session_state.api_keys_set = False

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("""
    <div style="font-family:'Space Mono',monospace; font-size:1.1rem; font-weight:700; color:#c8f542; margin-bottom:1.5rem;">
        ⚙ CONFIG
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">API Keys</div>', unsafe_allow_html=True)

    groq_key = st.text_input("GROQ API Key", type="password",
                              value=os.getenv("GROQ_API_KEY", ""),
                              placeholder="gsk_...")
    tavily_key = st.text_input("Tavily API Key", type="password",
                                value=os.getenv("TAVILY_API_KEY", ""),
                                placeholder="tvly-...")
    weather_key = st.text_input("Weatherstack API Key", type="password",
                                 value=os.getenv("WEATHERSTACK_API_KEY", ""),
                                 placeholder="abc123...")

    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

    st.markdown('<div class="section-label">Model</div>', unsafe_allow_html=True)
    model_choice = st.selectbox("", [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "mixtral-8x7b-32768",
        "gemma2-9b-it"
    ], label_visibility="collapsed")

    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)

    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

    st.markdown('<div class="section-label">Query History</div>', unsafe_allow_html=True)
    if st.session_state.history:
        for i, h in enumerate(reversed(st.session_state.history[-5:])):
            st.markdown(f"""
            <div class="history-item">
                <div class="history-query">{h['query'][:60]}{'...' if len(h['query'])>60 else ''}</div>
                <div class="history-meta">{h['status']} · {h['time']}</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown('<div style="color:#444; font-size:0.82rem;">No queries yet</div>', unsafe_allow_html=True)

# ==========================================
# MAIN CONTENT
# ==========================================

st.markdown("""
<div class="agent-title">🤖 AI Research Agent</div>
<div class="agent-subtitle">Powered by LangChain · Groq · Tavily · Weatherstack</div>
""", unsafe_allow_html=True)

# Status metrics
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-icon">🧠</div>
        <div>
            <div class="metric-label">Model</div>
            <div class="metric-value">{model_choice.split('-')[0].upper()}</div>
        </div>
    </div>""", unsafe_allow_html=True)
with col2:
    total = len(st.session_state.history)
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-icon">📊</div>
        <div>
            <div class="metric-label">Queries Run</div>
            <div class="metric-value">{total}</div>
        </div>
    </div>""", unsafe_allow_html=True)
with col3:
    tools_active = sum([bool(groq_key), bool(tavily_key), bool(weather_key)])
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-icon">🔧</div>
        <div>
            <div class="metric-label">Tools Ready</div>
            <div class="metric-value">{tools_active} / 3</div>
        </div>
    </div>""", unsafe_allow_html=True)

st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

# Query input
st.markdown('<div class="section-label">Your Query</div>', unsafe_allow_html=True)

query = st.text_area(
    "",
    placeholder="e.g. Find the capital of Japan and fetch its current weather...",
    height=100,
    label_visibility="collapsed"
)

# Preset queries
st.markdown('<div class="section-label">Quick Presets</div>', unsafe_allow_html=True)
preset_cols = st.columns(3)
presets = [
    "Find capital of India and get its weather",
    "What is the latest news about AI?",
    "Get weather in Tokyo and London"
]
preset_clicked = None
for i, (col, preset) in enumerate(zip(preset_cols, presets)):
    with col:
        if st.button(preset[:30] + "…", key=f"preset_{i}"):
            preset_clicked = preset

if preset_clicked:
    query = preset_clicked
    st.rerun()

st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

run_col, _ = st.columns([1, 3])
with run_col:
    run_button = st.button("▶  RUN AGENT", key="run")

# ==========================================
# AGENT LOGIC
# ==========================================

def parse_verbose_output(output: str):
    """Parse verbose agent output into structured steps."""
    steps = []
    lines = output.strip().split('\n')
    current_type = None
    current_content = []

    for line in lines:
        line_clean = line.strip()
        if line_clean.startswith("Thought:"):
            if current_content:
                steps.append({"type": current_type, "content": "\n".join(current_content).strip()})
            current_type = "thought"
            current_content = [line_clean[8:].strip()]
        elif line_clean.startswith("Action:") or line_clean.startswith("Action Input:"):
            if current_content and current_type != "action":
                steps.append({"type": current_type, "content": "\n".join(current_content).strip()})
                current_type = "action"
                current_content = []
            current_content.append(line_clean)
        elif line_clean.startswith("Observation:"):
            if current_content:
                steps.append({"type": current_type, "content": "\n".join(current_content).strip()})
            current_type = "observation"
            current_content = [line_clean[12:].strip()]
        elif line_clean.startswith("Final Answer:"):
            if current_content:
                steps.append({"type": current_type, "content": "\n".join(current_content).strip()})
            current_type = None
            current_content = []
        else:
            if current_type and line_clean:
                current_content.append(line_clean)

    if current_content and current_type:
        steps.append({"type": current_type, "content": "\n".join(current_content).strip()})

    return [s for s in steps if s["content"]]


def run_agent(query: str, groq_key: str, tavily_key: str, weather_key: str,
              model: str, temperature: float):

    os.environ["GROQ_API_KEY"] = groq_key
    os.environ["TAVILY_API_KEY"] = tavily_key
    os.environ["WEATHERSTACK_API_KEY"] = weather_key

    search_tool = TavilySearchResults(max_results=2)

    @tool
    def get_weather_data(city: str) -> str:
        """Fetch current weather information for a city."""
        url = (f"https://api.weatherstack.com/current?"
               f"access_key={weather_key}&query={city}")
        response = requests.get(url)
        data = response.json()
        if "current" not in data:
            return f"Could not fetch weather data for {city}"
        return (f"City: {city}\n"
                f"Temperature: {data['current']['temperature']}°C\n"
                f"Weather: {data['current']['weather_descriptions'][0]}\n"
                f"Humidity: {data['current']['humidity']}%")

    llm = ChatGroq(model_name=model, temperature=temperature, api_key=groq_key)

    lc_client = Client()
    prompt = lc_client.pull_prompt("hwchase17/react")

    tools = [search_tool, get_weather_data]
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    # Capture verbose stdout
    verbose_buffer = io.StringIO()
    with redirect_stdout(verbose_buffer):
        result = agent_executor.invoke({"input": query})

    verbose_out = verbose_buffer.getvalue()
    return result["output"], verbose_out


# ==========================================
# RUN & DISPLAY
# ==========================================

if run_button and query.strip():
    if not all([groq_key, tavily_key, weather_key]):
        st.markdown("""
        <div style="background:rgba(245,66,66,0.1); border:1px solid rgba(245,66,66,0.3);
             border-radius:8px; padding:1rem; color:#f54242; font-size:0.88rem;">
            ⚠ Please fill in all API keys in the sidebar before running.
        </div>
        """, unsafe_allow_html=True)
    else:
        import datetime
        with st.spinner("Agent is thinking..."):
            try:
                answer, verbose = run_agent(
                    query, groq_key, tavily_key, weather_key,
                    model_choice, temperature
                )
                status = "✓ success"

                # Save to history
                st.session_state.history.append({
                    "query": query,
                    "answer": answer,
                    "verbose": verbose,
                    "status": status,
                    "time": datetime.datetime.now().strftime("%H:%M")
                })

                # Display answer
                st.markdown(f"""
                <div class="answer-box">
                    <div class="answer-text">{answer}</div>
                </div>
                """, unsafe_allow_html=True)

                # Parse and display thought steps
                steps = parse_verbose_output(verbose)
                if steps:
                    st.markdown('<div class="section-label" style="margin-top:1.5rem;">Agent Reasoning</div>',
                                unsafe_allow_html=True)
                    st.markdown('<div class="thought-container">', unsafe_allow_html=True)
                    st.markdown('<div class="thought-header">🔍 CHAIN OF THOUGHT</div>', unsafe_allow_html=True)
                    for step in steps:
                        label_map = {"thought": "💭 THOUGHT", "action": "⚡ ACTION", "observation": "👁 OBSERVATION"}
                        label = label_map.get(step["type"], step["type"].upper())
                        st.markdown(f"""
                        <div class="thought-step {step['type']}">
                            <strong style="font-size:0.68rem; letter-spacing:0.1em; opacity:0.7;">{label}</strong><br>
                            {step['content']}
                        </div>
                        """, unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                # Raw verbose expander
                with st.expander("📋 Raw Agent Output"):
                    st.code(verbose, language="text")

            except Exception as e:
                st.markdown(f"""
                <div style="background:rgba(245,66,66,0.1); border:1px solid rgba(245,66,66,0.3);
                     border-radius:8px; padding:1rem; color:#f54242; font-size:0.88rem;">
                    ❌ <strong>Error:</strong> {str(e)}
                </div>
                """, unsafe_allow_html=True)

elif run_button and not query.strip():
    st.markdown("""
    <div style="background:rgba(245,167,66,0.1); border:1px solid rgba(245,167,66,0.3);
         border-radius:8px; padding:1rem; color:#f5a742; font-size:0.88rem;">
        ⚠ Please enter a query first.
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# FOOTER
# ==========================================

st.markdown('<hr class="custom-divider" style="margin-top:3rem;">', unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; color:#333; font-family:'Space Mono',monospace; font-size:0.7rem; letter-spacing:0.1em;">
    BUILT WITH LANGCHAIN · GROQ · TAVILY · STREAMLIT
</div>
""", unsafe_allow_html=True)