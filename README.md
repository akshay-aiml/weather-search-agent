# 🤖 Agentix

An AI-powered research agent built with **LangChain**, **Groq**, **Tavily**, and **Weatherstack** — featuring a sleek Streamlit UI for real-time web search and live weather lookups.

---

## ✨ Features

- 🔍 **Web Search** — Powered by Tavily for real-time internet search
- 🌤️ **Live Weather** — Fetch current weather for any city via Weatherstack
- 🧠 **ReAct Agent** — LangChain's ReAct framework for step-by-step reasoning
- ⚡ **Groq LLM** — Ultra-fast inference with `llama-3.3-70b-versatile`
- 🖥️ **Streamlit UI** — Clean dark-themed interface with chain-of-thought visualization
- 📜 **Query History** — Keeps track of your past queries in the sidebar

---

## 🗂️ Project Structure

```
agentix/
├── Agent_demo.ipynb     # Experiment notebook
├── app.py              # Streamlit UI
├── main.py              # Entry point
├── .env                # API keys (not committed)
├── requirements.txt    # Python dependencies
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/akshay-aiml/agentix.git
cd agentix
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up environment variables

Copy the example file and fill in your API keys:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
WEATHERSTACK_API_KEY=your_weatherstack_api_key
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

---

## 🔑 API Keys

| Service | Purpose | Get it at |
|---|---|---|
| [Groq](https://console.groq.com) | LLM inference | console.groq.com |
| [Tavily](https://app.tavily.com) | Web search | app.tavily.com |
| [Weatherstack](https://weatherstack.com) | Live weather | weatherstack.com |

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| LLM | Groq (`llama-3.3-70b-versatile`) |
| Agent Framework | LangChain ReAct |
| Web Search | Tavily |
| Weather | Weatherstack API |
| UI | Streamlit |
| Prompt Hub | LangSmith |

---

## 💡 Example Queries

- `Find the capital of India and get its current weather`
- `Find the capital of Maharashtra and get its current weather`
- `What are the latest developments in AI?`
- `What is the weather in Tokyo and New York right now?`
- `Who won the latest cricket World Cup?`

---

## 📦 requirements.txt

```
langchain
langchain-groq
langchain-community
langsmith
tavily-python
streamlit
python-dotenv
requests
```

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

[MIT](LICENSE)

---

> Built with ❤️ using LangChain + Groq + Streamlit
