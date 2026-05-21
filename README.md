# 🤖 AI-Powered Customer Support RAG Agent

> A fully local, free, production-ready Customer Support Agent powered by **Retrieval-Augmented Generation (RAG)**.  
> No API keys. No cloud costs. Runs entirely on your machine.

---

## 🧠 How It Works

```
Your Question
     │
     ▼
[Streamlit UI]
     │
     ▼
[sentence-transformers]   ←── Converts question to vector embedding
     │
     ▼
[ChromaDB]                ←── Finds most relevant chunks from your docs
     │
  top-k chunks
     │
     ▼
[Ollama + Llama 3.2]      ←── Generates a grounded, accurate answer
     │
     ▼
Answer + Source References
```

1. **Ingest** — Your documents are split into chunks, embedded with `all-MiniLM-L6-v2`, and stored in ChromaDB
2. **Retrieve** — Your question is embedded and the most similar chunks are fetched via cosine similarity
3. **Generate** — Llama 3.2 (running locally via Ollama) reads those chunks and writes a grounded answer
4. **Display** — Answer shown in the UI along with the exact source chunks used

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| LLM | Llama 3.2 via Ollama (free, local) |
| Vector Database | ChromaDB (in-memory) |
| Embeddings | `all-MiniLM-L6-v2` via sentence-transformers |
| Text Splitting | LangChain RecursiveCharacterTextSplitter |
| Language | Python 3.9+ |

---

## 📁 Project Structure

```
AI_CUST_SUPPORT/
├── app.py            # Streamlit UI — support desk, ticket history, sidebar
├── rag_engine.py     # Core RAG pipeline — embed, store, retrieve, generate
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

---

## ⚡ Quick Start

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Ollama (free local LLM runner)

**Mac:**
- Download from [ollama.com](https://ollama.com) and install the `.dmg`

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:**
- Download the `.exe` installer from [ollama.com](https://ollama.com)

### 3. Pull the Llama 3.2 model (~2 GB)

```bash
ollama pull llama3.2
```

### 4. Start Ollama (keep this terminal open)

```bash
ollama serve
```

> If you see "address already in use", Ollama is already running — skip this step.

### 5. Run the app

```bash
streamlit run app.py
```

Opens at **http://localhost:8501**

---

## 🚀 Using the App

### Step 1 — Initialize the Agent
- Select model: `llama3.2` (default)
- Check ✅ **"Load sample support docs"**
- Click **"Initialize / Reload Agent"**
- Wait for: `✅ 47 chunks indexed!`

### Step 2 — Submit a Support Ticket
Go to the **Support Desk** tab and type any question:

```
How do I reset my password?
My order hasn't arrived, what should I do?
I was charged twice for one order, help!
How do I return a damaged item?
Why was my card declined?
```

### Step 3 — View the Answer
- AI response appears in the terminal-style green box
- Expand **"Retrieved source chunks"** to see exactly which documents were used

### Step 4 — Check Ticket History
Switch to the **Ticket History** tab to review all previous queries and answers.

---

## 📚 Knowledge Base

### Built-in Sample Documents
The app ships with 5 pre-loaded FAQ documents:

| File | Contents |
|---|---|
| `account_faq.txt` | Password reset, login issues, 2FA, email change |
| `orders_shipping.txt` | Order tracking, delivery times, shipping costs |
| `returns_refunds.txt` | Return window, refund process, damaged items |
| `billing_payments.txt` | Payment methods, card declined, double charges |
| `technical_support.txt` | App issues, sync problems, data export |

### Upload Your Own Documents
Replace the sample docs with your real company knowledge base:

1. Create `.txt` or `.md` files with your content:

```
## How do I return a product?
Email returns@yourstore.com within 30 days with your order number.
Items must be unused and in original packaging.

## What is your refund policy?
Refunds are processed within 5 business days of receiving the return.
```

2. Upload via the **"Upload support documents"** button in the sidebar
3. Click **"Initialize / Reload Agent"** to re-index

Supported formats: `.txt` · `.md` · `.pdf`

---

## ⚙️ Configuration Options

| Setting | Default | Description |
|---|---|---|
| Ollama Model | `llama3.2` | LLM used for answer generation |
| Chunk Size | `500` | Characters per text chunk (smaller = more precise, larger = more context) |
| Top-K Chunks | `3` | Number of document chunks retrieved per query |

### Available Models (all free)

```bash
ollama pull llama3.2      # Recommended — fast, great quality (~2 GB)
ollama pull llama3.1      # Larger, slower, more capable (~4 GB)
ollama pull mistral       # Alternative, very fast (~4 GB)
ollama pull gemma2        # Google's model (~5 GB)
ollama pull phi3          # Microsoft's small model (~2 GB)
```

---

## 🔧 Troubleshooting

### Text box not showing on Support Desk tab
→ You need to click **"Initialize / Reload Agent"** first and see the green success message.

### "Cannot connect to Ollama" error
→ Ollama is not running. Open a terminal and run:
```bash
ollama serve
```

### Verify Ollama is running
```bash
curl http://localhost:11434/api/tags
```
- ✅ Returns JSON → Ollama is running
- ❌ "Connection refused" → Run `ollama serve`

### Model not found error
```bash
ollama pull llama3.2
```

### Slow responses
- Normal on first query (model loads into memory)
- Subsequent queries are faster
- Use `phi3` or `llama3.2` for faster responses on lower-end machines

---

## 🔮 Future Improvements

- [ ] Persistent ChromaDB (keep embeddings between restarts)
- [ ] PDF parsing support via `pypdf`
- [ ] Streaming responses (token-by-token output)
- [ ] L1/L2 ticket triage classification
- [ ] Export ticket history to CSV
- [ ] Multi-language support

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 👤 Author

Built as a portfolio project demonstrating RAG architecture with local LLMs.  
Stack: Python · Streamlit · Ollama · ChromaDB · LangChain · sentence-transformers
