# 🤖 RAG Chatbot — Groq + Astra DB + LangChain + Streamlit

A production-ready Retrieval-Augmented Generation (RAG) application that lets you
chat with your PDF documents using Groq's Llama3 model and DataStax Astra DB as
the vector store.

---

## 🏗️ Tech Stack

| Layer | Technology |
|---|---|
| LLM | Groq API — `llama3-8b-8192` |
| Vector Database | DataStax Astra DB (Cassandra-compatible) |
| Orchestration | LangChain |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` (free, local) |
| UI | Streamlit |
| Language | Python 3.10+ |

---

## 📋 Prerequisites

- Python 3.10 or newer
- A **Groq API key** → https://console.groq.com/keys (free tier available)
- A **DataStax Astra DB** account → https://astra.datastax.com (free tier available)

---

## 🚀 Setup Instructions

### 1. Clone / download the project

```bash
git clone <your-repo-url>
cd rag-chatbot
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.template .env
```

Open `.env` and fill in your real credentials:

```env
GROQ_API_KEY=gsk_...
ASTRA_DB_APPLICATION_TOKEN=AstraCS:...
ASTRA_DB_ID=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
```

#### How to get Astra DB credentials

1. Sign in at https://astra.datastax.com
2. Create a new **Serverless (Vector)** database (choose any region, name it anything)
3. Once the database is **Active**, copy the **Database ID** from the dashboard
4. Go to **Settings → Tokens**, generate a token with the **Database Administrator** role
5. Copy the token value (starts with `AstraCS:`)

#### How to get a Groq API key

1. Sign in at https://console.groq.com
2. Go to **API Keys → Create API Key**
3. Copy the key (starts with `gsk_`)

### 5. Run the Streamlit app

```bash
streamlit run app.py
```

The app will open automatically at **http://localhost:8501**

---

## 🖥️ How to Use

1. **Upload PDFs** — Use the sidebar file uploader to select one or more PDF files.
2. **Process documents** — Click **⚙️ Process Documents**. The app will:
   - Extract text from the PDFs
   - Split text into overlapping chunks (1000 chars, 150 overlap)
   - Generate embeddings using `all-MiniLM-L6-v2`
   - Store everything in Astra DB
3. **Ask questions** — Type your question in the chat input at the bottom.
   The app will retrieve the most relevant chunks and generate a grounded answer.

---

## 🗂️ Project Structure

```
rag-chatbot/
├── app.py              # Main application (single file)
├── requirements.txt    # Python dependencies
├── .env.template       # Environment variable template
├── .env                # Your actual credentials (DO NOT COMMIT)
└── README.md           # This file
```

---

## ⚠️ Error Handling

| Scenario | Behaviour |
|---|---|
| Missing API keys | App shows a descriptive error and stops |
| Astra DB connection failure | App shows the error message and stops |
| PDF processing failure | Error is shown in the sidebar |
| LLM response failure | Error is shown inline in the chat |
| Question with no context | LLM replies: "I don't have enough information…" |

---

## 🔧 Configuration Tuning

All key parameters are clearly commented in `app.py`:

- `chunk_size` / `chunk_overlap` — RecursiveCharacterTextSplitter settings
- `k=4` — number of chunks retrieved per query
- `temperature=0.2` — LLM creativity (lower = more factual)
- `table_name="rag_chatbot_docs"` — Astra DB table name
- `model_name="llama3-8b-8192"` — Groq model (swap to `llama3-70b-8192` for higher quality)

---

## 🔒 Security Notes

- Never commit your `.env` file — add it to `.gitignore`
- The `.env.template` file is safe to commit (it contains no real credentials)
- All API keys are loaded via `python-dotenv` and never hard-coded

---

## 📜 License

MIT — use freely.
