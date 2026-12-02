# College Notice Helpdesk (RAG)

A question-answering assistant for college students. College information (handbook, syllabus,
placement rules, exam notices) is spread across long PDFs. This project lets a student ask a
question in plain language and get a short answer **with the document name and page number**.
If the answer is not in the documents, the bot does **not guess**. It says so and logs the question
so an admin can see which information is missing.

Built and tested on a real 100+ page college handbook.

## How it works

```
ONE TIME (ingest.py)
PDFs -> text per page -> chunks (800 chars, 100 overlap) -> embeddings -> ChromaDB

EVERY QUESTION (Streamlit UI -> FastAPI POST /ask -> rag.py)
question -> embedding -> top 3 similar chunks from ChromaDB
   |-- best match too far (distance > 0.40)    -> "not found" + log to CSV
   |-- else chunks + question -> LLM (Ollama, local)
          |-- LLM replies NOT_FOUND            -> "not found" + log to CSV
          |-- else                             -> answer + sources (file, page)
```

## Tech stack

| Tool | Purpose |
|---|---|
| Python | Whole project |
| pypdf | Extract text from PDFs page by page |
| LangChain text splitter | Split text into overlapping chunks |
| sentence-transformers (`BAAI/bge-small-en-v1.5`) | Embeddings, free and local |
| ChromaDB | Vector database for similarity search |
| Ollama (`llama3.1:8b`) | Local LLM that writes the answer from the retrieved chunks |
| FastAPI | REST API (`/ask`, `/unanswered`, `/health`) |
| Streamlit | Chat UI that calls the REST API |
| Pandas | Analyse the log of unanswered questions |

## Setup

```bash
# 1. Install Ollama from https://ollama.com, then:
ollama pull llama3.1:8b          # on a low-RAM laptop use llama3.2:3b and change LLM_MODEL in config.py

# 2. Python environment
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

# 3. Put your college PDFs in data/ and build the index
python ingest.py
```

## Run

```bash
uvicorn main:app                 # terminal 1: the API  (docs at http://127.0.0.1:8000/docs)
streamlit run app.py             # terminal 2: the chat UI
```

Or test in the terminal without any server: `python chat.py`

| Endpoint | What it does |
|---|---|
| `POST /ask` | `{"question": "..."}` returns the answer, its sources and whether it was answered |
| `GET /unanswered` | Questions the bot could not answer (admin view) |
| `GET /health` | Server status and the LLM in use |

## Tuning and testing

- `python search_test.py` shows retrieved chunks with their distances (lower = more similar). Use it
  to tune `DISTANCE_THRESHOLD` in `config.py`.
- Add questions to `questions.txt` (`question | yes` or `question | no`) and run
  `python evaluate.py` to check that the bot answers what it should and refuses what it should.
- `python analyze_log.py` shows which topics students ask about that the documents do not cover.

## Design decisions

- **Why RAG?** The LLM has never seen this college's documents. Retrieval gives it the right pages
  at question time, so no training is needed.
- **Why a distance threshold?** Vector search always returns the nearest chunks, even for an
  unrelated question. On my handbook, real questions had a best distance of 0.22 to 0.34 and
  off-topic questions (weather, cricket, cooking) 0.48 to 0.50, so the threshold is 0.40.
- **Two guards.** The threshold stops clearly off-topic questions before the LLM is called. Some
  questions still pass it because they share a keyword with the documents (for example "When is IPL
  in SDBI?"). For those, the prompt tells the LLM to reply `NOT_FOUND` when the context lacks the answer.
- **Switched the embedding model.** `all-MiniLM-L6-v2` could not separate real from off-topic
  questions on this data (distance ranges overlapped) and missed the right page for
  "semester 3" vs "Semester III". `bge-small-en-v1.5` fixed both.
- **Temperature 0** for repeatable answers with less guessing.
- **Sources are always shown**, so students can verify an answer in the original document.

## Limitations

- The embedding model is English-only, so questions work best in English. For Hindi/Hinglish
  questions, set `EMBED_MODEL` to `paraphrase-multilingual-MiniLM-L12-v2` and re-run `ingest.py`
  (that model does not use the query prefix, so set `QUERY_PREFIX = ""`).
- The sources list shows every retrieved chunk that passed the threshold, not only the ones the
  LLM actually used.
- Scanned (image-only) PDFs have no extractable text and would need OCR.
- Tables in PDFs can extract as messy text, which can reduce answer quality.
- Only text is indexed, not images or diagrams.

## Data

The documents (the real college handbook) are not included in this repository. Add your own
files to `data/`.
