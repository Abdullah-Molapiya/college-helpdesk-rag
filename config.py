"""All settings in one place. Change the models or the threshold here."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"            # put your college PDFs here
CHROMA_DIR = BASE_DIR / "chroma_db"     # the vector database is saved here
LOG_FILE = BASE_DIR / "unanswered_log.csv"
COLLECTION_NAME = "college_docs"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small, free, local embedding model (English)
# bge models expect this prefix on the search query (not on the documents)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
LLM_MODEL = "llama3.1:8b"               # Ollama model. On a slow laptop use "llama3.2:3b"

CHUNK_SIZE = 800                        # each chunk is about 800 characters
CHUNK_OVERLAP = 100                     # neighbouring chunks share 100 characters
TOP_K = 3                               # how many best chunks are sent to the LLM
DISTANCE_THRESHOLD = 0.40               # distance above this = "not found in the documents"
                                        # (tune it on your own data with search_test.py)

API_URL = "http://127.0.0.1:8000"       # where the Streamlit app finds the FastAPI server
