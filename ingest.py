"""
Step 1 (run once, and again whenever the documents in data/ change):
read the PDFs -> split into chunks -> create embeddings -> store them in ChromaDB.

Run:  python ingest.py
"""
import re

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_NAME, DATA_DIR
from common import embed, get_client


def clean(text: str) -> str:
    """Remove extra spaces and blank lines."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_documents():
    """Extract page-wise text from every PDF (and .txt/.md) in data/."""
    pages, skipped = [], []
    for path in sorted(DATA_DIR.glob("*")):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            found = 0
            for page_no, page in enumerate(reader.pages, start=1):
                text = clean(page.extract_text() or "")
                if text:
                    pages.append({"text": text, "source": path.name, "page": page_no})
                    found += 1
            if found == 0:
                skipped.append(path.name)  # scanned/image-only PDF: no text could be extracted
        elif suffix in (".txt", ".md"):
            text = clean(path.read_text(encoding="utf-8", errors="ignore"))
            if text:
                pages.append({"text": text, "source": path.name, "page": 1})
    return pages, skipped


def main():
    DATA_DIR.mkdir(exist_ok=True)
    pages, skipped = load_documents()

    if skipped:
        print(f"WARNING: no text could be extracted from these files (scanned images?): {skipped}")
    if not pages:
        print("No readable PDF found in data/. Add your PDFs and run this again.")
        return
    print(f"Pages loaded: {len(pages)}")

    # Chunking: split long text into small overlapping pieces. The page number is kept as
    # metadata so every answer can show its source (file name and page).
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    ids, docs, metas = [], [], []
    for p in pages:
        for j, piece in enumerate(splitter.split_text(p["text"])):
            ids.append(f"{p['source']}|p{p['page']}|c{j}")
            docs.append(piece)
            metas.append({"source": p["source"], "page": p["page"]})
    print(f"Chunks created: {len(docs)}")

    # Embeddings: the "meaning" of each chunk as a list of numbers
    print("Creating embeddings (the model is downloaded on the first run)...")
    vectors = embed(docs)

    # Store in ChromaDB. The old collection is deleted first so there are no duplicates.
    client = get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    batch = 500
    for start in range(0, len(docs), batch):
        end = start + batch
        collection.add(ids=ids[start:end], documents=docs[start:end],
                       embeddings=vectors[start:end], metadatas=metas[start:end])

    print(f"Done. {collection.count()} chunks stored in ChromaDB.")


if __name__ == "__main__":
    main()
