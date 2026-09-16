"""Read a CSV, turn each row into one Document, embed it, load it into pgvector.

One row = one document (no fixed-size chunking): a CSV row is already a
self-contained unit, and splitting it would strip a fact from its identifying
columns.
"""

import os
import sys

import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector

load_dotenv("/Users/rushabh/Coding/.env")  # shared key across projects

PG_CONN = os.getenv("PG_CONN", "postgresql+psycopg://langchain:langchain@localhost:6024/langchain")
CSV_PATH = os.getenv("CSV_PATH", "./data/sample.csv")
COLLECTION = os.getenv("COLLECTION_NAME", "csv_rows")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# A column is "text" if its name looks like a text field, or if it holds
# strings long enough to be prose rather than a label/id. Tune both for your CSV.
TEXT_COLUMN_HINTS = {
    "title", "name", "subject", "headline", "text", "body", "content",
    "description", "summary", "abstract", "question", "answer", "comment",
    "review", "notes", "message",
}
MIN_AVG_TEXT_LEN = 25


def pick_text_columns(df: pd.DataFrame) -> list[str]:
    """Generic heuristic: string columns whose values look like prose."""
    text_cols = []
    for col in df.columns:
        # is_string_dtype covers both pandas' object columns and the newer
        # dedicated str dtype (pandas 3.x).
        if not pd.api.types.is_string_dtype(df[col]):
            continue
        values = df[col].dropna().astype(str)
        if values.empty:
            continue
        if col.strip().lower() in TEXT_COLUMN_HINTS or values.str.len().mean() >= MIN_AVG_TEXT_LEN:
            text_cols.append(col)

    # Fallbacks so any CSV still produces usable page_content.
    if not text_cols:
        text_cols = [c for c in df.columns if pd.api.types.is_string_dtype(df[c])]
    if not text_cols:
        text_cols = list(df.columns)
    return text_cols


def row_to_document(row: pd.Series, text_cols: list[str]) -> Document:
    # Label each field so the LLM (and you, reading a hit) knows what it's looking at.
    page_content = "\n".join(
        f"{col}: {row[col]}" for col in text_cols if pd.notna(row[col])
    )
    metadata = {
        col: (None if pd.isna(row[col]) else str(row[col]))
        for col in row.index
        if col not in text_cols
    }
    return Document(page_content=page_content, metadata=metadata)


def main() -> None:
    if not os.path.exists(CSV_PATH):
        sys.exit(f"CSV not found at {CSV_PATH!r}. Set CSV_PATH in .env")

    df = pd.read_csv(CSV_PATH)
    if df.empty:
        sys.exit(f"{CSV_PATH} has no rows.")

    text_cols = pick_text_columns(df)
    meta_cols = [c for c in df.columns if c not in text_cols]
    print(f"Rows: {len(df)}")
    print(f"page_content columns: {text_cols}")
    print(f"metadata columns:     {meta_cols}")

    docs = [row_to_document(row, text_cols) for _, row in df.iterrows()]

    print(f"Embedding with {EMBED_MODEL} (first run downloads the model)...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    # pre_delete_collection=True makes re-runs idempotent: the collection is
    # dropped and rebuilt, so you never get duplicate rows from a second ingest.
    store = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION,
        connection=PG_CONN,
        pre_delete_collection=True,
    )
    store.add_documents(docs)
    print(f"Loaded {len(docs)} documents into collection {COLLECTION!r}.")


if __name__ == "__main__":
    main()
