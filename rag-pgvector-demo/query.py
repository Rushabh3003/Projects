"""Ask a question: retrieve the k nearest CSV rows, then (optionally) answer with Claude.

    python query.py "your question here"

Retrieval always runs and always prints. Generation only happens if
ANTHROPIC_API_KEY is set -- otherwise you get retrieval-only output and a clean exit.
"""

import os
import sys

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector

load_dotenv("/Users/rushabh/Coding/.env")  # shared key across projects

PG_CONN = os.getenv("PG_CONN", "postgresql+psycopg://langchain:langchain@localhost:6024/langchain")
COLLECTION = os.getenv("COLLECTION_NAME", "csv_rows")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Opus 5 is the default; override with ANTHROPIC_MODEL in .env.
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5")
K = 4

PROMPT = """Answer the question using ONLY the retrieved rows below.
If they do not contain the answer, say exactly: "The retrieved rows don't answer that."
Do not use outside knowledge. Cite the rows you used by their number.

Retrieved rows:
{context}

Question: {question}
"""


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('Usage: python query.py "your question"')
    question = " ".join(sys.argv[1:])

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    store = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION,
        connection=PG_CONN,
    )

    # Lower score = closer, since PGVector defaults to cosine distance.
    hits = store.similarity_search_with_score(question, k=K)
    if not hits:
        sys.exit(f"No results. Is collection {COLLECTION!r} ingested?")

    print(f"\nQuestion: {question}")
    print(f"\n--- Retrieved {len(hits)} rows (cosine distance, lower is closer) ---")
    for i, (doc, score) in enumerate(hits, start=1):
        snippet = doc.page_content.replace("\n", " | ")[:300]
        print(f"\n[{i}] distance={score:.4f}")
        print(f"    {snippet}")
        if doc.metadata:
            print(f"    metadata: {doc.metadata}")

    if not os.getenv("ANTHROPIC_API_KEY"):
        print("\nANTHROPIC_API_KEY not set -- retrieval-only mode. Set it in .env to generate an answer.")
        return

    from langchain_anthropic import ChatAnthropic

    context = "\n\n".join(
        f"[{i}] {doc.page_content}" for i, (doc, _) in enumerate(hits, start=1)
    )
    llm = ChatAnthropic(model=ANTHROPIC_MODEL, max_tokens=2048)
    answer = llm.invoke(PROMPT.format(context=context, question=question))

    print(f"\n--- Answer ({ANTHROPIC_MODEL}) ---")
    print(answer.text if hasattr(answer, "text") else answer.content)


if __name__ == "__main__":
    main()
