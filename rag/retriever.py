from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

BASE_DIR = Path(__file__).resolve().parent.parent

CHROMA_DIR = BASE_DIR / "rag" / "chromadb"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=str(CHROMA_DIR),
    embedding_function=embeddings
)


def search_policy(question: str, k: int = 5):

    docs = db.similarity_search_with_score(
        question,
        k=k
    )

    context = []

    for doc, score in docs:
        print(f"Score: {score}")
        print(doc.page_content[:300])
        print("----------------")

        context.append(doc.page_content)

    return "\n\n".join(context)