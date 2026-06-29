from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent.parent

PDF_DIR = BASE_DIR / "documents"
CHROMA_DIR = BASE_DIR / "rag" / "chromadb"


def ingest_documents():

    documents = []

    pdf_files = list(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        raise Exception("No PDFs found in documents folder")

    for pdf in pdf_files:
        loader = PyPDFLoader(str(pdf))
        documents.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=90,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    print(f"Stored {len(chunks)} chunks in ChromaDB")


if __name__ == "__main__":
    ingest_documents()