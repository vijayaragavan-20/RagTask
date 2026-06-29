from fastapi import FastAPI
from pydantic import BaseModel

from rag.retriever import search_policy
from services.llm import ask_llm

class QuestionRequest(BaseModel):
    question: str


app = FastAPI(
    title="RAG Chatbot"
)


@app.get("/")
def root():
    return {
        "message": "RAG Chatbot Running"
    }


@app.post("/ask")
def ask_question(data: QuestionRequest):

    context = search_policy(data.question)

    prompt = f"""
you are  document question answering assistant

Use Only the information provided in the context.

If the answer exists in the context, answer it directly.

If the answer cannot be determined from the context, respond exactly:

Information not found in policy document.

Context:
{context}

Question:
{data.question}

"""

    answer = ask_llm(prompt)

    return {
        "question": data.question,
        
        "answer": answer
    }

