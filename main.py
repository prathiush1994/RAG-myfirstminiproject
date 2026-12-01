from fastapi import FastAPI
from pydantic import BaseModel
import json
import chromadb
import ollama

app = FastAPI()

with open("data/company_hr.json", "r") as file:
    data = json.load(file)

chroma_client = chromadb.PersistentClient(path=("./Document"))
collections = chroma_client.get_or_create_collection(name="document")


def text_embedding(text):
    response = ollama.embed(
        model="nomic-embed-text",
        input=text
    )
    return response["embeddings"][0]


def store_document(data):

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    for item in data:
        ids.append(str(item["id"]))
        documents.append(str(item["content"]))
        embeddings.append(text_embedding(item["content"]))
        metadatas.append({
            "department": item["department"],
            "title": item["title"]
        })

    collections.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

store_document(data)

class QuestionRequest(BaseModel):
    question: str


def user_prompt(content, question):
    return f"""
        Answer the question using document content below:
        Document content : {content}
        Question : {question}
        instructions :
         - use only the provided document context.
         - Give a clear and simple answer.
         - if the answer is not available in the context, say that
         the imformatio was not found.
    """


@app.post("/ask")
def ask_question(request: QuestionRequest):
    if collections.count() == 0:
        return {"message": "No documents available"}

    question_embedded = text_embedding(request.question)
    result = collections.query(
        query_embeddings=question_embedded,
        n_results=min(3, collections.count())
    )
    retrieve_chunks = result["documents"][0]
    content = "\n".join(retrieve_chunks)

    response = ollama.chat(
        model="llama3.2:1b",
        messages=[
            {
                "role": "system",
                "content": "you are a document question-answer assistance"
            },
            {
                "role": "user",
                "content": user_prompt(content, request.question)
            }
        ]
    )

    return {
        "question": request.question,
        "Answer": response["message"]["content"]
    }
