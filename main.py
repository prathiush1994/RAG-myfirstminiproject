from fastapi import FastAPI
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

