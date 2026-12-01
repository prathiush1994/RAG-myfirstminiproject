from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import json
import chromadb
import ollama
import math
from pathlib import Path

# Validated with file is there or not and file open error
file_path = Path("data/company_hr.json")
if not file_path.is_file():
    raise FileNotFoundError("Company_")
try:
    with open(file_path, "r") as file:
        data = json.load(file)
except json.JSONDecodeError:
    raise ValueError("the json file contain invalid JSON data")
except OSError as error:
    raise RuntimeError("Unable to read the JSON file", error)
if not data:
    raise ValueError("The JSON file is empty")

app = FastAPI()
chroma_client = chromadb.PersistentClient(path=("./Document"))
collections = chroma_client.get_or_create_collection(name="document")


def text_embedding(text):
    # Validation - checking the input text is valid
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input must contain meaningful text")
    
    response = ollama.embed(model="nomic-embed-text", input=text)

    # Validation - return expect embedding response
    if not hasattr(response, "embeddings"):
        raise ValueError("Ollama returned no embeddings")

    embedding_data = response.embeddings

    # Validation - return must contain atlead one embeddings
    if not isinstance(embedding_data, list) or not embedding_data:
        raise ValueError("Ollama return no embeddings")

    embedding = embedding_data[0]

    # Validation - generated embedded is non-empty numberical vector
    if (
        not isinstance(embedding, list)
        or not embedding
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in embedding
        )
    ):
        raise ValueError("Generated embedding contain invalid value")
    return embedding


def store_document(data):

    # Validation - ensure the input contain a valid collection
    if not isinstance(data, list) or not data:
        raise ValueError("Document data must be not empty list")

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    for item in data:
        # Validate - each item represent as dict
        if not isinstance(item, dict):
            raise ValueError("Each document must be dictonary")

        # Validate - check the field of all are available
        required_field = ["id", "department", "title", "content"]
        if not all(field in item for field in required_field):
            raise ValueError("Document is missing required field")

        # Validate id - need to be number 
        if item["id"] is None or isinstance(item["id"], bool):
            raise ValueError("Document ID cannot be empty")
        
        documents_id = str(item["id"]).strip()

        if not documents_id:
            raise ValueError("Docuemnt ID cannot be empty")

        # Validation - conent contain meaning full text
        if (
            not isinstance(item["content"], str)
            or not item["content"].strip()
        ):
            raise ValueError("Document has empty or invalid content")

        ids.append(documents_id)
        documents.append(str(item["content"]))
        embeddings.append(text_embedding(item["content"]))
        metadatas.append(
            {"department": item["department"], "title": item["title"]}
        )

    collections.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )


store_document(data)


# validation - Ensure there is at least one character
class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1)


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
    # Validation - quesiton contain only space.
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    # Validate - any documnet in vector database
    if collections.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="Upload a document"
        )

    question_embedded = text_embedding(request.question)

    # Validate - quesiton embedded was generated successfull
    if (
        not isinstance(question_embedded, list)
        or not question_embedded
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in question_embedded
        )
    ):
        raise HTTPException(
            status_code=400,
            detail="Unable to generate a valid question embedding"
        )

    result = collections.query(
        query_embeddings=question_embedded,
        n_results=min(3, collections.count())
    )
    retrieve_chunks = result["documents"][0]

    # Validate - any document we received check again
    if not retrieve_chunks:
        raise HTTPException(
            status_code=404,
            detail="No retrieve document found"
        )

    # Validate - Ensure chuck contain meaningful text
    retrieve_chunks = [
        chunks for chunks in retrieve_chunks
        if isinstance(chunks, str) and chunks.strip()
    ]
    if not retrieve_chunks:
        raise HTTPException(
            status_code=404,
            detail="Retrieve chunks contain no valuable Text"
        )

    content = "\n".join(retrieve_chunks)

    response = ollama.chat(
        model="llama3.2:1b",
        messages=[
            {
                "role": "system",
                "content": "you are a document question-answer assistance",
            },
            {
                "role": "user",
                "content": user_prompt(content, request.question)
            },
        ],
    )
    # Validate - LLM generate meaningful answer or not
    answer = response.message.content
    if not isinstance(answer, str) or not answer.strip():
        raise HTTPException(
            status_code=500,
            detail="LLM return empty or invalid answer"
        )

    return {
        "question": request.question,
        "Answer": answer
    }
