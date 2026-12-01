from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import chromadb
import ollama
import hashlib
import math
import json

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
chroma_client = chromadb.PersistentClient(path=("./path"))
# Optimization - collection to keep the chunk-based records separate
collection = chroma_client.get_or_create_collection(
    name="document_chunks_v2"
    )


def text_embedding(text):
    # Validation - checking the input text is valid
    if isinstance(text, str):
        if not text.strip():
            raise ValueError("Input cannt be empty")
        input_text = text
        single_input = True
    elif isinstance(text, list):
        if not text or not all(
            isinstance(item, str) and item.strip()
            for item in text
        ):
            raise ValueError("embedded text must contain valid text")
        input_text = text
        single_input = False
    else:
        raise ValueError("Invalid embedding input type")

    # OPTIMIZATION - send multiple input in one embedding request
    response = ollama.embed(model="nomic-embed-text", input=text)

    # Validation - return expect embedding response
    if not hasattr(response, "embeddings"):
        raise ValueError("Ollama returned no embeddings")

    embedding_data = response.embeddings

    # Validation - return must contain atlead one embeddings
    if not isinstance(embedding_data, list) or not embedding_data:
        raise ValueError("Ollama return no embeddings")

    # Validation - generated embedded is non-empty numberical vector
    for embedding in embedding_data:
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
            raise ValueError("Invalid embedding values")
    # OPTIMIZATION - ensure the number of generated embedding match the input count
    expected_count = 1 if single_input else len(input_text)
    if len(embedding_data) != expected_count:
        raise ValueError("Embedding count does not match input count")

    # OPTIMIZATION - preserve the original single-text
    if single_input:
        return embedding_data[0]

    return embedding_data


# Optimization = split document into smaller chunks 
def split_into_chunks(text, chunks_size=800, overlap=120):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunks_size, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + int(chunks_size * 0.6):
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break

        #OPTIMIZATION - reuse the previous chunk
        start = end - overlap
    return chunks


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

        # Validation - content cannot be empty    
        if not isinstance(item["content"], str) or not item["content"].strip():
            raise ValueError("Document content cant be empty")

        document_id = str(item["id"]).strip()

        if not document_id:
            raise ValueError("Docuemnt ID cannot be empty")

        # OPTIMIZATION - divide the complete document in small overlapping

        chunks = split_into_chunks(item["content"])

        new_ids = []
        new_documents = []
        new_metadatas = []

        for index, chunk in enumerate(chunks):

            # Optimization - generate consistence unique IDS
            chunk_hash = hashlib.sha256(chunk.encode("utf-8")).hexdigest()

            chunks_id = hashlib.sha256(
                f"{document_id}:{index}:{chunk_hash}".encode("utf-8")
            ).hexdigest()

            new_ids.append(chunks_id)
            new_documents.append(chunk)
            new_metadatas.append({
                "document_id": document_id,
                "department": item["department"],
                "title": item["title"],
                "chunk_index": index,
                "content_hash": chunk_hash
            })
        # Optimization - retrieve existing chunks to aviod regenerating unchanges embedding
        existing = collection.get(
            where={"document_id": document_id},
            include=["metadatas"]
        )

        existing_chunks = dict(zip(
            existing["ids"],
            existing["metadatas"]
        ))

        # Optimization - identifly chunks are new or whose content has changed
        changed_indices = [
            index
            for index, metadata in enumerate(new_metadatas)
            if (
                new_ids[index] not in existing_chunks
                or existing_chunks[new_ids[index]].get("content_hash")
                != metadata["content_hash"]
            )
        ]

        # Optimization - Generated embedded only for new change chunks
        if changed_indices:
            changed_chunks = [
                new_documents[index] for index in changed_indices
            ]

            changed_embeddings = text_embedding(changed_chunks)

            for index, embedding_vector in zip(
                changed_indices, changed_embeddings
            ):
                ids.append(new_ids[index])
                documents.append(new_documents[index])
                embeddings.append(embedding_vector)
                metadatas.append(new_metadatas[index])

        # Optimization - remove chunk when a document has beed modified
        current_ids = set(new_ids)
        outdated_ids = [
            old_id
            for old_id in existing["ids"]
            if old_id not in current_ids
        ]

        if outdated_ids:
            collection.delete(ids=outdated_ids)

        # Optimization - store all new and change chunks together

        if ids:
            collection.upsert(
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
    if collection.count() == 0:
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

    # Optimization - Maximum number of chunks to retrieve
    top_k = 4

    # Optimization - retrieve chunks with metadata and distance.
    result = collection.query(
        query_embeddings=[question_embedded],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )
    retrieve_chunks = result["documents"][0]
    retrieve_metadata = result["metadatas"][0]

    # Validate - any document we received check again
    if not retrieve_chunks:
        raise HTTPException(
            status_code=404,
            detail="No retrieve document found"
        )

    # Optimization - combine each chunk with its source info
    context_part = []
    for chunks, metadata in zip(retrieve_chunks, retrieve_metadata):
        if isinstance(chunks, str) and chunks.strip():
            context_part.append(
                f"""
                Department: {metadata.get('department', 'Unknown')}
                Document: {metadata.get('title', 'Unknown')}
                Content: {chunks}
                """
            )

    context = "\n".join(context_part)
    # Validate - Ensure content have meaningful available
    if not context.strip():
        raise HTTPException(
            status_code=404,
            detail="No valid context available"
        )
    response = ollama.chat(
        model="llama3.2:1b",
        messages=[
            {
                "role": "system",
                "content": "you are a document question-answer assistance",
            },
            {
                "role": "user",
                "content": user_prompt(context, request.question)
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
