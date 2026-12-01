
from pathlib import Path
import json
import math

import chromadb
import ollama

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.document_process import store_document
from services.embedding_process import create_embeddings
from services.prompt_message import messages


# PHASE 3 – VALIDATION (EXISTING)
# Check whether the JSON file exists.
file_path = Path("company_hr.json")

if not file_path.is_file():
    raise FileNotFoundError("company_hr.json file does not exist")


# PHASE 3 – VALIDATION (EXISTING)
# Read the JSON file and handle file errors.
try:
    with open(file_path, "r") as file:
        data = json.load(file)

except json.JSONDecodeError:
    raise ValueError("The JSON file contains invalid JSON data")

except OSError as error:
    raise RuntimeError(f"Unable to read the JSON file: {error}")


# PHASE 3 – VALIDATION (EXISTING)
# Ensure that the JSON file contains a list of documents.
if not isinstance(data, list) or not data:
    raise ValueError("The JSON file must contain a non-empty list")


app = FastAPI()


# PHASE 4 – OPTIMIZATION (EXISTING)
# Use persistent storage so document embeddings remain available.
chroma_client = chromadb.PersistentClient(path="./path")

collection = chroma_client.get_or_create_collection(
    name="document_chunks_v2"
)


# PHASE 4 – OPTIMIZATION (EXISTING)
# Store documents as chunks and generate embeddings.
store_document(data, collection)


class QuestionRequest(BaseModel):

    # PHASE 3 – VALIDATION (EXISTING)
    # Ensure that the question is not empty.
    question: str = Field(..., min_length=1)


# PHASE 5 – TOKEN REDUCTION (ADDED)
# Configure retrieval and context limits in one place.
TOP_K = 4
MAX_CONTEXT_CHUNKS = 3
MAX_CONTEXT_CHARS = 3000
MAX_OUTPUT_TOKENS = 200


def build_context(retrieved_chunks):
    """
    PHASE 5 – TOKEN REDUCTION (ADDED)

    Remove duplicate chunks and limit the amount of
    context sent to the LLM.
    """

    unique_chunks = []
    seen_chunks = set()

    # PHASE 5 – TOKEN REDUCTION (ADDED)
    # Remove duplicate and empty chunks.
    for chunk in retrieved_chunks:

        if not isinstance(chunk, str) or not chunk.strip():
            continue

        cleaned_chunk = chunk.strip()

        if cleaned_chunk not in seen_chunks:
            seen_chunks.add(cleaned_chunk)
            unique_chunks.append(cleaned_chunk)

    # PHASE 5 – TOKEN REDUCTION (ADDED)
    # Keep only the most relevant chunks returned by ChromaDB.
    selected_chunks = unique_chunks[:MAX_CONTEXT_CHUNKS]

    context_parts = []
    total_chars = 0

    for chunk in selected_chunks:

        remaining_chars = MAX_CONTEXT_CHARS - total_chars

        if remaining_chars <= 0:
            break

        # PHASE 5 – TOKEN REDUCTION (ADDED)
        # Include the complete chunk if it fits.
        if len(chunk) <= remaining_chars:
            shortened_chunk = chunk

        else:
            # PHASE 5 – TOKEN REDUCTION (ADDED)
            # If the chunk is too long, try to stop at a word boundary.
            shortened_chunk = chunk[:remaining_chars]

            last_space = shortened_chunk.rfind(" ")

            if last_space > 0:
                shortened_chunk = shortened_chunk[:last_space]

        if shortened_chunk.strip():
            context_parts.append(shortened_chunk)
            total_chars += len(shortened_chunk)

    return "\n\n".join(context_parts)


@app.post("/ask")
def ask_question(request: QuestionRequest):

    # PHASE 3 – VALIDATION (EXISTING)
    # Reject questions containing only spaces.
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    # PHASE 3 – VALIDATION (EXISTING)
    # Check whether documents are available.
    if collection.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents available"
        )

    # PHASE 4 – OPTIMIZATION (EXISTING)
    # Convert the question into an embedding.
    question_embedded = create_embeddings(request.question)

    # PHASE 3 – VALIDATION (EXISTING)
    # Validate the generated question embedding.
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
            status_code=500,
            detail="Invalid question embedding"
        )

    # PHASE 4 – OPTIMIZATION (EXISTING)
    # Retrieve the most relevant chunks from ChromaDB.
    result = collection.query(
        query_embeddings=[question_embedded],
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = result["documents"][0]

    # PHASE 3 – VALIDATION (EXISTING)
    # Check whether retrieval returned any chunks.
    if not retrieved_chunks:
        raise HTTPException(
            status_code=404,
            detail="No relevant document chunks found"
        )

    # PHASE 5 – TOKEN REDUCTION (ADDED)
    # Reduce the retrieved chunks before creating the prompt.
    context = build_context(retrieved_chunks)

    # PHASE 3 – VALIDATION (EXISTING)
    # Ensure that the final context is not empty.
    if not context.strip():
        raise HTTPException(
            status_code=404,
            detail="No valid context available"
        )

    # PHASE 5 – TOKEN REDUCTION (ADDED)
    # Send the reduced context and question to the LLM.
    response = ollama.chat(
        model="llama3.2:1b",
        messages=messages(context, request.question),
        options={
            "temperature": 0.5,
            "num_predict": MAX_OUTPUT_TOKENS
        }
    )

    # PHASE 3 – VALIDATION (EXISTING)
    # Validate the LLM response.
    answer = response.message.content

    if not isinstance(answer, str) or not answer.strip():
        raise HTTPException(
            status_code=500,
            detail="LLM returned an empty answer"
        )

    return {
        "question": request.question,
        "answer": answer
    }
