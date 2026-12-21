from fastapi import FastAPI
from pydantic import BaseModel
from databricks.vector_search.client import VectorSearchClient
from databricks_langchain import ChatDatabricks
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Initialize FastAPI app
app = FastAPI(title="Altera RAG API", version="1.0.0")

# 2. Connect to Vector Search Index & LLM (same config as your notebook)
vsc = VectorSearchClient(disable_notice=True)
index = vsc.get_index(
    endpoint_name="altera_vs_endpoint",
    index_name="altera_poc.datasheet_rag.doc_chunks_index",
)

llm = ChatDatabricks(
    endpoint="databricks-meta-llama-3-3-70b-instruct",
    temperature=0.1,
    max_tokens=600,
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an Altera FPGA technical support assistant. "
        "Answer the user's question strictly using ONLY the datasheet context below. "
        "Preserve exact voltage, frequency, and part number values. "
        "Always cite the Section Title at the end of your answer. "
        "If the answer is not in the context, say 'I cannot find that in the provided datasheet.'\n\n"
        "Context:\n{context}",
    ),
    ("human", "{question}"),
])

# 3. Core RAG function (same ask_altera_bot from your notebook)
def ask_altera_bot(question: str) -> dict:
    search_res = index.similarity_search(
        query_text=question,
        columns=["chunk_id", "section_title", "content"],
        num_results=6,
        query_type="HYBRID",
    )
    rows = search_res.get("result", {}).get("data_array", [])

    context_blocks = [f"[{row[1]}]\n{row[2]}" for row in rows]
    formatted_context = "\n\n---\n\n".join(context_blocks)

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": formatted_context, "question": question})

    return {
        "answer": answer,
        "sources": [{"chunk_id": row[0], "section": row[1]} for row in rows],
    }

# 4. Define the JSON request schema
class QuestionRequest(BaseModel):
    question: str

# 5. GET endpoint: read-only health check
@app.get("/health")
def health_check():
    return {"status": "ok"}

# 6. POST endpoint: accepts JSON question, returns JSON answer + sources
@app.post("/api/ask")
def ask_endpoint(payload: QuestionRequest):
    return ask_altera_bot(payload.question)


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    vote: str  # "up" or "down"

@app.post("/api/feedback")
def submit_feedback(payload: FeedbackRequest):
    # Right now we print/log it; in production this writes to a Delta table
    print(f"[FEEDBACK] vote={payload.vote} | q={payload.question}")
    return {"status": "recorded", "vote": payload.vote}

