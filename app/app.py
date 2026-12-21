import uuid
import os
from datetime import datetime
import streamlit as st
from databricks.vector_search.client import VectorSearchClient
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

# --- Configuration ---
VS_ENDPOINT = "altera_vs_endpoint"
VS_INDEX = "altera_poc.datasheet_rag.doc_chunks_index"
LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"
FEEDBACK_TABLE = "altera_poc.datasheet_rag.user_feedback"

st.set_page_config(page_title="Altera Agilex 5 Assistant", page_icon="⚡", layout="centered")
st.title("⚡ Altera Agilex 5 E-Series Assistant")
st.caption("Hybrid RAG (Docling + Vector Search) with Source Citations & Human-in-the-Loop Feedback")

@st.cache_resource
def load_clients():
    w = WorkspaceClient()
    host = os.getenv("DATABRICKS_HOST") or w.config.host
    if host and not host.startswith("http"):
        host = f"https://{host}"

    client_id = os.getenv("DATABRICKS_CLIENT_ID") or w.config.client_id
    client_secret = os.getenv("DATABRICKS_CLIENT_SECRET") or w.config.client_secret

    if client_id and client_secret:
        vsc = VectorSearchClient(
            workspace_url=host,
            service_principal_client_id=client_id,
            service_principal_client_secret=client_secret,
            disable_notice=True,
        )
    else:
        vsc = VectorSearchClient(
            workspace_url=host,
            personal_access_token=os.getenv("DATABRICKS_TOKEN") or w.config.token,
            disable_notice=True,
        )

    index = vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=VS_INDEX)
    return index, w

index, w = load_clients()

def ask_rag(question: str):
    res = index.similarity_search(
        query_text=question,
        columns=["chunk_id", "section_title", "content"],
        num_results=6,
        query_type="HYBRID"
    )
    rows = res.get("result", {}).get("data_array", [])
    context = "\n\n---\n\n".join([f"[{r[1]}]\n{r[2]}" for r in rows])

    system_prompt = (
        "You are an Altera FPGA technical support assistant. "
        "Answer strictly using ONLY the datasheet context below. "
        "Preserve exact voltage, frequency, and part number values. "
        "Always cite the Section Title at the end. "
        "If not found in context, say 'I cannot find that in the provided datasheet.'\n\n"
        f"Context:\n{context}"
    )

    response = w.serving_endpoints.query(
        name=LLM_ENDPOINT,
        messages=[
            ChatMessage(role=ChatMessageRole.SYSTEM, content=system_prompt),
            ChatMessage(role=ChatMessageRole.USER, content=question),
        ],
        temperature=0.1,
        max_tokens=600,
    )
    answer = response.choices[0].message.content
    sources = [{"chunk_id": r[0], "section": r[1], "snippet": r[2][:300]} for r in rows]
    return answer, sources

def log_feedback(question: str, answer: str, rating: str, comment: str, sources: list):
    warehouses = list(w.warehouses.list())
    if not warehouses:
        st.error("No SQL Warehouse found to log feedback.")
        return
    wh_id = warehouses[0].id
    q_esc = question.replace("'", "''")
    a_esc = answer.replace("'", "''")
    c_esc = comment.replace("'", "''")
    s_esc = ", ".join([s["section"] for s in sources]).replace("'", "''")
    fid = str(uuid.uuid4())
    ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

    sql = f"""
        INSERT INTO {FEEDBACK_TABLE}
        VALUES ('{fid}', TIMESTAMP'{ts}', '{q_esc}', '{a_esc}', '{rating}', '{c_esc}', '{s_esc}')
    """
    w.statement_execution.execute_statement(warehouse_id=wh_id, statement=sql, wait_timeout="15s")

if "messages" not in st.session_state:
    st.session_state.messages = []

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            with st.expander("📄 Sources & Citations"):
                for src in msg.get("sources", []):
                    st.markdown(f"**{src['section']}** (`{src['chunk_id']}`)")
                    st.caption(src["snippet"] + "...")
            col1, col2, _ = st.columns([1, 1, 6])
            with col1:
                if st.button("👍", key=f"up_{i}"):
                    log_feedback(msg["question"], msg["content"], "THUMBS_UP", "", msg["sources"])
                    st.success("Logged 👍")
            with col2:
                if st.button("👎", key=f"down_{i}"):
                    log_feedback(msg["question"], msg["content"], "THUMBS_DOWN", "Flagged by user", msg["sources"])
                    st.warning("Logged 👎 for review")

if user_q := st.chat_input("Ask about Agilex 5 voltages, DDR5 speeds, or part numbers..."):
    st.session_state.messages.append({"role": "user", "content": user_q})
    with st.chat_message("user"):
        st.markdown(user_q)

    with st.chat_message("assistant"):
        with st.spinner("Searching Altera datasheet (Hybrid Retrieval)..."):
            answer, sources = ask_rag(user_q)
            st.markdown(answer)
            with st.expander("📄 Sources & Citations"):
                for src in sources:
                    st.markdown(f"**{src['section']}** (`{src['chunk_id']}`)")
                    st.caption(src["snippet"] + "...")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "question": user_q,
        "sources": sources
    })
    st.rerun()