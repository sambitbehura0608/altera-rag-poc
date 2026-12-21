import gradio as gr
import requests

# The URL where your FastAPI backend is running
API_URL = "http://localhost:8000/api/ask"

def chat_with_altera(question: str):
    if not question.strip():
        return "Please enter a question.", ""

    try:
        # Send a POST request with JSON body to your FastAPI endpoint
        response = requests.post(API_URL, json={"question": question}, timeout=60)
        response.raise_for_status()
        data = response.json()

        answer = data.get("answer", "No answer returned.")
        sources = data.get("sources", [])

        # Format the sources nicely as text
        sources_text = "\n".join(
            [f"- **{s.get('section', 'Unknown')}** (`{s.get('chunk_id', '')}`)" for s in sources]
        )
        return answer, sources_text

    except requests.exceptions.RequestException as e:
        return f"Error calling FastAPI backend: {e}", ""

# Build the visual UI (The Face)
with gr.Blocks(title="Altera Agilex 5 RAG Assistant") as demo:
    gr.Markdown("# Altera Agilex 5 Datasheet Assistant (Gradio + FastAPI)")
    gr.Markdown("Ask a technical question. Gradio sends it via `POST /api/ask` to FastAPI.")

    question_input = gr.Textbox(
        label="Your Question",
        placeholder="e.g., What are the specs for A5E065B?",
        lines=2,
    )
    submit_btn = gr.Button("Ask", variant="primary")

    answer_output = gr.Markdown(label="Answer")
    sources_output = gr.Markdown(label="Sources & Citations")

    submit_btn.click(
        fn=chat_with_altera,
        inputs=question_input,
        outputs=[answer_output, sources_output],
    )

if __name__ == "__main__":
    demo.launch()