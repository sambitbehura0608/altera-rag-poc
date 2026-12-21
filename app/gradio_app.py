import gradio as gr
import requests

API_BASE = "http://localhost:8000"

def chat_with_altera(question: str):
    if not question.strip():
        return "Please enter a question.", "", ""

    try:
        response = requests.post(
            f"{API_BASE}/api/ask",
            json={"question": question},
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()

        answer = data.get("answer", "No answer returned.")
        sources = data.get("sources", [])

        # Fix blank section names cleanly
        sources_text = "\n".join(
            [
                f"- **{s.get('section') or 'General'}** (`{s.get('chunk_id', '')}`)"
                for s in sources
            ]
        )
        return answer, sources_text, ""

    except requests.exceptions.RequestException as e:
        return f"Error calling FastAPI backend: {e}", "", ""


def send_feedback(vote: str, question: str, answer: str):
    if not question.strip() or not answer.strip():
        return "Ask a question first before giving feedback."

    try:
        response = requests.post(
            f"{API_BASE}/api/feedback",
            json={"question": question, "answer": answer, "vote": vote},
            timeout=10,
        )
        response.raise_for_status()
        emoji = "👍" if vote == "up" else "👎"
        return f"Feedback saved ({emoji}). Thank you!"
    except requests.exceptions.RequestException as e:
        return f"Could not save feedback: {e}"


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

    with gr.Row():
        thumbs_up = gr.Button("👍 Helpful")
        thumbs_down = gr.Button("👎 Not helpful")

    feedback_status = gr.Markdown("")

    submit_btn.click(
        fn=chat_with_altera,
        inputs=question_input,
        outputs=[answer_output, sources_output, feedback_status],
    )

    thumbs_up.click(
        fn=lambda q, a: send_feedback("up", q, a),
        inputs=[question_input, answer_output],
        outputs=feedback_status,
    )

    thumbs_down.click(
        fn=lambda q, a: send_feedback("down", q, a),
        inputs=[question_input, answer_output],
        outputs=feedback_status,
    )

if __name__ == "__main__":
    demo.launch()