import gradio as gr
import uvicorn
from api import app as fastapi_app
from gradio_app import demo

# Mount Gradio UI at "/" while keeping FastAPI routes at "/api/ask" and "/api/feedback"
app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)