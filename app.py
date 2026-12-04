from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch

from models import generate_text, load_checkpoint


CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def checkpoint_names():
    return sorted(path.name for path in CHECKPOINT_DIR.glob("*.pt"))


@lru_cache(maxsize=1)
def get_model(checkpoint_path: str):
    return load_checkpoint(checkpoint_path, DEVICE)


def generate(prompt, checkpoint_name, max_new_tokens, temperature):
    if checkpoint_name not in checkpoint_names():
        raise gr.Error("No checkpoint found. Train an LSTM or GRU model first.")

    checkpoint_path = CHECKPOINT_DIR / checkpoint_name
    model, checkpoint = get_model(str(checkpoint_path.resolve()))
    return generate_text(
        model,
        prompt,
        checkpoint["vocabulary"],
        max_new_tokens=int(max_new_tokens),
        temperature=temperature,
    )


def create_app():
    choices = checkpoint_names()
    with gr.Blocks(title="WikiText Generator") as demo:
        gr.Markdown("# WikiText Text Generator")
        checkpoint = gr.Dropdown(
            choices=choices,
            value=choices[0] if choices else None,
            label="Model checkpoint",
        )
        prompt = gr.Textbox(
            label="Prompt",
            placeholder="Enter a few words to start...",
            lines=2,
        )
        with gr.Row():
            max_new_tokens = gr.Slider(
                minimum=1,
                maximum=100,
                value=40,
                step=1,
                label="Words to generate",
            )
            temperature = gr.Slider(
                minimum=0.1,
                maximum=1.5,
                value=0.8,
                step=0.1,
                label="Temperature",
            )
        generate_button = gr.Button("Generate")
        output = gr.Textbox(label="Generated text", lines=6)
        generate_button.click(
            generate,
            inputs=[prompt, checkpoint, max_new_tokens, temperature],
            outputs=output,
        )
    return demo


if __name__ == "__main__":
    create_app().launch()
