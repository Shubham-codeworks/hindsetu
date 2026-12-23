import sys
import time
import gradio as gr

from src.exception import CustomException
from src.logger import get_logger
from src.pipeline.predict_pipeline import PredictPipeline

logger = get_logger(__name__)

# Loading model and tokenizer once at startup
logger.info("Initializing HindSetu translation pipeline for web app...")
try:
    translator = PredictPipeline()
except Exception as e:
    raise CustomException(e, sys)


def translate_text(english_text: str, decoding_strategy: str) -> tuple[str, str]:
    """Gradio callback wrapping PredictPipeline.translate()."""
    if not english_text or not english_text.strip():
        return "", "0.00s"

    use_beam = decoding_strategy.startswith("Beam Search")
    start_time = time.perf_counter()

    try:
        hindi_output = translator.translate(english_text, use_beam_search=use_beam)
        elapsed = f"{time.perf_counter() - start_time:.2f}s"
        logger.info(f"Translated ({decoding_strategy}, {elapsed}): '{english_text}' -> '{hindi_output}'")
        return hindi_output, elapsed
    except Exception as e:
        logger.error(f"Translation failed: {e}")
        return f"Error during translation: {e}", "Failed"


with gr.Blocks(title="HindSetu: English to Hindi NMT") as demo:
    gr.Markdown(
        """
        # HindSetu: English To Hindi Neural Machine Translation
        Custom PyTorch Seq2Seq Transformer trained from scratch on the **AI4Bharat Samanantar** parallel corpus.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            src_input = gr.Textbox(
                label="English Input",
                placeholder="Enter an English sentence to translate...",
                lines=4,
            )
            decoding_choice = gr.Radio(
                choices=[
                    "Beam Search (beam=4, length_penalty=0.6) for Best Quality",
                    "Greedy Decoding: Fastest",
                ],
                value="Beam Search (beam=4, length_penalty=0.6) for Best Quality",
                label="Decoding Strategy",
            )
            with gr.Row():
                clear_btn = gr.ClearButton(components=[src_input], value="Clear")
                translate_btn = gr.Button("Translate to Hindi", variant="primary")

        with gr.Column(scale=1):
            tgt_output = gr.Textbox(
                label="Hindi Translation (हिन्दी अनुवाद)",
                lines=4,
                interactive=False,
            )
            latency_box = gr.Textbox(
                label="Inference Time",
                interactive=False,
            )

    gr.Examples(
        examples=[
            ["India is a diverse country with many languages and cultures."],
            ["AI is transforming education and healthcare."],
            ["Please send me the details of tomorrow's meeting."],
            ["Can this model handle multiple lines? Let's test my model for that."],
        ],
        inputs=[src_input],
        label="Sample English Sentences",
    )

    # Trigger translation on button click or pressing Enter inside the textbox
    translate_btn.click(
        fn=translate_text,
        inputs=[src_input, decoding_choice],
        outputs=[tgt_output, latency_box],
    )
    src_input.submit(
        fn=translate_text,
        inputs=[src_input, decoding_choice],
        outputs=[tgt_output, latency_box],
    )
    clear_btn.add([tgt_output, latency_box])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)