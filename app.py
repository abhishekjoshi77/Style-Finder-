"""Style Finder application entrypoint."""

from __future__ import annotations

import logging
import os
import tempfile

import gradio as gr
import pandas as pd

import config
from helpers import get_all_items_for_image, process_response
from image_processor import ImageProcessor
from llm_service import OpenAIVisionService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StyleFinderApp:
    """End-to-end style finder pipeline."""

    def __init__(self, dataset_path: str) -> None:
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

        self.data = pd.read_pickle(dataset_path)
        if self.data.empty:
            raise ValueError("The loaded dataset is empty")

        self.image_processor = ImageProcessor(
            image_size=config.IMAGE_SIZE,
            norm_mean=config.NORMALIZATION_MEAN,
            norm_std=config.NORMALIZATION_STD,
        )

        self.llm_service = OpenAIVisionService(
            model_id=config.LLAMA_MODEL_ID,
            temperature=config.TEMPERATURE,
            top_p=config.TOP_P,
            api_key=config.API_KEY,
            max_tokens=config.MAX_TOKENS,
        )

    def process_image(self, image):
        """Process user image and return a fashion analysis response."""
        if image is None:
            return "Error: Please upload an image first."

        temp_path = None
        try:
            if isinstance(image, str):
                image_path = image
            else:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
                    temp_path = temp_file.name
                image.save(temp_path)
                image_path = temp_path

            user_encoding = self.image_processor.encode_image(image_path, is_url=False)
            if user_encoding["vector"] is None:
                return "Error: Unable to process the image. Please try another image."

            closest_row, similarity_score = self.image_processor.find_closest_match(
                user_encoding["vector"], self.data
            )
            if closest_row is None:
                return "Error: Unable to find a match. Please try another image."

            logger.info(
                "Closest match: %s with similarity %.2f",
                closest_row.get("Item Name", "Unknown"),
                similarity_score,
            )

            all_items = get_all_items_for_image(closest_row["Image URL"], self.data)
            if all_items.empty:
                return "Error: No items found for the matched image."

            bot_response = self.llm_service.generate_fashion_response(
                user_image_base64=user_encoding["base64"],
                matched_row=closest_row,
                all_items=all_items,
                similarity_score=similarity_score,
                threshold=config.SIMILARITY_THRESHOLD,
            )

            return process_response(bot_response)
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass


def create_gradio_interface(app: StyleFinderApp):
    """Create and configure the Gradio interface."""
    with gr.Blocks(theme=gr.themes.Soft(), title="Fashion Style Analyzer") as demo:
        gr.Markdown(
            """
            # Fashion Style Analyzer
            Upload an image to analyze fashion elements and get detailed information about the items.
            This application combines computer vision, vector similarity, and large language models
            to provide detailed fashion analysis.
            """
        )

        gr.Markdown("### Example Images")
        with gr.Row():
            gr.Image(value="examples/test-1.png", label="Example 1", show_label=True, scale=1)
            gr.Image(value="examples/test-2.png", label="Example 2", show_label=True, scale=1)
            gr.Image(value="examples/test-3.png", label="Example 3", show_label=True, scale=1)

        with gr.Row():
            example1_btn = gr.Button("Use Example 1")
            example2_btn = gr.Button("Use Example 2")
            example3_btn = gr.Button("Use Example 3")

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="pil", label="Upload Fashion Image")
                submit_btn = gr.Button("Analyze Style", variant="primary")
                status = gr.Markdown("Ready to analyze.")

            with gr.Column(scale=2):
                output = gr.Markdown(label="Style Analysis Results", height=700)

        submit_btn.click(
            fn=lambda: "Analyzing image... This may take a few moments.",
            inputs=None,
            outputs=status,
        ).then(
            fn=app.process_image,
            inputs=[image_input],
            outputs=output,
        ).then(
            fn=lambda: "Analysis complete!",
            inputs=None,
            outputs=status,
        )

        example1_btn.click(
            fn=lambda: "examples/test-1.png",
            inputs=None,
            outputs=image_input,
        ).then(
            fn=lambda: "Example 1 loaded. Click 'Analyze Style' to process.",
            inputs=None,
            outputs=status,
        )

        example2_btn.click(
            fn=lambda: "examples/test-2.png",
            inputs=None,
            outputs=image_input,
        ).then(
            fn=lambda: "Example 2 loaded. Click 'Analyze Style' to process.",
            inputs=None,
            outputs=status,
        )

        example3_btn.click(
            fn=lambda: "examples/test-3.png",
            inputs=None,
            outputs=image_input,
        ).then(
            fn=lambda: "Example 3 loaded. Click 'Analyze Style' to process.",
            inputs=None,
            outputs=status,
        )

        gr.Markdown(
            """
            ### About This Application
            This system analyzes fashion images using:
            - **Image Encoding**: Converting fashion images into numerical vectors
            - **Similarity Matching**: Finding visually similar items in a database
            - **Advanced AI**: Generating detailed descriptions of fashion elements

            The analyzer identifies garments, fabrics, colors, and styling details from images.
            The database includes information on outfits with brand and pricing details.
            """
        )

    return demo


def main() -> None:
    app = StyleFinderApp(config.DATASET_PATH)
    demo = create_gradio_interface(app)
    demo.launch(server_name="0.0.0.0")


if __name__ == "__main__":
    main()
