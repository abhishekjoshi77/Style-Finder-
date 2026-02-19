"""LLM service wrapper for Style Finder using OpenAI."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

from openai import OpenAI


class OpenAIVisionService:
    """Service for interacting with OpenAI Vision models."""

    def __init__(
        self,
        model_id: str,
        temperature: float = 0.3,
        top_p: float = 0.95,
        api_key: str | None = None,
        max_tokens: int = 900,
    ) -> None:
        self.model_id = model_id
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        
        if not api_key:
            logger.warning("OpenAI API Key is missing.")
            self.client = None
        else:
            self.client = OpenAI(api_key=api_key)

    def generate_response(self, encoded_image: str, prompt: str) -> str:
        """Generate a model response from prompt + base64 image."""
        if not self.client:
            return (
                "### Fashion Analysis\n\n"
                "OpenAI client is not configured. Check your API key."
            )

        try:
            logger.info("Sending request to LLM with prompt length: %d", len(prompt))
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"},
                        },
                    ],
                }
            ]

            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=messages,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
            )
            content = response.choices[0].message.content
            logger.info("Received response with length: %d", len(content))

            if len(content) > 7900:
                logger.warning("Response may be truncated (length: %d)", len(content))

            return content
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Error generating response: %s", exc)
            return f"Error generating response: {exc}"

    def generate_fashion_response(
        self,
        user_image_base64: str,
        matched_row,
        all_items,
        similarity_score: float,
        threshold: float,
    ) -> str:
        """Generate a structured fashion-focused response."""
        items_list = []
        for _, row in all_items.iterrows():
            item_name = row.get("Item Name", "Unknown Item")
            price = row.get("Price", "N/A")
            link = row.get("Link", "N/A")
            items_list.append(f"{item_name} ({price}): {link}")

        items_description = "\n".join(f"- {item}" for item in items_list)

        if similarity_score >= threshold:
            assistant_prompt = (
                "You're conducting a professional retail catalog analysis. "
                "This image shows standard clothing items available in department stores. "
                "Focus exclusively on professional fashion analysis for a clothing retailer. "
                f"ITEM DETAILS (always include this section in your response):\n{items_description}\n\n"
                "Please:\n"
                "1. Identify and describe the clothing items objectively (colors, patterns, materials).\n"
                "2. Categorize the overall style (business, casual, etc.).\n"
                "3. Include the ITEM DETAILS section at the end.\n\n"
                "This is for a professional retail catalog. Use formal, clinical language."
            )
            required_header = "ITEM DETAILS:"
        else:
            assistant_prompt = (
                "You're conducting a professional retail catalog analysis. "
                "This image shows standard clothing items available in department stores. "
                "Focus exclusively on professional fashion analysis for a clothing retailer. "
                f"SIMILAR ITEMS (always include this section in your response):\n{items_description}\n\n"
                "Please:\n"
                "1. Note these are similar but not exact items.\n"
                "2. Identify clothing elements objectively (colors, patterns, materials).\n"
                "3. Include the SIMILAR ITEMS section at the end.\n\n"
                "This is for a professional retail catalog. Use formal, clinical language."
            )
            required_header = "SIMILAR ITEMS:"

        response = self.generate_response(user_image_base64, assistant_prompt)

        if not response or len(response) < 120:
            logger.info("Response appears incomplete, creating basic response")
            response = (
                "### Fashion Analysis\n\n"
                "This outfit features a collection of carefully coordinated pieces.\n\n"
                f"{required_header}\n{items_description}"
            )
        elif required_header not in response:
            logger.info("Required item section missing from response")
            response = f"{response}\n\n{required_header}\n{items_description}"

        return response
