"""Helper functions for Style Finder."""

from __future__ import annotations

import logging

import config

logger = logging.getLogger(__name__)


def process_response(response: str | None) -> str:
    """Normalize model output into consistent markdown."""
    if not response or not response.strip():
        return "### Fashion Analysis\n\nNo analysis could be generated for this image."

    refusal_markers = [
        "i'm not able to provide",
        "i cannot",
        "i apologize, but",
        "i don't feel comfortable",
    ]
    lowered = response.lower()
    if any(marker in lowered for marker in refusal_markers):
        return "### Fashion Analysis\n\nHere are the items detected in your image."

    if not response.startswith("#"):
        return f"### Fashion Analysis\n\n{response}"

    return response


def get_all_items_for_image(image_url: str, dataset):
    """Return all rows related to the same source image URL."""
    related_items = dataset[dataset["Image URL"] == image_url]
    logger.info("Found %d items related to image URL: %s", len(related_items), image_url)
    return related_items


def format_alternatives_response(
    user_response: str,
    alternatives: dict,
    similarity_score: float,
    threshold: float,
) -> str:
    """Append alternatives to the response in a concise markdown format."""
    refusal_phrases = [
        "I'm not able to provide",
        "I cannot",
        "I apologize, but",
        "I don't feel comfortable",
    ]

    if not user_response or any(phrase in user_response for phrase in refusal_phrases):
        user_response = "### Fashion Analysis Results\n\nHere are the items detected in your image:"

    if similarity_score >= threshold:
        enhanced_response = (
            f"{user_response}\n\n### Similar Items Found\n\n"
            "Here are some similar items we found:\n"
        )
    else:
        enhanced_response = (
            f"{user_response}\n\n### Similar Items Found\n\n"
            "Here are some visually similar items:\n"
        )

    items_added = 0
    max_items = config.MAX_TOTAL_ALTERNATIVES

    for item, alts in alternatives.items():
        enhanced_response += f"\n#### {item}:\n"

        if alts:
            for alt in alts[: config.MAX_ALTERNATIVES_PER_ITEM]:
                if items_added >= max_items:
                    break
                enhanced_response += (
                    f"- {alt.get('TITLE', 'Item')} for {alt.get('PRICE', 'N/A')} "
                    f"from {alt.get('SOURCE', 'Unknown')} "
                    f"([Buy it here]({alt.get('LINK', '#')}))\n"
                )
                items_added += 1
        else:
            enhanced_response += "- No alternatives found.\n"

    return enhanced_response
