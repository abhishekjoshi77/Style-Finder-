"""Image processing utilities for Style Finder."""

from __future__ import annotations

import base64
import io
import logging
import ssl
from typing import Any

import numpy as np
import requests
import torch
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from torchvision import models, transforms

logger = logging.getLogger(__name__)

# Fix for macOS SSL certificate verification failure during model download
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

class ImageProcessor:
    """Encodes images and performs embedding-based matching."""

    def __init__(
        self,
        image_size: tuple[int, int],
        norm_mean: list[float],
        norm_std: list[float],
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Keep ResNet as a feature extractor by replacing the classifier head.
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        self.model = models.resnet50(weights=weights)
        self.model.fc = torch.nn.Identity()
        self.model = self.model.to(self.device)
        self.model.eval()

        self.preprocess = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=norm_mean, std=norm_std),
            ]
        )

    def encode_image(self, image_input: str, is_url: bool = True) -> dict[str, Any]:
        """Encode an image as base64 and return its embedding vector."""
        try:
            if is_url:
                response = requests.get(image_input, timeout=20)
                response.raise_for_status()
                image = Image.open(io.BytesIO(response.content)).convert("RGB")
            else:
                image = Image.open(image_input).convert("RGB")

            buffered = io.BytesIO()
            image.save(buffered, format="JPEG")
            base64_string = base64.b64encode(buffered.getvalue()).decode("utf-8")

            input_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                features = self.model(input_tensor)

            feature_vector = features.cpu().numpy().flatten()
            return {"base64": base64_string, "vector": feature_vector}
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Error encoding image: %s", exc)
            return {"base64": None, "vector": None}

    def find_closest_match(self, user_vector: np.ndarray, dataset: Any) -> tuple[Any, float] | tuple[None, None]:
        """Find the closest dataset row by cosine similarity on embedding vectors."""
        try:
            valid_rows = dataset[dataset["Embedding"].notna()]
            if valid_rows.empty:
                return None, None

            dataset_vectors = np.vstack(valid_rows["Embedding"].values)
            similarities = cosine_similarity(user_vector.reshape(1, -1), dataset_vectors)[0]

            closest_pos = int(np.argmax(similarities))
            similarity_score = float(similarities[closest_pos])
            closest_row = valid_rows.iloc[closest_pos]
            return closest_row, similarity_score
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Error finding closest match: %s", exc)
            return None, None
