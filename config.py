"""Application configuration for Style Finder."""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

# Model/API settings
LLAMA_MODEL_ID = os.getenv("STYLE_FINDER_MODEL_ID", "gpt-4o")
API_KEY = os.getenv("OPENAI_API_KEY")
TEMPERATURE = float(os.getenv("STYLE_FINDER_TEMPERATURE", "0.3"))
TOP_P = float(os.getenv("STYLE_FINDER_TOP_P", "0.95"))
MAX_TOKENS = int(os.getenv("STYLE_FINDER_MAX_TOKENS", "900"))

# Data settings
DATASET_PATH = os.getenv("STYLE_FINDER_DATASET", "swift-style-embeddings.pkl")

# Image processing settings
IMAGE_SIZE = (224, 224)
NORMALIZATION_MEAN = [0.485, 0.456, 0.406]
NORMALIZATION_STD = [0.229, 0.224, 0.225]

# Matching/search settings
SIMILARITY_THRESHOLD = float(os.getenv("STYLE_FINDER_SIMILARITY_THRESHOLD", "0.8"))
MAX_ALTERNATIVES_PER_ITEM = 3
MAX_TOTAL_ALTERNATIVES = 10
