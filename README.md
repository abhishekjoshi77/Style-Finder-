# Style Finder

Computer-vision-based fashion analysis app using a multimodal RAG pattern:
- Image embedding with ResNet50
- Similarity retrieval over a precomputed fashion dataset
- Llama Vision response generation via watsonx
- Gradio UI for upload and analysis

## Quick start

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Provide dataset and (optionally) watsonx credentials:

```bash
export STYLE_FINDER_DATASET=swift-style-embeddings.pkl
export WATSONX_PROJECT_ID=your_project_id
export WATSONX_API_KEY=your_api_key
export WATSONX_REGION=us-south
```

4. Run:

```bash
python app.py
```

App serves on `http://localhost:5000`.
