# Image for a Hugging Face Docker Space (also runs anywhere Docker does).
# Secrets (LLM_API_KEY) are set as Space secrets, never baked into the image.
FROM python:3.12-slim

# Hugging Face runs Spaces as user 1000; give it a home for the model cache.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR $HOME/app

# CPU-only PyTorch first. Otherwise pip resolves sentence-transformers to the
# default PyPI torch, which on Linux drags in several GB of CUDA libraries.
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Download the embedding model (~90 MB) at build time, so the first visitor
# does not wait for it.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY --chown=user . .

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
