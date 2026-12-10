# Container image for any Docker host. The live demo runs on Streamlit
# Community Cloud instead (no Docker needed); this file is kept for hosts that
# want a container, such as a Hugging Face Docker Space (a paid plan now).
# Secrets (LLM_API_KEY) come from the host's environment, never baked in:
#   docker run -p 7860:7860 -e LLM_API_KEY -e PUBLIC_DEMO=true <image>
# (-e NAME with no value copies it from your shell, keeping it out of history.)
FROM python:3.12-slim

# Hugging Face runs Spaces as user 1000; give it a home for the model cache.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR $HOME/app

# requirements.txt pins the CPU-only torch wheel itself; without it, pip would
# install the default PyPI torch and 19 CUDA packages on Linux.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Download the embedding model (~90 MB) at build time, so the first visitor
# does not wait for it.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY --chown=user . .

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
