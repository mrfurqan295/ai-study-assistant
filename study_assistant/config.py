"""Settings read from .env, plus the price table used to estimate call costs.

Everything configurable lives here so that switching LLM provider, embedding
model or chunk size never means editing code.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, MutableMapping
from functools import cache
from pathlib import Path
from typing import NamedTuple

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class ModelPrice(NamedTuple):
    """USD per 1,000,000 tokens, as published by the provider."""

    input_per_m: float
    output_per_m: float


# Prices change. Check https://openai.com/api/pricing before editing these.
# Free tiers (Groq, OpenRouter free models, local Ollama) are simply absent:
# an unknown model costs 0.0 and warns, which is the honest answer.
MODEL_PRICES: dict[str, ModelPrice] = {
    "gpt-4o-mini": ModelPrice(0.15, 0.60),
    # Reasoning models: their hidden thinking tokens are billed as output, so a
    # lower price does not automatically make them cheaper per answer.
    "gpt-5-nano": ModelPrice(0.05, 0.40),
    # Eval judge: stronger than the chat model and from another family, so it
    # does not grade its own answers. Checked 2026-12-09.
    "gpt-5-mini": ModelPrice(0.25, 2.00),
}

# Used to answer "what would this call have cost on a paid model?" so a run on
# a free provider still produces a number worth comparing.
REFERENCE_MODEL = "gpt-4o-mini"

# How many tokens each embedding model can actually read. Anything longer is
# silently truncated, which would leave part of every chunk out of its own
# vector: retrieval then misses text that is sitting right there in the
# document. This table exists so that mistake is caught at startup.
EMBEDDING_MODEL_MAX_TOKENS: dict[str, int] = {
    "all-MiniLM-L6-v2": 256,
    "all-MiniLM-L12-v2": 256,
    "all-mpnet-base-v2": 384,
    "BAAI/bge-small-en-v1.5": 512,
    "intfloat/e5-small-v2": 512,
}


# Some embedding models were trained to see an instruction in front of search
# queries (but not in front of the passages being searched). Leaving it out
# does not raise an error; it just quietly makes retrieval worse.
EMBEDDING_QUERY_PREFIXES: dict[str, str] = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "intfloat/e5-small-v2": "query: ",
}
EMBEDDING_PASSAGE_PREFIXES: dict[str, str] = {
    "intfloat/e5-small-v2": "passage: ",
}


def get_price(model: str) -> ModelPrice | None:
    """Price for ``model``, or None when there is no entry for it."""
    return MODEL_PRICES.get(model)


class Settings(BaseSettings):
    """Configuration loaded from .env. See .env.example for the full list."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM provider. Only these three lines change when switching provider. ---
    llm_base_url: str = "https://api.openai.com/v1"
    # SecretStr so that printing or logging Settings shows ********, never the key.
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "gpt-4o-mini"
    # Optional stronger model for grading evals; empty means reuse llm_model.
    judge_model: str = ""

    # --- Budget guard, in USD, measured against data/usage_log.jsonl. ---
    budget_warn_usd: float = Field(default=1.50, ge=0)
    budget_limit_usd: float = Field(default=2.00, ge=0)

    # --- Embeddings & retrieval ---
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_path: Path = Path("data/chroma")
    chunk_size_tokens: int = Field(default=220, ge=50)
    chunk_overlap_tokens: int = Field(default=35, ge=0)
    top_k: int = Field(default=6, ge=1)
    # Low on purpose: it only skips the LLM for clearly unrelated questions.
    # A short question with a rare word scored 0.067 against its right chunk,
    # below an off-topic one (0.124); the grounding prompt does the rest.
    min_similarity: float = Field(default=0.05, ge=0.0, le=1.0)
    history_token_budget: int = Field(default=3000, ge=200)

    # On a shared server (a public Streamlit Cloud app) every visitor uses the
    # same index. True shows each visitor only the documents they added.
    public_demo: bool = False

    # Relative to the working directory, which is the project root for both
    # `streamlit run app.py` and `pytest`.
    data_dir: Path = Path("data")

    @property
    def usage_log_path(self) -> Path:
        """One JSON object per line: every LLM call this project has made."""
        return self.data_dir / "usage_log.jsonl"

    @property
    def judge_model_name(self) -> str:
        """Model used to grade evals, falling back to the main chat model."""
        return self.judge_model or self.llm_model

    @model_validator(mode="after")
    def _check_chunking(self) -> Settings:
        """Catch the two chunking mistakes that fail silently at runtime."""
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError(
                "CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS, "
                f"got {self.chunk_overlap_tokens} >= {self.chunk_size_tokens}"
            )

        limit = EMBEDDING_MODEL_MAX_TOKENS.get(self.embedding_model)
        if limit is not None and self.chunk_size_tokens > limit:
            logger.warning(
                "CHUNK_SIZE_TOKENS=%d is larger than what %s can read (%d tokens). "
                "The rest of every chunk will be dropped from its embedding, so "
                "retrieval will miss text that is in the document. Lower it in .env.",
                self.chunk_size_tokens,
                self.embedding_model,
                limit,
            )
        return self


@cache
def get_settings() -> Settings:
    """Settings, read once per process.

    Cached so that .env is parsed a single time. Tests that change environment
    variables must call ``get_settings.cache_clear()`` afterwards.
    """
    return Settings()


def export_secrets_to_env(
    secrets: Mapping[str, object], environ: MutableMapping[str, str] | None = None
) -> list[str]:
    """Copy top-level secrets into the environment, where Settings reads them.

    Streamlit Community Cloud has no .env file: settings are typed in as TOML
    secrets. Streamlit copies top-level text and numbers into os.environ, but
    skips booleans, so ``PUBLIC_DEMO = true`` would never reach Settings and a
    public app would quietly show every visitor everyone else's uploads.
    Variables that are already set win. Returns the names it set, never the
    values: one of them is an API key.
    """
    environ = os.environ if environ is None else environ
    exported: list[str] = []
    for name, value in secrets.items():
        # bool first: True is also an int, and str(True) would be "True".
        if isinstance(value, bool):
            text = "true" if value else "false"
        elif isinstance(value, str | int | float):
            text = str(value)
        else:
            continue  # tables such as [connections.x] are not settings
        if name not in environ:
            environ[name] = text
            exported.append(name)
    return exported
