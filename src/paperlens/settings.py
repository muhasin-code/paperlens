"""
Application-wide settings loaded from the .env file.

All modules import get_settings() rather than reading env vars directly.
The Settings instance is cached after the first call via lru_cache.

Usage:
    from src.paperlens.settings import get_settings()
    settings = get_sttings()
    print(settings.arxiv_category)
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Application ─────────────────────────────────────────────────────────
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # ── arXiv Ingestion (Phase 1) ───────────────────────────────────────────
    arxiv_category: str = "cs.LG"
    arxiv_max_results: int = 500
    arxiv_date_from: str = "2023-01-01"
    arxiv_date_to: str = "2024-12-31"
    arxiv_delay_seconds: float = 3.0
    metadata_path: Path = Field(default=Path("./data/raw/metadata.jsonl"))
    pdf_dir: Path = Field(default=Path("./data/raw/pdfs"))
    ingestion_log: Path = Field(default=Path("./data/raw/ingestion.log"))

    # ── Retrieval (Phase 1–2) ───────────────────────────────────────────────
    chroma_persist_dir: Path = Field(default=Path("./data/chroma"))
    bm25_index_path: Path = Field(default=Path("./data/bm25_index.pkl"))
    processed_chunks_path: Path = Field(default=Path("./data/processed/chunks.parquet"))
    embedding_checkpoint_path: Path = Field(
        default=Path("./data/processed/embedding_checkpoint.jsonl")
    )
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    embedding_device: Literal["cpu", "cuda"] = "cpu"
    reranker_model: str = "BAAI/bge-reranker-base"
    retrieval_top_k: int = 20
    rerank_top_k: int = 5
    rrf_k: int = 60
    hybrid_candidate_pool: int = 50
    chunk_size_tokens: int = 600
    chunk_overlap_tokens: int = 100

    # ── Ollama ──────────────────────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "phi4-mini"

    # ── LLM Provider (Phase 3) ─────────────────────────────────────────────────────
    llm_provider: str = "ollama"  # options: ollama, openai_compat
    llm_api_base_url: str = ""  # used when LLM_PROVIDER=openai_compat
    llm_api_key: str = ""  # used when LLM_PROVIDER=openai_compat
    llm_model: str = ""  # overrides OLLAMA_MODEL when set
    llm_fallback_model: str = ""  # fallback model for openai_compat provider

    # ── Prompts (Phase 2) ───────────────────────────────────────────────────
    prompts_dir: Path = Field(default=Path("./configs/prompts"))
    prompt_version: str = "v1"

    # ── Langfuse (Phase 4) ──────────────────────────────────────────────────
    langfuse_enabled: bool = True
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    # ── Evaluation (Phase 4) ────────────────────────────────────────────────
    ragas_faithfulness_threshold: float = 0.75
    gold_dataset_path: Path = Field(default=Path("./eval/gold_dataset.jsonl"))
    ragas_judge_model: str = ""
    ragas_judge_base_url: str = ""
    ragas_judge_api_key: str = ""

    # ── Extraction Dataset (Phase 5) ────────────────────────────────────────────────
    extraction_max_examples: int = 2000
    extraction_sections: str = "method,experiments,results,evaluation"
    extraction_checkpoint_path: Path = Field(
        default=Path("./data/extraction_dataset/checkpoint.jsonl")
    )
    extraction_train_path: Path = Field(default=Path("./data/extraction_dataset/train.jsonl"))
    extraction_val_path: Path = Field(default=Path("./data/extraction_dataset/val.jsonl"))
    extraction_val_split: float = 0.1
    extraction_system_prompt: str | None = None

    # ── HuggingFace Hub (Phase 3.2) ─────────────────────────────────────────────
    hf_hub_model_id: str = "muhasin-code/paperlens-qwen2.5-3b-extraction-v3"
    extraction_adapter_repo: str = "muhasin-code/paperlens-qwen2.5-3b-extraction-v3"
    hf_token: str = ""

    # ── Extraction Inference (Phase 3.4) ─────────────────────────────────────────────
    router_threshold: float = 0.08  # Minimum keyword match ratio for "structured" classification (allows single keyword match at 1/12 ≈ 0.083)
    router_structured_keywords: str = "extract,summarize method,what datasets,what metrics,key finding,research question,methodology,experimental setup,results,extract structured,extract from,what are the"
    router_conversational_keywords: str = "how does,why does,explain,compare,what is the difference,what are,overview,tell me about,what is this about"
    extraction_inference_mode: str = "hf_api"  # options: hf_api, local_placeholder, kaggle
    extraction_max_new_tokens: int = 256
    extraction_temperature: float = 0.1


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance. Called once per process."""
    return Settings()
