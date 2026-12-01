#!/usr/bin/env python3
"""Build and validate the Chroma/BM25 indexes used for Ragas CI evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.paperlens.embedding.embedder import EmbeddingModel  # noqa: E402
from src.paperlens.embedding.pipeline import EmbeddingPipeline  # noqa: E402
from src.paperlens.embedding.vector_store import VectorStore  # noqa: E402
from src.paperlens.evaluation.gold import (  # noqa: E402
    load_gold_dataset,
    validate_dataset,
)
from src.paperlens.evaluation.ragas_eval import generation_rows  # noqa: E402
from src.paperlens.parsing.models import Chunk  # noqa: E402
from src.paperlens.retrieval.bm25 import BM25Retriever  # noqa: E402
from src.paperlens.retrieval.hybrid import HybridRetriever  # noqa: E402
from src.paperlens.settings import Settings, get_settings  # noqa: E402

EXPECTED_GENERATION_ROWS = 75
MAX_CUDA_SMOKE_CHUNKS = 100


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict:
    if not path.is_file():
        raise RuntimeError(f"CI corpus manifest not found: {path}")

    manifest = json.loads(path.read_text(encoding="utf-8"))

    required = {
        "chunks_path",
        "chunks_sha256",
        "chunk_count",
        "gold_path",
        "gold_sha256",
        "generation_row_count",
    }
    missing = required - manifest.keys()
    if missing:
        raise RuntimeError(f"CI corpus manifest missing fields: {sorted(missing)}")

    return manifest


def resolve_manifest_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def verify_manifest(
    manifest: dict,
    chunks_path_override: Path | None = None,
) -> tuple[Path, Path]:
    chunks_path = resolve_manifest_path(
        chunks_path_override if chunks_path_override is not None else manifest["chunks_path"]
    )
    gold_path = resolve_manifest_path(manifest["gold_path"])

    if not chunks_path.is_file():
        raise RuntimeError(f"Corpus chunks file not found: {chunks_path}")
    if not gold_path.is_file():
        raise RuntimeError(f"Gold dataset not found: {gold_path}")

    chunks_hash = sha256_file(chunks_path)
    gold_hash = sha256_file(gold_path)

    if chunks_hash != manifest["chunks_sha256"]:
        raise RuntimeError("Corpus chunks SHA-256 mismatch")
    if gold_hash != manifest["gold_sha256"]:
        raise RuntimeError("Gold dataset SHA-256 mismatch")

    return chunks_path, gold_path


def unique_chunk_ids(rows: list[dict]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    for row in rows:
        for key in ("relevant_chunk_ids", "source_chunk_ids"):
            for chunk_id in row.get(key) or []:
                if chunk_id not in seen:
                    seen.add(chunk_id)
                    found.append(chunk_id)

    return found


def verify_chroma_chunk_ids(
    store: VectorStore,
    chunk_ids: Iterable[str],
) -> None:
    ids = list(chunk_ids)
    if not ids:
        raise RuntimeError("Gold dataset has no corpus chunk IDs")

    batch_size = 100
    missing: list[str] = []

    for start in range(0, len(ids), batch_size):
        batch = ids[start : start + batch_size]
        result = store.collection.get(ids=batch, include=[])

        found = set(result["ids"])
        missing.extend(chunk_id for chunk_id in batch if chunk_id not in found)

    if missing:
        preview = ", ".join(missing[:10])
        raise RuntimeError(f"{len(missing)} required gold chunk IDs missing from Chroma: {preview}")


def verify_gold_retrieval(
    settings,
    gold_rows: list[dict],
    store: VectorStore,
) -> None:
    generation = generation_rows(gold_rows)
    if not generation:
        raise RuntimeError("No generation rows available for retrieval smoke test")

    sample = next(
        (row for row in generation if row["id"] == "qa_001"),
        generation[0],
    )

    embedder = EmbeddingModel(settings)
    retriever = HybridRetriever(
        settings=settings,
        embedder=embedder,
    )

    results = retriever.search(
        query=sample["query"],
        top_k=settings.retrieval_top_k,
    )

    if not results:
        raise RuntimeError(f"Retrieval smoke test returned no contexts for {sample['id']}")

    retrieved_ids = {result.chunk.chunk_id for result in results}
    required_ids = set(sample.get("source_chunk_ids") or [])

    missing_required: set[str] = set()
    if required_ids:
        found = store.collection.get(ids=list(required_ids), include=[])["ids"]
        missing_required = required_ids - set(found)

    if missing_required:
        raise RuntimeError(
            f"Required source chunk IDs missing for {sample['id']}: {sorted(missing_required)}"
        )

    print(f"Retrieval smoke passed: {sample['id']} returned {len(results)} contexts")
    print(f"Retrieved chunk IDs: {', '.join(sorted(retrieved_ids)[:10])}")


def prepare_index(
    manifest_path: Path,
    chunks_path_override: Path | None = None,
) -> int:
    manifest = load_manifest(manifest_path)
    chunks_path, gold_path = verify_manifest(manifest, chunks_path_override)

    frame = pd.read_parquet(chunks_path)
    if len(frame) != manifest["chunk_count"]:
        raise RuntimeError(
            f"Parquet chunk count mismatch: expected {manifest['chunk_count']}, found {len(frame)}"
        )

    gold_rows = load_gold_dataset(gold_path)
    generation_count = len(generation_rows(gold_rows))
    if generation_count != EXPECTED_GENERATION_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_GENERATION_ROWS} generation rows, found {generation_count}"
        )

    errors = validate_dataset(
        gold_rows,
        min_generation=EXPECTED_GENERATION_ROWS,
    )
    if errors:
        raise RuntimeError("Gold dataset validation failed:\n" + "\n".join(errors))

    settings = get_settings()
    if Path(settings.processed_chunks_path).resolve() != chunks_path:
        print(f"Using corpus path {chunks_path}; settings path is {settings.processed_chunks_path}")
    settings = settings.model_copy(update={"processed_chunks_path": chunks_path})

    pipeline = EmbeddingPipeline(settings)
    embedding_stats = pipeline.run(rebuild=True)

    if embedding_stats["chunks_loaded"] != manifest["chunk_count"]:
        raise RuntimeError("Embedding pipeline loaded a different chunk count")

    store = VectorStore(settings)
    chroma_count = store.count()
    if chroma_count != manifest["chunk_count"]:
        raise RuntimeError(
            f"Chroma collection count mismatch: expected "
            f"{manifest['chunk_count']}, found {chroma_count}"
        )

    verify_chroma_chunk_ids(
        store,
        unique_chunk_ids(gold_rows),
    )

    chunks = [Chunk.from_parquet_row(row.to_dict()) for _, row in frame.iterrows()]

    bm25 = BM25Retriever(
        chunks,
        index_path=settings.bm25_index_path,
    )
    bm25.build()
    bm25.persist()

    if not settings.bm25_index_path.is_file():
        raise RuntimeError(f"BM25 index was not created: {settings.bm25_index_path}")

    verify_gold_retrieval(settings, gold_rows, store)

    print(f"CI index preparation passed: {chroma_count} Chroma chunks, {len(chunks)} BM25 chunks")
    return 0


def run_cuda_smoke(settings: Settings, chunks_path: Path, limit: int) -> None:
    if limit < 1 or limit > MAX_CUDA_SMOKE_CHUNKS:
        raise RuntimeError(f"CUDA smoke limit must be between 1 and {MAX_CUDA_SMOKE_CHUNKS}")
    if settings.embedding_device != "cuda":
        raise RuntimeError("CUDA smoke requires EMBEDDING_DEVICE=cuda; refusing to run on CPU")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA smoke requested, but torch.cuda.is_available() is false")

    with tempfile.TemporaryDirectory(prefix="paperlens-ci-embedding-smoke-") as temp_dir:
        temp_path = Path(temp_dir)
        smoke_settings = settings.model_copy(
            update={
                "processed_chunks_path": chunks_path,
                "chroma_persist_dir": temp_path / "chroma",
                "embedding_checkpoint_path": temp_path / "checkpoint.jsonl",
            }
        )
        pipeline = EmbeddingPipeline(smoke_settings)
        temp_client = pipeline.store.client
        try:
            stats = pipeline.run(
                dry_run=True,
                limit=limit,
                force=True,
                rebuild=False,
            )
            if stats["chunks_loaded"] != limit or stats["chunks_embedded"] != limit:
                raise RuntimeError(
                    f"CUDA smoke expected {limit} embedded chunks, got "
                    f"{stats['chunks_embedded']} from {stats['chunks_loaded']} loaded"
                )

            model = pipeline.embedder._get_model()
            actual_device = str(model.device)
            if not actual_device.startswith("cuda"):
                raise RuntimeError(f"CUDA smoke model is running on {actual_device}, not CUDA")

            dimension = pipeline.embedder.dimension
            if not isinstance(dimension, int) or dimension <= 0:
                raise RuntimeError(f"Invalid embedding dimension: {dimension}")
        finally:
            temp_client.close()

    print(
        f"CUDA smoke passed: {limit} chunks embedded on {actual_device} "
        f"(dimension={dimension}); temporary index data removed"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and validate reproducible Ragas CI indexes")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "eval/ci_corpus_manifest.json",
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        help="Corpus parquet path; overrides chunks_path in the manifest.",
    )
    parser.add_argument(
        "--ci",
        action="store_true",
        help="Require CI-style clean index rebuilding.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate source data; with --limit, embed a temporary CUDA smoke sample.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help=f"CUDA smoke sample size (1-{MAX_CUDA_SMOKE_CHUNKS}); requires --dry-run.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = args.manifest
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    chunks_path_override = (
        resolve_manifest_path(args.chunks_path) if args.chunks_path is not None else None
    )

    try:
        if args.limit is not None and not args.dry_run:
            raise RuntimeError("--limit is only supported with --dry-run")
        if args.limit is not None and not 1 <= args.limit <= MAX_CUDA_SMOKE_CHUNKS:
            raise RuntimeError(f"CUDA smoke limit must be between 1 and {MAX_CUDA_SMOKE_CHUNKS}")
        if args.ci and args.dry_run:
            raise RuntimeError("--ci cannot be combined with --dry-run")

        if args.dry_run:
            manifest = load_manifest(manifest_path)
            chunks_path, gold_path = verify_manifest(manifest, chunks_path_override)

            frame = pd.read_parquet(chunks_path)
            chunk_count = len(frame)
            del frame
            if chunk_count != manifest["chunk_count"]:
                raise RuntimeError("Parquet chunk count mismatch")

            gold_rows = load_gold_dataset(gold_path)
            errors = validate_dataset(
                gold_rows,
                min_generation=EXPECTED_GENERATION_ROWS,
            )
            if errors:
                raise RuntimeError("Gold dataset validation failed:\n" + "\n".join(errors))

            if args.limit is not None:
                run_cuda_smoke(
                    get_settings(),
                    chunks_path=chunks_path,
                    limit=args.limit,
                )
                return 0

            print(
                f"Manifest dry-run passed: {chunk_count} chunks, "
                f"{len(generation_rows(gold_rows))} generation rows"
            )
            return 0

        if args.ci:
            print("CI mode: rebuilding Chroma and BM25 from tracked sources")

        return prepare_index(manifest_path, chunks_path_override)

    except Exception as exc:
        print(f"CI index preparation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
