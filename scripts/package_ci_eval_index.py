#!/usr/bin/env python3
"""Package the validated Chroma and BM25 indexes as a reproducible artifact."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.prepare_ci_eval_index import (  # noqa: E402
    load_manifest,
    resolve_manifest_path,
    sha256_file,
    verify_manifest,
)

ARTIFACT_MANIFEST_NAME = "artifact_manifest.json"
MODEL_REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class ArchiveEntry:
    archive_path: str
    source_path: Path | None
    content: bytes | None = None
    is_directory: bool = False


def collect_index_entries(chroma_dir: Path, bm25_path: Path) -> list[ArchiveEntry]:
    if chroma_dir.is_symlink():
        raise RuntimeError(f"Chroma directory must not be a symlink: {chroma_dir}")
    if not chroma_dir.is_dir():
        raise RuntimeError(f"Chroma directory not found: {chroma_dir}")
    if not bm25_path.is_file():
        raise RuntimeError(f"BM25 index not found: {bm25_path}")

    entries = [ArchiveEntry("chroma", chroma_dir, is_directory=True)]
    for path in sorted(chroma_dir.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"Index artifact contains a symlink: {path}")
        relative = path.relative_to(chroma_dir).as_posix()
        archive_path = f"chroma/{relative}"
        if path.is_dir():
            entries.append(ArchiveEntry(archive_path, path, is_directory=True))
        elif path.is_file():
            entries.append(ArchiveEntry(archive_path, path))
        else:
            raise RuntimeError(f"Unsupported index artifact entry: {path}")

    if not any(not entry.is_directory for entry in entries):
        raise RuntimeError(f"Chroma directory contains no files: {chroma_dir}")

    if bm25_path.is_symlink():
        raise RuntimeError(f"BM25 index must not be a symlink: {bm25_path}")
    entries.append(ArchiveEntry("bm25_index.pkl", bm25_path))
    return entries


def artifact_file_records(entries: list[ArchiveEntry]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for entry in entries:
        if entry.is_directory:
            continue
        if entry.source_path is not None:
            source = entry.source_path
            digest = sha256_file(source)
            size = source.stat().st_size
        elif entry.content is not None:
            digest = hashlib.sha256(entry.content).hexdigest()
            size = len(entry.content)
        else:
            raise RuntimeError(f"Archive entry has no content: {entry.archive_path}")
        records.append(
            {
                "path": entry.archive_path,
                "size_bytes": size,
                "sha256": digest,
            }
        )
    return sorted(records, key=lambda record: record["path"])


def _tree_sha256(records: list[dict[str, Any]], prefix: str) -> str:
    digest = hashlib.sha256()
    for record in records:
        if record["path"].startswith(prefix):
            digest.update(record["path"].encode("utf-8"))
            digest.update(b"\0")
            digest.update(bytes.fromhex(record["sha256"]))
            digest.update(b"\n")
    return digest.hexdigest()


def build_artifact_manifest(
    *,
    source_manifest: dict[str, Any],
    source_manifest_sha256: str,
    source_commit_sha: str,
    embedding_model_id: str,
    embedding_model_revision: str,
    vector_dimension: int,
    package_versions: dict[str, str],
    entries: list[ArchiveEntry],
) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit_sha):
        raise RuntimeError("Source commit must be a full 40-character Git SHA")
    if not MODEL_REVISION_PATTERN.fullmatch(embedding_model_revision):
        raise RuntimeError(
            "Embedding model revision must be a full 40-character Hugging Face commit SHA"
        )

    records = artifact_file_records(entries)
    bm25_records = [record for record in records if record["path"] == "bm25_index.pkl"]
    chroma_records = [record for record in records if record["path"].startswith("chroma/")]
    if len(bm25_records) != 1 or not chroma_records:
        raise RuntimeError("Archive must contain Chroma files and one BM25 index")

    return {
        "artifact_format_version": 1,
        "source": {
            "source_commit_sha": source_commit_sha,
            "source_manifest_sha256": source_manifest_sha256,
            "manifest_version": source_manifest.get("manifest_version"),
            "chunks_sha256": source_manifest["chunks_sha256"],
            "gold_sha256": source_manifest["gold_sha256"],
            "chunk_count": source_manifest["chunk_count"],
            "generation_row_count": source_manifest["generation_row_count"],
        },
        "embedding": {
            "model_id": embedding_model_id,
            "revision": embedding_model_revision,
            "vector_dimension": vector_dimension,
        },
        "versions": package_versions,
        "artifacts": {
            "chroma": {
                "path": "chroma/",
                "file_count": len(chroma_records),
                "tree_sha256": _tree_sha256(records, "chroma/"),
            },
            "bm25": {
                "path": "bm25_index.pkl",
                "size_bytes": bm25_records[0]["size_bytes"],
                "sha256": bm25_records[0]["sha256"],
            },
        },
        "files": records,
    }


def write_deterministic_archive(
    output_path: Path,
    entries: list[ArchiveEntry],
    artifact_manifest: dict[str, Any],
) -> None:
    output_path = output_path.resolve()

    for entry in entries:
        if entry.source_path is not None:
            source = entry.source_path.resolve()
            if source == output_path:
                raise RuntimeError("Archive output cannot overwrite an input file")
            if entry.is_directory and output_path.is_relative_to(source):
                raise RuntimeError("Archive output cannot be inside the Chroma directory")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (json.dumps(artifact_manifest, sort_keys=True, indent=2) + "\n").encode(
        "utf-8"
    )
    archive_entries = [
        *entries,
        ArchiveEntry(
            ARTIFACT_MANIFEST_NAME,
            None,
            content=manifest_bytes,
        ),
    ]

    temp_fd, temp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    os.close(temp_fd)
    temp_path = Path(temp_name)
    try:
        with temp_path.open("wb") as raw_file:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw_file,
                compresslevel=6,
                mtime=0,
            ) as compressed:
                with tarfile.open(
                    fileobj=compressed,
                    mode="w",
                    format=tarfile.PAX_FORMAT,
                ) as archive:
                    for entry in sorted(archive_entries, key=lambda item: item.archive_path):
                        info = tarfile.TarInfo(entry.archive_path)
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        info.mtime = 0
                        info.pax_headers = {}
                        if entry.is_directory:
                            info.type = tarfile.DIRTYPE
                            info.mode = 0o755
                            info.size = 0
                            archive.addfile(info)
                        else:
                            info.mode = 0o644
                            if entry.source_path is not None:
                                info.size = entry.source_path.stat().st_size
                                with entry.source_path.open("rb") as source_file:
                                    archive.addfile(info, source_file)
                            elif entry.content is not None:
                                info.size = len(entry.content)
                                archive.addfile(info, fileobj=io.BytesIO(entry.content))
                            else:
                                raise RuntimeError(
                                    f"Archive entry has no content: {entry.archive_path}"
                                )
        os.replace(temp_path, output_path)
    finally:
        temp_path.unlink(missing_ok=True)


def _source_commit_sha() -> str:
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status:
        raise RuntimeError(
            "Refusing to package from a dirty worktree; commit the exact build source first"
        )

    commit = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(f"Unexpected source commit SHA: {commit}")
    return commit


def _cached_model_revision(model_id: str) -> str:
    from huggingface_hub import try_to_load_from_cache

    config_path = try_to_load_from_cache(
        model_id,
        filename="config.json",
        revision="main",
    )
    if not isinstance(config_path, str):
        raise RuntimeError(
            f"No cached config found for {model_id}; build the index before packaging"
        )

    revision = Path(config_path).parent.name
    if not MODEL_REVISION_PATTERN.fullmatch(revision):
        raise RuntimeError(f"Could not determine a pinned Hugging Face revision for {model_id}")
    return revision


def _package_versions() -> dict[str, str]:
    distributions = {
        "chromadb": "chromadb",
        "rank_bm25": "rank-bm25",
        "joblib": "joblib",
        "sentence_transformers": "sentence-transformers",
        "torch": "torch",
    }
    return {
        key: importlib.metadata.version(distribution) for key, distribution in distributions.items()
    }


def package_index(
    manifest_path: Path,
    output_path: Path,
    chunks_path_override: Path | None = None,
) -> Path:
    from src.paperlens.embedding.vector_store import VectorStore
    from src.paperlens.retrieval.bm25 import BM25Retriever
    from src.paperlens.settings import get_settings

    source_commit = _source_commit_sha()
    source_manifest = load_manifest(manifest_path)
    verify_manifest(source_manifest, chunks_path_override)

    settings = get_settings()
    chroma_dir = settings.chroma_persist_dir
    bm25_path = settings.bm25_index_path
    if not chroma_dir.is_absolute():
        chroma_dir = ROOT / chroma_dir
    if not bm25_path.is_absolute():
        bm25_path = ROOT / bm25_path

    store = VectorStore(settings.model_copy(update={"chroma_persist_dir": chroma_dir}))
    client = store.client
    try:
        chroma_count = store.count()
        if chroma_count != source_manifest["chunk_count"]:
            raise RuntimeError(
                f"Chroma count mismatch: expected {source_manifest['chunk_count']}, "
                f"found {chroma_count}"
            )

        metadata = store.collection.get(include=["metadatas"])
        dimensions = {
            item.get("dimension")
            for item in metadata["metadatas"]
            if item and item.get("dimension") is not None
        }
        if len(dimensions) != 1:
            raise RuntimeError(
                f"Expected one consistent Chroma vector dimension, found {sorted(dimensions)}"
            )
        vector_dimension = dimensions.pop()
        if not isinstance(vector_dimension, int) or vector_dimension <= 0:
            raise RuntimeError(f"Invalid Chroma vector dimension: {vector_dimension}")
    finally:
        client.close()

    bm25 = BM25Retriever.load(bm25_path)
    if len(bm25.chunks) != source_manifest["chunk_count"]:
        raise RuntimeError(
            f"BM25 count mismatch: expected {source_manifest['chunk_count']}, "
            f"found {len(bm25.chunks)}"
        )

    entries = collect_index_entries(chroma_dir, bm25_path)
    artifact_manifest = build_artifact_manifest(
        source_manifest=source_manifest,
        source_manifest_sha256=sha256_file(manifest_path),
        source_commit_sha=source_commit,
        embedding_model_id=settings.embedding_model,
        embedding_model_revision=_cached_model_revision(settings.embedding_model),
        vector_dimension=vector_dimension,
        package_versions=_package_versions(),
        entries=entries,
    )
    write_deterministic_archive(output_path, entries, artifact_manifest)
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a deterministic Chroma/BM25 CI evaluation archive"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "eval/ci_corpus_manifest.json",
        help="Pinned corpus and gold manifest",
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        help="Corpus parquet path; overrides chunks_path in the manifest.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "dist/paperlens-ci-eval-index.tar.gz",
        help="Output .tar.gz path (default: dist/paperlens-ci-eval-index.tar.gz)",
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
    output_path = args.output
    if not output_path.is_absolute():
        output_path = ROOT / output_path

    try:
        package_index(manifest_path, output_path, chunks_path_override)
        print(f"CI index package created: {output_path}")
        print(f"SHA-256: {sha256_file(output_path)}")
        return 0
    except Exception as exc:
        print(
            f"CI index packaging failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
