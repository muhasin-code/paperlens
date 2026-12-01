#!/usr/bin/env python3
"""Verify and restore the pinned Chroma/BM25 CI evaluation index."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_MANIFEST = ROOT / "eval/ci_corpus_manifest.json"
DEFAULT_CHROMA_DIR = ROOT / "data/chroma"
DEFAULT_BM25_PATH = ROOT / "data/bm25_index.pkl"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
sys.path.insert(0, str(ROOT))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json_member(archive: tarfile.TarFile, member: tarfile.TarInfo) -> dict[str, Any]:
    stream = archive.extractfile(member)
    if stream is None:
        raise RuntimeError(f"Unable to read archive manifest: {member.name}")
    try:
        value = json.load(stream)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Artifact manifest is not valid JSON") from exc
    if not isinstance(value, dict):
        raise RuntimeError("Artifact manifest must be a JSON object")
    return value


def _safe_member_path(name: str) -> PurePosixPath:
    if "\\" in name:
        raise RuntimeError(f"Unsupported path in artifact archive: {name}")
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise RuntimeError(f"Unsafe path in artifact archive: {name}")
    return path


def _validate_manifest(
    artifact_manifest: dict[str, Any],
    source_manifest: dict[str, Any],
    actual_files: set[str],
    open_file: Callable[[str], BinaryIO],
) -> None:
    if artifact_manifest.get("artifact_format_version") != 1:
        raise RuntimeError("Unsupported CI index artifact format")

    source = artifact_manifest.get("source")
    if not isinstance(source, dict):
        raise RuntimeError("Artifact manifest is missing source metadata")
    source_fields = {
        "chunks_sha256": "chunks_sha256",
        "gold_sha256": "gold_sha256",
        "chunk_count": "chunk_count",
        "generation_row_count": "generation_row_count",
    }
    for artifact_key, source_key in source_fields.items():
        if source.get(artifact_key) != source_manifest.get(source_key):
            raise RuntimeError(f"Artifact source mismatch for {artifact_key}")

    embedding = artifact_manifest.get("embedding")
    if (
        not isinstance(embedding, dict)
        or not isinstance(embedding.get("model_id"), str)
        or not isinstance(embedding.get("revision"), str)
        or not re.fullmatch(r"[0-9a-f]{40}", embedding["revision"])
        or not isinstance(embedding.get("vector_dimension"), int)
        or embedding["vector_dimension"] <= 0
    ):
        raise RuntimeError("Artifact embedding metadata is invalid")

    records = artifact_manifest.get("files")
    if not isinstance(records, list):
        raise RuntimeError("Artifact manifest has no file records")

    expected_records: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise RuntimeError("Artifact file record must be an object")
        name = record.get("path")
        size = record.get("size_bytes")
        digest = record.get("sha256")
        if (
            not isinstance(name, str)
            or name in expected_records
            or not (name == "bm25_index.pkl" or name.startswith("chroma/"))
            or not isinstance(size, int)
            or size < 0
            or not isinstance(digest, str)
            or not SHA256_PATTERN.fullmatch(digest)
        ):
            raise RuntimeError(f"Invalid artifact file record: {record!r}")
        expected_records[name] = record

    if "bm25_index.pkl" not in expected_records or not any(
        name.startswith("chroma/") for name in expected_records
    ):
        raise RuntimeError("Artifact must contain Chroma files and a BM25 index")

    if actual_files != {*expected_records, "artifact_manifest.json"}:
        raise RuntimeError("Artifact contents do not match the file records")

    for name, record in expected_records.items():
        stream = open_file(name)
        digest = hashlib.sha256()
        size = 0
        with stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
                size += len(block)
        if size != record["size_bytes"] or digest.hexdigest() != record["sha256"]:
            raise RuntimeError(f"Artifact file integrity check failed: {name}")

    artifacts = artifact_manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise RuntimeError("Artifact manifest is missing index metadata")
    chroma = artifacts.get("chroma")
    bm25 = artifacts.get("bm25")
    chroma_records = [
        record for name, record in expected_records.items() if name.startswith("chroma/")
    ]
    bm25_record = expected_records["bm25_index.pkl"]
    if (
        not isinstance(chroma, dict)
        or chroma.get("file_count") != len(chroma_records)
        or chroma.get("tree_sha256") != _tree_sha256(chroma_records)
    ):
        raise RuntimeError("Chroma tree metadata does not match artifact files")
    if (
        not isinstance(bm25, dict)
        or bm25.get("size_bytes") != bm25_record["size_bytes"]
        or bm25.get("sha256") != bm25_record["sha256"]
    ):
        raise RuntimeError("BM25 metadata does not match artifact file")


def _validate_archive(
    archive: tarfile.TarFile,
    source_manifest: dict[str, Any],
) -> tuple[dict[str, tarfile.TarInfo], dict[str, tarfile.TarInfo]]:
    files, directories = _validated_members(archive)
    artifact_manifest = _read_json_member(archive, files["artifact_manifest.json"])

    def open_file(name: str) -> BinaryIO:
        stream = archive.extractfile(files[name])
        if stream is None:
            raise RuntimeError(f"Unable to read artifact file: {name}")
        return stream

    _validate_manifest(artifact_manifest, source_manifest, set(files), open_file)
    return files, directories


def _validate_dataset_directory(
    source_dir: Path,
    source_manifest: dict[str, Any],
) -> dict[str, Path]:
    if source_dir.is_symlink() or not source_dir.is_dir():
        raise RuntimeError(f"Kaggle dataset directory not found or is a symlink: {source_dir}")
    manifest_path = source_dir / "artifact_manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise RuntimeError(f"Artifact manifest not found or is a symlink: {manifest_path}")

    files: dict[str, Path] = {}
    for path in source_dir.rglob("*"):
        if path.is_symlink():
            raise RuntimeError(f"Kaggle dataset contains a symlink: {path}")
        relative = path.relative_to(source_dir).as_posix()
        _safe_member_path(relative)
        if path.is_dir():
            if relative != "chroma" and not relative.startswith("chroma/"):
                raise RuntimeError(f"Unexpected directory in Kaggle dataset: {relative}")
        elif path.is_file():
            files[relative] = path
        else:
            raise RuntimeError(f"Unsupported Kaggle dataset entry: {relative}")

    try:
        artifact_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Artifact manifest is not valid JSON") from exc
    if not isinstance(artifact_manifest, dict):
        raise RuntimeError("Artifact manifest must be a JSON object")

    def open_file(name: str) -> BinaryIO:
        try:
            return files[name].open("rb")
        except KeyError as exc:
            raise RuntimeError(f"Artifact file is missing: {name}") from exc

    _validate_manifest(artifact_manifest, source_manifest, set(files), open_file)
    return files


def _tree_sha256(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda item: item["path"]):
        digest.update(record["path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(record["sha256"]))
        digest.update(b"\n")
    return digest.hexdigest()


def _validated_members(
    archive: tarfile.TarFile,
) -> tuple[dict[str, tarfile.TarInfo], dict[str, tarfile.TarInfo]]:
    files: dict[str, tarfile.TarInfo] = {}
    directories: dict[str, tarfile.TarInfo] = {}
    for member in archive.getmembers():
        path = _safe_member_path(member.name)
        name = path.as_posix()
        if name in files or name in directories:
            raise RuntimeError(f"Duplicate path in artifact archive: {name}")
        if name == "artifact_manifest.json":
            if not member.isfile():
                raise RuntimeError("Artifact manifest must be a regular file")
            files[name] = member
        elif name == "bm25_index.pkl" or name.startswith("chroma/"):
            if member.isfile():
                files[name] = member
            elif member.isdir():
                directories[name] = member
            else:
                raise RuntimeError(f"Unsupported entry type in artifact archive: {name}")
        elif name == "chroma" and member.isdir():
            directories[name] = member
        else:
            raise RuntimeError(f"Unexpected path in artifact archive: {name}")

    if "artifact_manifest.json" not in files or "chroma" not in directories:
        raise RuntimeError("Artifact archive is missing required entries")
    return files, directories


def _extract_validated(
    archive: tarfile.TarFile,
    files: dict[str, tarfile.TarInfo],
    directories: dict[str, tarfile.TarInfo],
    staging_dir: Path,
) -> None:
    for name in sorted(directories):
        (staging_dir / Path(*PurePosixPath(name).parts)).mkdir(parents=True, exist_ok=True)
    for name, member in files.items():
        if name == "artifact_manifest.json":
            continue
        destination = staging_dir / Path(*PurePosixPath(name).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        source = archive.extractfile(member)
        if source is None:
            raise RuntimeError(f"Unable to extract artifact file: {name}")
        with source, destination.open("xb") as target:
            shutil.copyfileobj(source, target)


def restore_index(
    archive_path: Path,
    expected_sha256: str,
    source_manifest_path: Path,
    chroma_dir: Path,
    bm25_path: Path,
) -> None:
    if not SHA256_PATTERN.fullmatch(expected_sha256):
        raise RuntimeError("Expected archive SHA-256 must be 64 lowercase hexadecimal characters")
    if archive_path.is_symlink() or not archive_path.is_file():
        raise RuntimeError(f"CI index archive not found or is a symlink: {archive_path}")
    if sha256_file(archive_path) != expected_sha256:
        raise RuntimeError("CI index archive SHA-256 mismatch")

    try:
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Unable to load source corpus manifest: {source_manifest_path}"
        ) from exc
    if not isinstance(source_manifest, dict):
        raise RuntimeError("Source corpus manifest must be a JSON object")

    if chroma_dir.exists() or chroma_dir.is_symlink():
        raise RuntimeError(f"Refusing to overwrite existing Chroma index: {chroma_dir}")
    if bm25_path.exists() or bm25_path.is_symlink():
        raise RuntimeError(f"Refusing to overwrite existing BM25 index: {bm25_path}")
    if chroma_dir.parent.resolve() != bm25_path.parent.resolve():
        raise RuntimeError("Chroma and BM25 indexes must share a parent directory")
    chroma_dir.parent.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archive_path, mode="r:gz") as archive:
        files, directories = _validate_archive(archive, source_manifest)

        with tempfile.TemporaryDirectory(
            prefix=".ci-eval-index-",
            dir=chroma_dir.parent,
        ) as temp_dir:
            staging_dir = Path(temp_dir)
            _extract_validated(archive, files, directories, staging_dir)
            os.replace(staging_dir / "chroma", chroma_dir)
            os.replace(staging_dir / "bm25_index.pkl", bm25_path)


def restore_dataset_directory(
    source_dir: Path,
    source_manifest_path: Path,
    chroma_dir: Path,
    bm25_path: Path,
) -> None:
    try:
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Unable to load source corpus manifest: {source_manifest_path}"
        ) from exc
    if not isinstance(source_manifest, dict):
        raise RuntimeError("Source corpus manifest must be a JSON object")

    files = _validate_dataset_directory(source_dir, source_manifest)
    if chroma_dir.exists() or chroma_dir.is_symlink():
        raise RuntimeError(f"Refusing to overwrite existing Chroma index: {chroma_dir}")
    if bm25_path.exists() or bm25_path.is_symlink():
        raise RuntimeError(f"Refusing to overwrite existing BM25 index: {bm25_path}")
    if chroma_dir.parent.resolve() != bm25_path.parent.resolve():
        raise RuntimeError("Chroma and BM25 indexes must share a parent directory")
    chroma_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=".ci-eval-index-",
        dir=chroma_dir.parent,
    ) as temp_dir:
        staging_dir = Path(temp_dir)
        staged_chroma = staging_dir / "chroma"
        staged_chroma.mkdir()
        for name, source in files.items():
            if name in {"artifact_manifest.json", "bm25_index.pkl"}:
                continue
            destination = staging_dir / Path(*PurePosixPath(name).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        os.replace(staged_chroma, chroma_dir)
        shutil.copyfile(files["bm25_index.pkl"], staging_dir / "bm25_index.pkl")
        os.replace(staging_dir / "bm25_index.pkl", bm25_path)


def validate_restored_index(source_manifest_path: Path, chroma_dir: Path, bm25_path: Path) -> int:
    from src.paperlens.embedding.vector_store import VectorStore
    from src.paperlens.retrieval.bm25 import BM25Retriever
    from src.paperlens.settings import get_settings

    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    expected_count = source_manifest.get("chunk_count")
    if not isinstance(expected_count, int) or expected_count <= 0:
        raise RuntimeError("Source corpus manifest has an invalid chunk count")

    settings = get_settings()
    store = VectorStore(settings.model_copy(update={"chroma_persist_dir": chroma_dir}))
    try:
        chroma_count = store.count()
    finally:
        store.client.close()
    if chroma_count != expected_count:
        raise RuntimeError(
            f"Chroma count mismatch: expected {expected_count}, found {chroma_count}"
        )

    bm25 = BM25Retriever.load(bm25_path)
    if len(bm25.chunks) != expected_count:
        raise RuntimeError(
            f"BM25 count mismatch: expected {expected_count}, found {len(bm25.chunks)}"
        )
    return expected_count


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Restore a verified CI evaluation index")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--source-dir", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--bm25-path", type=Path, default=DEFAULT_BM25_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.source_dir is not None:
            restore_dataset_directory(
                args.source_dir,
                args.source_manifest,
                args.chroma_dir,
                args.bm25_path,
            )
        else:
            if args.expected_sha256 is None:
                raise RuntimeError("--expected-sha256 is required with --archive")
            restore_index(
                args.archive,
                args.expected_sha256,
                args.source_manifest,
                args.chroma_dir,
                args.bm25_path,
            )
        chunk_count = validate_restored_index(
            args.source_manifest,
            args.chroma_dir,
            args.bm25_path,
        )
        print(f"CI index restored: {args.chroma_dir} and {args.bm25_path}")
        print(f"Validated {chunk_count} Chroma and BM25 chunks")
        if args.archive is not None:
            print(f"SHA-256: {sha256_file(args.archive)}")
        return 0
    except (ImportError, OSError, RuntimeError, tarfile.TarError, json.JSONDecodeError) as exc:
        print(f"CI index restore failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
