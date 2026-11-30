import hashlib
import json
import tarfile

import pytest
from scripts.package_ci_eval_index import (
    artifact_file_records,
    build_artifact_manifest,
    collect_index_entries,
    parse_args,
    write_deterministic_archive,
)


def test_manifest_records_source_versions_and_artifact_hashes(tmp_path):
    chroma = tmp_path / "chroma"
    chroma.mkdir()
    chroma_file = chroma / "chroma.sqlite3"
    chroma_file.write_bytes(b"chroma-data")
    bm25 = tmp_path / "bm25_index.pkl"
    bm25.write_bytes(b"bm25-data")

    entries = collect_index_entries(chroma, bm25)
    manifest = build_artifact_manifest(
        source_manifest={
            "manifest_version": "4.4.0",
            "chunks_sha256": "a" * 64,
            "gold_sha256": "b" * 64,
            "chunk_count": 17330,
            "generation_row_count": 75,
        },
        source_manifest_sha256="c" * 64,
        source_commit_sha="d" * 40,
        embedding_model_id="BAAI/bge-large-en-v1.5",
        embedding_model_revision="e" * 40,
        vector_dimension=1024,
        package_versions={
            "chromadb": "1.5.9",
            "rank_bm25": "0.2.2",
            "joblib": "1.5.3",
            "sentence_transformers": "5.6.0",
            "torch": "2.12.1",
        },
        entries=entries,
    )

    assert manifest["source"]["source_commit_sha"] == "d" * 40
    assert manifest["embedding"] == {
        "model_id": "BAAI/bge-large-en-v1.5",
        "revision": "e" * 40,
        "vector_dimension": 1024,
    }
    files = {item["path"]: item for item in manifest["files"]}
    assert files["chroma/chroma.sqlite3"]["sha256"] == hashlib.sha256(b"chroma-data").hexdigest()
    assert files["bm25_index.pkl"]["sha256"] == hashlib.sha256(b"bm25-data").hexdigest()
    assert manifest["artifacts"]["chroma"]["file_count"] == 1
    assert manifest["artifacts"]["bm25"]["sha256"] == files["bm25_index.pkl"]["sha256"]


def test_archive_is_deterministic_and_contains_only_index_payloads(tmp_path):
    chroma = tmp_path / "chroma"
    chroma.mkdir()
    (chroma / "chroma.sqlite3").write_bytes(b"sqlite")
    segment = chroma / "segment"
    segment.mkdir()
    (segment / "index.bin").write_bytes(b"vectors")
    bm25 = tmp_path / "bm25_index.pkl"
    bm25.write_bytes(b"bm25")
    (tmp_path / "answers.jsonl").write_text("must not be included")

    entries = collect_index_entries(chroma, bm25)
    manifest = {"files": artifact_file_records(entries)}
    first = tmp_path / "one.tar.gz"
    second = tmp_path / "two.tar.gz"

    write_deterministic_archive(first, entries, manifest)
    write_deterministic_archive(second, entries, manifest)

    assert first.read_bytes() == second.read_bytes()
    with tarfile.open(first, "r:gz") as archive:
        names = set(archive.getnames())
        assert names == {
            "artifact_manifest.json",
            "bm25_index.pkl",
            "chroma",
            "chroma/chroma.sqlite3",
            "chroma/segment",
            "chroma/segment/index.bin",
        }
        saved_manifest = json.load(archive.extractfile("artifact_manifest.json"))
        assert saved_manifest == manifest


def test_packager_rejects_chroma_symlinks(tmp_path):
    chroma = tmp_path / "chroma"
    chroma.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("not part of the index")
    (chroma / "linked-file").symlink_to(outside)
    bm25 = tmp_path / "bm25_index.pkl"
    bm25.write_bytes(b"bm25")

    with pytest.raises(RuntimeError, match="symlink"):
        collect_index_entries(chroma, bm25)


def test_archive_output_cannot_be_written_inside_chroma(tmp_path):
    chroma = tmp_path / "chroma"
    chroma.mkdir()
    (chroma / "chroma.sqlite3").write_bytes(b"sqlite")
    bm25 = tmp_path / "bm25_index.pkl"
    bm25.write_bytes(b"bm25")

    with pytest.raises(RuntimeError, match="inside the Chroma directory"):
        write_deterministic_archive(
            chroma / "package.tar.gz",
            collect_index_entries(chroma, bm25),
            {},
        )


def test_package_cli_accepts_mounted_corpus_path():
    args = parse_args(
        [
            "--chunks-path",
            "/kaggle/input/paperlens-corpus/chunks.parquet",
        ]
    )

    assert args.chunks_path.as_posix() == "/kaggle/input/paperlens-corpus/chunks.parquet"
