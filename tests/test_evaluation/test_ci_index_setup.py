import hashlib
import json

from scripts.prepare_ci_eval_index import (
    load_manifest,
    sha256_file,
    unique_chunk_ids,
    verify_manifest,
)


def test_sha256_file(tmp_path):
    path = tmp_path / "corpus.bin"
    path.write_bytes(b"paperlens")
    assert sha256_file(path) == hashlib.sha256(b"paperlens").hexdigest()


def test_manifest_round_trip(tmp_path):
    chunks = tmp_path / "chunks.parquet"
    gold = tmp_path / "gold.jsonl"
    chunks.write_bytes(b"chunks")
    gold.write_bytes(b'{"id":"qa_001"}\n')

    manifest = {
        "chunks_path": str(chunks),
        "chunks_sha256": sha256_file(chunks),
        "chunk_count": 17330,
        "gold_path": str(gold),
        "gold_sha256": sha256_file(gold),
        "generation_row_count": 75,
    }

    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    loaded = load_manifest(path)
    assert loaded["chunk_count"] == 17330


def test_chunk_ids_are_deduplicated():
    rows = [
        {
            "relevant_chunk_ids": ["2606.24133v1_chunk_0001"],
            "source_chunk_ids": [
                "2606.24133v1_chunk_0001",
                "2606.24133v1_chunk_0002",
            ],
        }
    ]

    assert unique_chunk_ids(rows) == [
        "2606.24133v1_chunk_0001",
        "2606.24133v1_chunk_0002",
    ]


def test_verify_manifest_rejects_changed_hash(tmp_path):
    chunks = tmp_path / "chunks.parquet"
    gold = tmp_path / "gold.jsonl"
    chunks.write_bytes(b"chunks")
    gold.write_bytes(b"gold")

    manifest = {
        "chunks_path": str(chunks),
        "chunks_sha256": "0" * 64,
        "chunk_count": 17330,
        "gold_path": str(gold),
        "gold_sha256": sha256_file(gold),
        "generation_row_count": 75,
    }

    try:
        verify_manifest(manifest)
        raise AssertionError("expected manifest mismatch")
    except RuntimeError as exc:
        assert "chunks SHA-256 mismatch" in str(exc)


def test_verify_manifest_accepts_external_chunks_override(tmp_path):
    chunks = tmp_path / "kaggle-input" / "chunks.parquet"
    chunks.parent.mkdir()
    chunks.write_bytes(b"private kaggle corpus")
    gold = tmp_path / "gold.jsonl"
    gold.write_bytes(b"gold")
    manifest = {
        "chunks_path": "data/processed/chunks.parquet",
        "chunks_sha256": sha256_file(chunks),
        "chunk_count": 17330,
        "gold_path": str(gold),
        "gold_sha256": sha256_file(gold),
        "generation_row_count": 75,
    }

    chunks_path, gold_path = verify_manifest(manifest, chunks_path_override=chunks)

    assert chunks_path == chunks.resolve()
    assert gold_path == gold.resolve()


def test_verify_manifest_checks_override_hash(tmp_path):
    chunks = tmp_path / "mounted-chunks.parquet"
    chunks.write_bytes(b"unexpected corpus")
    gold = tmp_path / "gold.jsonl"
    gold.write_bytes(b"gold")
    manifest = {
        "chunks_path": "data/processed/chunks.parquet",
        "chunks_sha256": "0" * 64,
        "chunk_count": 17330,
        "gold_path": str(gold),
        "gold_sha256": sha256_file(gold),
        "generation_row_count": 75,
    }

    try:
        verify_manifest(manifest, chunks_path_override=chunks)
        raise AssertionError("expected external corpus hash mismatch")
    except RuntimeError as exc:
        assert "Corpus chunks SHA-256 mismatch" in str(exc)
