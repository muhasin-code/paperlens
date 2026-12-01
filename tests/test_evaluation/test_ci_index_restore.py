import hashlib
import io
import json
import tarfile

import pytest
from scripts.restore_ci_eval_index import restore_dataset_directory, restore_index


def _create_archive(tmp_path, source_manifest_path):
    source_manifest = json.loads(source_manifest_path.read_text())
    payloads = {
        "chroma/chroma.sqlite3": b"chroma-data",
        "bm25_index.pkl": b"bm25-data",
    }
    records = [
        {
            "path": name,
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        for name, content in sorted(payloads.items())
    ]
    chroma_record = next(record for record in records if record["path"].startswith("chroma/"))
    chroma_tree = hashlib.sha256(
        chroma_record["path"].encode() + b"\0" + bytes.fromhex(chroma_record["sha256"]) + b"\n"
    ).hexdigest()
    bm25_record = next(record for record in records if record["path"] == "bm25_index.pkl")
    artifact_manifest = {
        "artifact_format_version": 1,
        "source": {
            "chunks_sha256": source_manifest["chunks_sha256"],
            "gold_sha256": source_manifest["gold_sha256"],
            "chunk_count": source_manifest["chunk_count"],
            "generation_row_count": source_manifest["generation_row_count"],
        },
        "embedding": {
            "model_id": "BAAI/bge-large-en-v1.5",
            "revision": "c" * 40,
            "vector_dimension": 1024,
        },
        "artifacts": {
            "chroma": {"file_count": 1, "tree_sha256": chroma_tree},
            "bm25": {
                "size_bytes": bm25_record["size_bytes"],
                "sha256": bm25_record["sha256"],
            },
        },
        "files": records,
    }
    archive_path = tmp_path / "index.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for name, content in payloads.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
        directory = tarfile.TarInfo("chroma")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        manifest_bytes = json.dumps(artifact_manifest).encode()
        manifest = tarfile.TarInfo("artifact_manifest.json")
        manifest.size = len(manifest_bytes)
        archive.addfile(manifest, io.BytesIO(manifest_bytes))
    return archive_path


def _source_manifest(tmp_path):
    path = tmp_path / "ci_corpus_manifest.json"
    path.write_text(
        json.dumps(
            {
                "chunks_sha256": "1" * 64,
                "gold_sha256": "2" * 64,
                "chunk_count": 17330,
                "generation_row_count": 75,
            }
        )
    )
    return path


def test_restore_verifies_and_places_both_indexes(tmp_path):
    manifest_path = _source_manifest(tmp_path)
    archive_path = _create_archive(tmp_path, manifest_path)
    chroma_dir = tmp_path / "data" / "chroma"
    bm25_path = tmp_path / "data" / "bm25_index.pkl"

    restore_index(
        archive_path,
        hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        manifest_path,
        chroma_dir,
        bm25_path,
    )

    assert (chroma_dir / "chroma.sqlite3").read_bytes() == b"chroma-data"
    assert bm25_path.read_bytes() == b"bm25-data"


def test_restore_rejects_archive_hash_mismatch(tmp_path):
    manifest_path = _source_manifest(tmp_path)
    archive_path = _create_archive(tmp_path, manifest_path)

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        restore_index(
            archive_path,
            "0" * 64,
            manifest_path,
            tmp_path / "data" / "chroma",
            tmp_path / "data" / "bm25_index.pkl",
        )


def test_restore_rejects_unsafe_archive_paths(tmp_path):
    manifest_path = _source_manifest(tmp_path)
    archive_path = tmp_path / "unsafe.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        manifest = tarfile.TarInfo("artifact_manifest.json")
        manifest.size = 2
        archive.addfile(manifest, io.BytesIO(b"{}"))
        unsafe = tarfile.TarInfo("../outside.txt")
        unsafe.size = 1
        archive.addfile(unsafe, io.BytesIO(b"x"))

    with pytest.raises(RuntimeError, match="Unsafe path"):
        restore_index(
            archive_path,
            hashlib.sha256(archive_path.read_bytes()).hexdigest(),
            manifest_path,
            tmp_path / "data" / "chroma",
            tmp_path / "data" / "bm25_index.pkl",
        )


def test_restore_from_kaggle_extracted_dataset_files(tmp_path):
    manifest_path = _source_manifest(tmp_path)
    archive_path = _create_archive(tmp_path, manifest_path)
    source_dir = tmp_path / "downloaded-dataset"
    source_dir.mkdir()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            if member.isdir():
                (source_dir / member.name).mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                destination = source_dir / member.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                stream = archive.extractfile(member)
                assert stream is not None
                destination.write_bytes(stream.read())

    chroma_dir = tmp_path / "data" / "chroma"
    bm25_path = tmp_path / "data" / "bm25_index.pkl"
    restore_dataset_directory(source_dir, manifest_path, chroma_dir, bm25_path)

    assert (chroma_dir / "chroma.sqlite3").read_bytes() == b"chroma-data"
    assert bm25_path.read_bytes() == b"bm25-data"


def test_restore_directory_rejects_modified_file(tmp_path):
    manifest_path = _source_manifest(tmp_path)
    archive_path = _create_archive(tmp_path, manifest_path)
    source_dir = tmp_path / "downloaded-dataset"
    source_dir.mkdir()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            if member.isdir():
                (source_dir / member.name).mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                destination = source_dir / member.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                stream = archive.extractfile(member)
                assert stream is not None
                destination.write_bytes(stream.read())
    (source_dir / "bm25_index.pkl").write_bytes(b"tampered")

    with pytest.raises(RuntimeError, match="integrity check failed"):
        restore_dataset_directory(
            source_dir,
            manifest_path,
            tmp_path / "data" / "chroma",
            tmp_path / "data" / "bm25_index.pkl",
        )
