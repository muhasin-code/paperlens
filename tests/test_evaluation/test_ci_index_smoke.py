from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import scripts.prepare_ci_eval_index as prepare_ci_eval_index
import torch

from src.paperlens.settings import Settings


def test_cuda_smoke_embeds_only_in_temporary_paths(tmp_path, monkeypatch):
    source_chunks = tmp_path / "chunks.parquet"
    source_chunks.touch()
    real_chroma = tmp_path / "real-chroma"
    real_checkpoint = tmp_path / "real-checkpoint.jsonl"
    pipeline_instances = []

    class FakePipeline:
        def __init__(self, settings):
            self.settings = settings
            self.store = SimpleNamespace(client=MagicMock())
            self.embedder = SimpleNamespace(
                _get_model=lambda: SimpleNamespace(device="cuda:0"),
                dimension=1024,
            )
            pipeline_instances.append(self)

        def run(self, **kwargs):
            assert kwargs == {
                "dry_run": True,
                "limit": 100,
                "force": True,
                "rebuild": False,
            }
            return {"chunks_loaded": 100, "chunks_embedded": 100}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(prepare_ci_eval_index, "EmbeddingPipeline", FakePipeline)
    settings = Settings(
        _env_file=None,
        embedding_device="cuda",
        chroma_persist_dir=real_chroma,
        embedding_checkpoint_path=real_checkpoint,
    )

    prepare_ci_eval_index.run_cuda_smoke(settings, source_chunks, limit=100)

    smoke_settings = pipeline_instances[0].settings
    assert smoke_settings.processed_chunks_path == source_chunks
    assert smoke_settings.chroma_persist_dir != real_chroma
    assert smoke_settings.embedding_checkpoint_path != real_checkpoint
    assert not smoke_settings.chroma_persist_dir.exists()
    pipeline_instances[0].store.client.close.assert_called_once()
    assert not real_chroma.exists()
    assert not real_checkpoint.exists()


def test_cuda_smoke_rejects_cpu_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    settings = Settings(_env_file=None, embedding_device="cpu")

    with pytest.raises(RuntimeError, match="EMBEDDING_DEVICE=cuda"):
        prepare_ci_eval_index.run_cuda_smoke(settings, tmp_path / "chunks.parquet", 100)


def test_cuda_smoke_rejects_unavailable_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    settings = Settings(_env_file=None, embedding_device="cuda")

    with pytest.raises(RuntimeError, match="torch.cuda.is_available"):
        prepare_ci_eval_index.run_cuda_smoke(settings, tmp_path / "chunks.parquet", 100)


def test_cuda_smoke_rejects_model_that_ended_up_on_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    class FakePipeline:
        def __init__(self, settings):
            self.store = SimpleNamespace(client=MagicMock())
            self.embedder = SimpleNamespace(
                _get_model=lambda: SimpleNamespace(device="cpu"),
                dimension=1024,
            )

        def run(self, **kwargs):
            return {"chunks_loaded": 100, "chunks_embedded": 100}

    monkeypatch.setattr(prepare_ci_eval_index, "EmbeddingPipeline", FakePipeline)
    settings = Settings(_env_file=None, embedding_device="cuda")

    with pytest.raises(RuntimeError, match="not CUDA"):
        prepare_ci_eval_index.run_cuda_smoke(settings, tmp_path / "chunks.parquet", 100)


@pytest.mark.parametrize("limit", [0, 101])
def test_cuda_smoke_rejects_unsafe_sample_sizes(tmp_path, limit):
    settings = Settings(_env_file=None, embedding_device="cuda")

    with pytest.raises(RuntimeError, match="between 1 and 100"):
        prepare_ci_eval_index.run_cuda_smoke(settings, tmp_path / "chunks.parquet", limit)


def test_cli_accepts_limited_dry_run():
    args = prepare_ci_eval_index.parse_args(
        [
            "--dry-run",
            "--limit",
            "100",
            "--chunks-path",
            "/kaggle/input/paperlens-corpus/chunks.parquet",
        ]
    )

    assert args.dry_run is True
    assert args.limit == 100
    assert args.chunks_path.as_posix() == "/kaggle/input/paperlens-corpus/chunks.parquet"


def test_limit_without_dry_run_cannot_start_full_build(monkeypatch):
    monkeypatch.setattr(
        prepare_ci_eval_index,
        "prepare_index",
        lambda _: pytest.fail("full build must not run"),
    )

    assert prepare_ci_eval_index.main(["--limit", "100"]) == 1
