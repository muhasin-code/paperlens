.PHONY: install install-dev lint format test run clean package-ci-eval-index


# ─── Setup ────────────────────────────────────────────────────────────────────────

install:
	@echo "-> Installing runtime dependencies (CPU torch first)..."
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -r requirements.txt

install-dev: install
	@echo "-> Installing development tools..."
	pip install -r requirements-dev.txt
	pre-commit install
	@echo " Dev environment ready. Run 'make lint' to verify."


# ─── Code Quality ─────────────────────────────────────────────────────────────────

lint:
	@echo "-> Running ruff linter..."
	ruff check src/ tests/

format:
	@echo "-> Running ruff formatter..."
	ruff format src/ tests/
	ruff check --fix src/ tests/


# ─── Testing ──────────────────────────────────────────────────────────────────────

test:
	@echo "-> Running pytest..."
	LANGFUSE_ENABLED=false pytest tests/ -v

test-streaming:
	@echo "-> Running streaming tests..."
	LANGFUSE_ENABLED=false pytest tests/test_api/test_query_stream.py -v


# ─── Ingestion ────────────────────────────────────────────────────────

ingest:
	@echo "-> Running full arXiv ingestion (~1-2 hours for 500 papers) ..."
	python scripts/ingest.py

ingest-dry:
	@echo "-> Dry run: fetching metadata only, no downloads ..."
	python scripts/ingest.py --dry-run


# ─── Parsing ──────────────────────────────────────────────────────

parse:
	@echo "-> Parsing PDFs into section-aware chunks (~30-60 min for 500 papers)..."
	python scripts/parse.py

parse-dry:
	@echo "-> Dry run: parsing first 5 papers, no writes..."
	python scripts/parse.py --dry-run --limit 5


# ─── Embedding ───────────────────────────────────────────────────────────

embed:
	@echo "-> Embedding chunks into ChromaDB (~10-20 minutes for 17k chunks)..."
	python scripts/embed.py

embed-dry:
	@echo "-> Dry run: embedding first 5 chunks, no writes..."
	python scripts/embed.py --dry-run --limit 5


# ─── BM25 Keyword Index (Phase 2) ───────────────────────────────────────────────────────────

bm25-build:
	@echo "-> Building BM25 keyword index..."
	python scripts/build_bm25.py;

bm25-rebuild:
	@echo "-> Rebuilding BM25 keyword index..."
	python scripts/build_bm25.py --rebuild

bm25-clean:
	@echo "-> Removing BM25 index..."
	rm -f data/bm25_index.pkl
	@echo "BM25 index removed."


# ─── Hybrid Retrieval (Phase 2.2) ─────────────────────────────────────────────

hybrid-verify:
	@echo "-> Verifying hybrid retrieval..."
	python scripts/verify_hybrid.py


# ─── Cross-Encoder Reranking (Phase 2.3) ─────────────────────────────────────────────

reranker-verify:
	@echo "-> Verifying cross-encoder reranking..."
	python scripts/verify_reranker.py


# ─── Citation Enforcement (Phase 2.4) ─────────────────────────────────────────────

prompt-verify:
	@echo "-> Verifying prompt loading..."
	python scripts/verify_prompt.py


# ─── Retrieval Quality Benchmark (Phase 2.5) ─────────────────────────────────────────────

eval-retrieval:
	@echo "-> Running retrieval quality benchmark..."
	@echo "   This runs in HEADLESS MODE (no Ollama/LLM required)."
	python scripts/evaluate_retrieval.py

validate-gold-schema:
	@echo "-> Validating gold schema only (no Chroma)..."
	LANGFUSE_ENABLED=false python scripts/validate_gold_dataset.py --schema-only --min-generation 75

validate-gold:
	@echo "-> Validating gold schema and Chroma chunk ids..."
	LANGFUSE_ENABLED=false python scripts/validate_gold_dataset.py --min-generation 75

eval-ragas-dry:
	@echo "-> Ragas dry run (no model, no network)..."
	LANGFUSE_ENABLED=false python scripts/evaluate_ragas.py --dry-run --limit 2

eval-ragas:
	@echo "-> Ragas baseline. Groq for generation and judge. BGE stays local."
	LANGFUSE_ENABLED=false python scripts/evaluate_ragas.py


# ─── Extraction Dataset (Phase 3) ───────────────────────────────────────────────

build-extraction-dataset:
	@echo "-> Building extraction dataset for QLoRA fine-tuning..."
	@echo "   This may take several hours due to API rate limits."
	@echo "   Use 'make build-extraction-dry' for a quick test."
	python scripts/build_extraction_dataset.py

build-extraction-dry:
	@echo "-> Dry run: annotating 5 examples, no writes..."
	python scripts/build_extraction_dataset.py --dry-run

validate-extraction-dataset:
	@echo "-> Validating extraction dataset..."
	python scripts/validate_extraction_dataset.py


# ─── QASPER Dataset Conversion (Phase 3.1 Remediation) ───────────────────────────────────────────

convert-qasper:
	@echo "-> Converting allenai/qasper to PaperLens extraction format..."
	python scripts/convert_qasper.py

convert-qasper-dry:
	@echo "-> Dry run: showing conversion stats without writing files..."
	python scripts/convert_qasper.py --dry-run


# ─── Kaggle Dataset Upload (Phase 3.2) ─────────────────────────────────────────────

upload-extraction-dataset:
	@echo "-> Installing kaggle CLI if not present..."
	@pip install kaggle -q 2>/dev/null || true
	@echo "-> Checking Kaggle API credentials..."
	@test -f ~/.kaggle/kaggle.json || (echo "Error: ~/.kaggle/kaggle.json not found."; echo "Download kaggle.json from Kaggle account settings and place it at ~/.kaggle/kaggle.json"; exit 1)
	@echo "-> Uploading extraction dataset to Kaggle..."
	@echo "   Dataset ID: muhasin/paperlens-extraction"
	cd data/extraction_dataset && kaggle datasets create -p . -u
	@echo "-> Dataset upload complete."


# ─── Extraction Evaluation (Phase 3.3) ─────────────────────────────────────────────

evaluate-extraction:
	@echo "-> Running extraction model evaluation..."
	@echo "   Comparing base model (Qwen/Qwen2.5-3B-Instruct) vs fine-tuned adapter"
	@echo "   This may take 1-3 hours depending on inference method."
	python scripts/evaluate_extraction.py

evaluate-extraction-dry:
	@echo "-> Dry run: evaluating first 10 examples..."
	python scripts/evaluate_extraction.py --dry-run


# ─── Extraction Inference (Phase 3.4) ──────────────────────────────────────────────

test-router:
	@echo "-> Running router unit tests..."
	pytest tests/test_extraction/test_router.py -v

test-extraction-inference:
	@echo "-> Running extraction inference tests..."
	pytest tests/test_extraction/test_inference.py -v


# ─── CI Evaluation (Phase 4.4) ──────────────────────────────────────────────

CI_EVAL_CHUNKS_PATH ?= data/processed/chunks.parquet

prepare-ci-eval-index:
	@echo "-> Preparing reproducible Ragas CI indexes..."
	LANGFUSE_ENABLED=false python scripts/prepare_ci_eval_index.py --ci --chunks-path "$(CI_EVAL_CHUNKS_PATH)"

package-ci-eval-index:
	@echo "-> Packaging Chroma/BM25 indexes for Ragas CI..."
	LANGFUSE_ENABLED=false python scripts/package_ci_eval_index.py --chunks-path "$(CI_EVAL_CHUNKS_PATH)"


# ─── Development Server ───────────────────────────────────────────────────────────

run-backend:
	@echo "-> Starting FastAPI dev server on http://localhost:8000 ..."
	uvicorn src.paperlens.main:app --reload --host 0.0.0.0 --port 8000

run-frontend:
	@echo "-> Starting the React backend server on http://localhost:3000 ..."
	cd frontend/ && npm run dev


# ─── Benchmarking ─────────────────────────────────────────────────────────────────

benchmark:
	@echo "-> Running Ollama inference benchmarks (phi4-mini + llama3.2:1b)..."
	@echo "   Ensure 'ollama serve' is running and models are pulled."
	python scripts/benchmark_ollama.py


# ─── Langfuse Observability (Milestone 4.1) ─────────────────────────────────────

langfuse-up:
	@echo "-> Starting Langfuse observability stack..."
	docker compose up -d langfuse-web langfuse-worker postgres clickhouse redis minio
	@echo "   UI: http://localhost:3000   (admin@paperlens.local / paperlens)"
	@echo "   Run 'make langfuse-logs' to watch logs."

langfuse-down:
	@echo "-> Stopping Langfuse stack..."
	docker compose down

langfuse-logs:
	@echo "-> Tailing Langfuse logs (Ctrl+C to exit)..."
	docker compose logs -f langfuse-web langfuse-worker

test-observability:
	@echo "-> Running observability unit tests..."
	pytest tests/test_observability/ -v


# ─── Cleanup ──────────────────────────────────────────────────────────────────────

clean:
	@echo "-> Cleaning build artifacts and caches..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null ||true
	find . -name "*.pyc" -delete 2>/dev/null || true
	find . -name "*.pyo" -delete 2>/dev/null || true
	rm -rf .pytest_cache/ .coverage htmlcov/
	@echo "Clean"


# ─── Help ─────────────────────────────────────────────────────────────────────────

help:
	@echo "Available targets:"
	@echo "  make install			Install runtime dependencies (CPU torch + requirements.txt)"
	@echo "  make install-dev 		Install runtime + dev tools + pre-commit hooks"
	@echo "  make lint 			Ruff lint check (no changes)"
	@echo "  make format			Ruff format + auto-fix (modifies files)"
	@echo "  make test			Run pytest suite"
	@echo "  make bm25-build     Build BM25 keyword index from chunks.parquet"
	@echo "  make bm25-rebuild	Rebuild BM25 keyword index from chunks.parquet forcefully"
	@echo "  make bm25-clean     Remove data/bm25_index.pkl"
	@echo "  make hybrid-verify    Smoke-test: hybrid retrieval with RRF"
	@echo "  make reranker-verify    Smoke-test: cross-encoder reranking"
	@echo "  make prompt-verify      Smoke-test: prompt loader"
	@echo "  make eval-retrieval      Run full retrieval benchmark (baseline vs hybrid vs hybrid+reranker)"
	@echo "  make validate-gold-schema   Validate gold JSONL without opening Chroma"
	@echo "  make validate-gold          Validate gold JSONL and Chroma chunk ids"
	@echo "  make eval-ragas-dry         Print two generation rows and exit"
	@echo "  make eval-ragas             Score generation gold with Ragas"
	@echo "  make build-extraction-dataset  Build extraction dataset (API annotation)"
	@echo "  make build-extraction-dry      Dry run: annotate 5 examples, no writes"
	@echo "  make validate-extraction-dataset Validate dataset integrity"
	@echo "  make convert-qasper      Convert allenai/qasper to extraction dataset format"
	@echo "  make convert-qasper-dry  Dry run: show stats without writing files"
	@echo "  make upload-extraction-dataset  Upload extraction_dataset to Kaggle as paperlens-extraction"
	@echo "  make evaluate-extraction      Compare base vs fine-tuned extraction model"
	@echo "  make evaluate-extraction-dry  Dry run: evaluate first 10 examples only"
	@echo "  make test-router                  Run router classification unit tests"
	@echo "  make test-extraction-inference    Run extraction inference unit tests"
	@echo "  make prepare-ci-eval-index CI_EVAL_CHUNKS_PATH=<path>  Rebuild indexes from the manifest-verified corpus"
	@echo "  make package-ci-eval-index CI_EVAL_CHUNKS_PATH=<path>  Package indexes built from the manifest-verified corpus"
	@echo "  make run-backend		Start FastAPI dev server"
	@echo "  make run-frontend		Start React dev server"
	@echo "  make benchmark      		Run Ollama inference benchmarks (tokens/sec, TTFT, RAM)"
	@echo "  make langfuse-up                 Start Langfuse stack (UI + DBs)"
	@echo "  make langfuse-down               Stop Langfuse stack"
	@echo "  make langfuse-logs               Tail Langfuse logs"
	@echo "  make test-observability          Run observability unit tests"
	@echo "  make test-streaming          Run streaming-specific tests"
	@echo "  make clean			Remove __pycache__, .pyc, pytest and coverage artifacts"
	@echo "  make ingest			Run full arXiv ingestion pipeline"
	@echo "  make ingest-dry			Preview what would be ingested (no downloads)"
	@echo "  make parse			Run full PDF parsing pipeline"
	@echo "  make parse-dry			Preview parsing on 5 papers (no writes)"
	@echo "  make embed			Run full embedding pipeline into ChromaDB"
	@echo "  make embed-dry 		Preview embedding on 5 chunks (no writes)"
