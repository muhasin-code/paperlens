# Ragas CI Evaluation Gate

The CI workflow runs lint and tests automatically. The live Ragas faithfulness
gate is manual so routine pushes and pull requests do not consume hosted LLM
quota.

## What CI runs

The `CI` workflow in [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)
runs for pushes to `main`, `feature/**`, `fix/**`, and `chore/**`, and for pull
requests targeting `main`. These runs install the project dependencies, run
Ruff checks, restore the verified private Chroma/BM25 evaluation indexes, and
run the test suite. They do not call the hosted LLM API.

Fork pull requests do not have repository secrets, so the private index
restore is skipped for them. The workflow still runs lint and tests.

## Run the live gate

After the workflow change is available on the default branch:

1. Open **Actions → CI → Run workflow**.
2. Select the reviewed branch and start the workflow.
3. Check the `ragas-ci-result` artifact after the run.

The manual run restores the pinned Kaggle evaluation index, runs the test suite,
then evaluates all 75 generation rows with `retrieval_top_k=5`. It enforces a
minimum faithfulness mean of `0.75` and requires valid faithfulness scores for
all 75 rows. Missing or invalid scores, including `NaN` and provider or
infrastructure failures, do not pass the gate.

The workflow requires these repository secrets:

- `KAGGLE_API_TOKEN` to restore the private evaluation index. This is also
  needed by automatic same-repository CI runs because the tests use the
  restored index.
- `GROQ_API_KEY` for generation and Ragas judging during a manual gate run.

Do not put API keys, generated answers, or local evaluation checkpoints in
commits or workflow artifacts. The result artifact contains aggregate scores
and row-level evaluation metadata, not generated answers or retrieved text.
The README badge reports the workflow status on `main`; it is not a Ragas-score
badge.

## Run evaluation locally

Check the evaluation dataset without loading models or making network
requests:

```bash
make eval-ragas-dry
```

Run the non-gating local baseline with the configured provider and models:

```bash
LANGFUSE_ENABLED=false python scripts/evaluate_ragas.py \
  --top-k 5 \
  --output eval/ragas_baseline.json
```

To run the same strict threshold and coverage policy as the manual workflow,
configure the same generation and judge settings, then run:

```bash
LANGFUSE_ENABLED=false \
python scripts/evaluate_ragas.py \
  --top-k 5 \
  --fail-under 0.75
```

Local evaluation results can vary by provider and model version. The committed
[`eval/ragas_baseline.json`](../../eval/ragas_baseline.json) is a historical
baseline, not a result for the current commit and not proof that the strict
gate passed.

## Refresh the private index

Use
[`notebooks/paperlens-ci-index-build.ipynb`](../../notebooks/paperlens-ci-index-build.ipynb)
to rebuild the Chroma and BM25 indexes from the pinned private corpus on a
Kaggle GPU. The notebook runs a small CUDA smoke test before the full build,
validates retrieval, and packages the resulting index artifact. Publish the
artifact as a new version of the private Kaggle dataset, then update the
dataset version used by the workflow.

Do not add the private corpus or generated index files to the Git repository.
