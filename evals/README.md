# RAG evaluation

The golden set in `golden.json` contains 15 fixed questions based on `data/public_profile.md`:
12 answerable questions and 3 deliberate no-answer questions. The set is a starter benchmark,
not a claim that the whole knowledge base is comprehensively tested.

## Run

1. Install the project and development dependencies.
2. Configure `OPENAI_API_KEY` and, if needed, `OPENAI_BASE_URL` and `LLM_MODEL`.
3. Run:

```bash
python -m evals.run
```

The runner indexes the configured data directory using the existing pipeline, runs each question
through that same pipeline, and asks an LLM judge to score correctness (0–2), groundedness (0–2),
and citation quality (0–1). Set `EVAL_JUDGE_MODEL` to select a separate judge model; otherwise
the configured generation model is reused.

The report is written to `evals/reports/latest.json`. It includes individual responses, retrieved
source names, scores, rationales, and averages. Reports are local artifacts and are not committed.

## Baseline

The first run is an observed baseline, not an assumed target. Review the report manually before
saving it:

```bash
python -m evals.run --save-baseline
```

This creates `evals/baseline.json`. Later runs compare their averages with that baseline.
Do not overwrite the baseline merely to make a failing change pass.

## Judge calibration

Before relying on the judge, manually score at least five representative cases and compare your
scores with the judge. If it does not agree on at least four of five cases, revise the rubric or
judge model and repeat calibration. LLM judge scores are estimates, not ground truth.

## Limitations

- This starter set covers only the professional profile source. Add domain-specific questions
  from the actual engineering and technical documents before treating it as a general RAG benchmark.
- The evaluation uses the configured generation model for judging by default; use a separate
  `EVAL_JUDGE_MODEL` where possible to reduce self-evaluation bias.
- The baseline is not committed until a real evaluation run has been reviewed.
