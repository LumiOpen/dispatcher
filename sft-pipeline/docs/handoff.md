# Running model calls on dispatcher (file hand-off)

For large runs, the stages that call a model can hand their requests to an
external batch system instead of calling an OpenAI-compatible server
themselves. The pipeline writes the pending requests to a JSONL file,
[dispatcher](../../README.md) answers them across as many GPU workers as you
have, and the pipeline reads the answers back.

| Stage | What is handed off | How to enable | Dispatcher task |
|---|---|---|---|
| `stage3_cluster` | Prompt annotation (domain, difficulty, topics, language, summary) | `annotation_backend: handoff` (the flags also work without it) | `AnnotationTask` |
| `stage5_inference` | Teacher responses | `inference_mode: handoff` (the flags also work in other modes) | `TeacherTask` |
| `stage6_filter` | Sampled LLM-judge verdicts | `llm_judge.backend: handoff` | `JudgeTask` |

Stage 2 (prompt generation + grounding) makes several dependent calls per
chunk and still uses its HTTP endpoint.

The existing `vllm_offline` and `openai_api` paths are unchanged.

## A full run

[`config/dispatcher.yaml`](../config/dispatcher.yaml) runs the whole pipeline
with all three stages handed off. `run` stops at each of them; you answer
the requests with dispatcher and then run it again:

```bash
sft-pipeline run --config config/dispatcher.yaml   # Stage 1 + clustering, stops at Stage 3
# Stage 3: dump/import loop with AnnotationTask (below), then
sft-pipeline run --config config/dispatcher.yaml   # Stage 4, stops at Stage 5
# Stage 5: dump/import loop with TeacherTask, then
sft-pipeline run --config config/dispatcher.yaml   # filters, stops at the Stage 6 judge
# Stage 6: dump/import loop with JudgeTask, then
sft-pipeline run --config config/dispatcher.yaml   # applies verdicts, exports the dataset
```

The pipeline does not start dispatcher itself. Each pause is one or more
rounds of the loop below.

## The loop

```bash
# 1. Export what still needs an answer
sft-pipeline run-stage <stage> --config cfg.yaml --dump-requests  /data/handoff/<stage>-req-1.jsonl

# 2. Answer it with dispatcher (see below) → /data/handoff/<stage>-out-1.jsonl

# 3. Import the answers
sft-pipeline run-stage <stage> --config cfg.yaml --import-responses /data/handoff/<stage>-out-1.jsonl
```

A dump only contains items that have no answer yet, and an import skips
items that already have one. Failed items (dispatcher `__ERROR__` lines,
tombstones, empty or invalid answers) stay pending, so repeating the loop
retries only what is left. The import logs how many items are still pending;
when none are, the stage is marked complete and `sft-pipeline run` continues
past it. `--import-responses` also accepts a directory of `*.jsonl` files.

While a stage is waiting for answers, `run` and `run-stage` print what to do
next and exit with status 2. The stage is not marked failed.

`--dump-annotations` / `--import-annotations` are kept as aliases for
`stage3_cluster`.

## File formats

Request (one line per item; what dispatcher's tasks read):

```json
{"prompt_id": "sha256:...", "messages": [{"role": "user", "content": "..."}]}
```

Response (what the pipeline reads; other fields are ignored):

```json
{"prompt_id": "sha256:...", "response": "model text", "finish_reason": "stop"}
```

`finish_reason` is optional but recommended. Stage 6 rejects responses with
`finish_reason: length` as truncated, and an imported judge verdict that was
truncated stays pending. A separately returned reasoning trace
(`reasoning_content` or `reasoning`) is kept when present.

These dispatcher failure lines are recognised. The `prompt_id` is recovered
from them, and the item stays pending:

```json
{"__ERROR__": {"error": "...", "message": "...", "task_data": {"prompt_id": "...", ...}}}
{"__ERROR__": {"error": "max_retries_exceeded", "original_content": "{\"prompt_id\": ...}"}}
```

Any batch system that writes this response format works. Nothing in the
pipeline depends on dispatcher itself.

## Stage-specific behaviour

**Stage 5 — teacher.** With `inference_mode: handoff`, `run-stage
stage5_inference` (and `run`) stops with a message while prompts are
pending. Imported records carry the Stage 4 metadata, `response`,
`finish_reason`, and `teacher_model` (from `stage5_inference.model`; make it
match the model your workers serve). Output shards and DuckDB checkpoints
are the same as the other modes, so Stage 6 needs no changes.

Some prompts can never be answered, for example ones longer than the
model's context (vLLM rejects them, and the dispatcher task writes an
`__ERROR__` line). To give up on them, import with `--skip-failed`. The
failures in that file are marked skipped: they get no response, are not
exported again, and no longer block completion. Check the import log's
failure counts first. A transient failure, such as a crashed worker, should be
retried instead.

**Stage 3 — annotation.** With `annotation_backend: handoff`, Stage 3
embeds and clusters, writes its shards with heuristic labels, and then stops
until every prompt has an imported annotation, so Stage 4 never samples on
heuristic labels. Running it again while it waits does not re-cluster.
Each import merges into `{stage3}/annotations.parquet` and rewrites the
Stage 3 shards; the stage completes when nothing is left to annotate. The
next dump exports only the prompts that are still unannotated. To
re-annotate everything, delete `annotations.parquet`.

Without `annotation_backend: handoff`, the flags still work after a
clustering run with `annotation_enabled: false`, but the stage is already
complete: prompts without an imported annotation keep their heuristic labels
(or are annotated over HTTP if `annotation_enabled: true`).

**Stage 6 — judge.** With `llm_judge.backend: handoff`, the normal filter pass
runs and samples records for judging exactly as the HTTP judge would (same
seed, same records). Instead of calling a model, it marks them
`judge.status: pending` and stops before completing the stage. After the
dump/import loop, once every pending record has a verdict, rejected records
are removed and decisions, shard stats and `filter_report.json` are updated
before the stage completes. Verdicts are stored in
`{stage6}/_state/judge_verdicts.jsonl`, and applying them can be re-run after
a crash. With `on_error: raise` (default), a failed or unparseable verdict
stays pending. With `on_error: pass`, it is recorded as an `error` verdict and
the record is kept, which matches the HTTP judge.

## Running dispatcher

The tasks live in
[`examples/backlog_inference/tasks/sft_pipeline_tasks.py`](../../examples/backlog_inference/tasks/sft_pipeline_tasks.py).
Each one sends the request's `messages` and writes back only `prompt_id`,
`response` and `finish_reason`. Generation parameters are in each task's
`GEN_PARAMS`; the defaults match this pipeline's config defaults (the teacher
enables thinking and keeps special tokens). Edit them to match your model.

Use the launchers in [`examples/backlog_inference`](../../examples/backlog_inference/README.md).
A server config:

```bash
# configs/dispatcher-server-sft-teacher.conf
INPUT_FILE=/data/handoff/stage5-req-1.jsonl
OUTPUT_FILE=/data/handoff/stage5-out-1.jsonl
SESSION_NAME=dispatcher-server-sft-teacher
DISPATCHER_PORT=9999
WORK_TIMEOUT=5400        # long thinking generations; ~600 for annotation/judge
MAX_RETRIES=3
```

A worker config:

```bash
# configs/dispatcher-worker-sft-teacher.conf
SERVER_ADDRESS_FILE=.dispatcher-server-sft-teacher
TASK=tasks.sft_pipeline_tasks.TeacherTask      # or AnnotationTask / JudgeTask
MODEL=/path/to/teacher-model
GPUS_PER_TASK=4
MAX_MODEL_LEN=65536
REQUEST_TIMEOUT=5000
WORKERS=128
```

Then, from `examples/backlog_inference/`:

```bash
./start_dispatcher_server.sh configs/dispatcher-server-sft-teacher.conf
sbatch jobs/launch_dispatcher_worker.sh configs/dispatcher-worker-sft-teacher.conf
sbatch --qos=backlog --requeue --array=0-15 \
       jobs/launch_dispatcher_worker.sh configs/dispatcher-worker-sft-teacher.conf
```

The server exits when every line has an output. Import `OUTPUT_FILE`, then dump
again; if anything is still pending, start a new server on the new request
file with a new output file.
