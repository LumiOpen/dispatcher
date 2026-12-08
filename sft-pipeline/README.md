# SFT Pipeline

A pipeline for building supervised fine-tuning (SFT) datasets: collect and
generate prompts, cluster and balance them by domain and difficulty, have a
teacher model answer them with reasoning traces, and filter the answers for
quality.

It runs on a single machine for small experiments and scales to multi-node
GPU clusters. Each model call can go to a model loaded in-process with vLLM,
to any OpenAI-compatible API, or to [dispatcher](../README.md) (the batch
inference system in this repository) for large runs.

Every record in the final dataset looks like this:

```json
{
  "id": "sha256:...",
  "prompt": "Solve: x² + 5x + 6 = 0",
  "reasoning": "...",
  "answer": "x = -2 or x = -3",
  "domain": "math",
  "difficulty": "medium",
  "language": "en",
  "source": "gsm8k",
  "teacher_model": "Qwen/Qwen3-8B"
}
```

## Contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [Getting started](#getting-started)
- [Recreating the released dataset](#recreating-the-released-dataset)
- [Choosing how models are called](#choosing-how-models-are-called)
- [The stages](#the-stages)
- [Configuration](#configuration)
- [Running on a cluster](#running-on-a-cluster)
- [Resuming and monitoring](#resuming-and-monitoring)
- [Visualization](#visualization)
- [Tests](#tests)
- [Project layout](#project-layout)
- [License](#license)

## How it works

| # | Stage | What it does | Model calls |
|---|---|---|---|
| 1 | `stage1_collect` | Collects prompts from Hugging Face datasets or local JSONL and removes exact duplicates | — |
| 2 | `stage2_generate` | Generates new prompts from your own text corpora and checks that each can be answered on its own (optional) | generator |
| 2.5 | `decontaminate` | Removes prompts that overlap the evaluation benchmarks you list (optional) | — |
| 3 | `stage3_cluster` | Embeds and clusters prompts and labels domain and difficulty; optionally an LLM annotates each prompt | annotator (optional) |
| 4 | `stage4_sample` | Samples a balanced subset using domain and difficulty quotas | — |
| 5 | `stage5_inference` | The teacher model answers every sampled prompt, with a reasoning trace | teacher |
| 6 | `stage6_filter` | Filters answers: structural and heuristic checks, code execution in Docker, and a sampled LLM judge | judge (optional) |
| — | `export` | Writes the final dataset as sharded JSONL, optionally pushing it to the Hugging Face Hub | — |

Each stage reads the previous stage's output from disk and records its
progress in a DuckDB checkpoint, so an interrupted run resumes where it
stopped.

## Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/LumiOpen/dispatcher.git
cd dispatcher/sft-pipeline
pip install -e .
```

Optional extras:

| Extra | Installs | Needed for |
|---|---|---|
| `gpu` | `torch`, `vllm` | Running the teacher in-process (`inference_mode: vllm_offline`) |
| `code-sandbox` | `e2b-code-interpreter` | The E2B sandbox for the code filter (the default is Docker) |
| `dev` | `pytest`, `ruff`, `mypy` | Running the tests |

```bash
pip install -e ".[gpu,dev]"
```

On AMD GPUs, use ROCm builds of PyTorch and vLLM instead of the default CUDA
wheels. `scripts/setup_env.sh` installs ROCm PyTorch inside a container, and
[`vllm/`](vllm/README.md) runs vLLM from a ROCm container image.

The code filter runs answers in Docker. Pull the image once on each machine
that runs Stage 6:

```bash
docker pull python:3.12-slim
```

To answer model calls with dispatcher, also install dispatcher from the
repository root (`pip install -e ..`) and see
[`examples/backlog_inference`](../examples/backlog_inference/README.md).

## Getting started

Three ready-to-run configs build the same small dataset and differ only in
how the models are called. Stage 1 collects about 750 prompts from GSM8K,
HumanEval and ARC, and Stage 4 samples about 300 of them for the teacher.
Pick the config that matches what you have:

| Config | Teacher (Stage 5) | Annotation (Stage 3) | Judge (Stage 6) | You need |
|---|---|---|---|---|
| [`config/local.yaml`](config/local.yaml) | vLLM in the pipeline process | off (heuristic labels) | off | one GPU with vLLM installed |
| [`config/openai_api.yaml`](config/openai_api.yaml) | OpenAI-compatible API | same API | same API | a running vLLM/SGLang server or a hosted API |
| [`config/dispatcher.yaml`](config/dispatcher.yaml) | dispatcher (file hand-off) | dispatcher | dispatcher | a dispatcher server and GPU workers |

All runs write under `$SFT_DATA_DIR/runs/<run_id>/`:

```bash
export SFT_DATA_DIR=$PWD/data
```

The configs set `global.device: cuda` for the Stage 3 embeddings. Use `rocm`
on AMD GPUs; `cpu` also works for this small run (with a smaller
`stage3_cluster.embedding_batch_size`, such as 16).

### With a local model

```bash
pip install -e ".[gpu]"
sft-pipeline run --config config/local.yaml
```

This loads `Qwen/Qwen3-8B` with vLLM on one GPU. Change
`stage5_inference.model` and `vllm_engine.tensor_parallel_size` for a larger
teacher. Annotation and the LLM judge need a model server, so this config
leaves them off.

### With an OpenAI-compatible API

Start a server, or point the config at a hosted API, then run:

```bash
vllm serve Qwen/Qwen3-8B --port 8000
sft-pipeline run --config config/openai_api.yaml
```

The config sends the teacher, annotation and judge calls to
`http://localhost:8000/v1`. Each role has its own endpoint and model
setting, so a large teacher can be paired with a small annotator and judge.
For a hosted API, set the endpoints and the key, for example
`api_key: "${OPENAI_API_KEY}"` (`${VAR}` is read from the environment).

### With dispatcher

Dispatcher spreads requests over many GPU workers and survives preemption,
which suits runs with millions of prompts. The pipeline writes a stage's
model requests to a file, dispatcher answers them, and the pipeline imports
the answers. `run` stops at each such stage until its answers are imported:

```bash
sft-pipeline run --config config/dispatcher.yaml     # collects and clusters, then stops

# Answer Stage 3's annotation requests
sft-pipeline run-stage stage3_cluster --config config/dispatcher.yaml --dump-requests  ann-req.jsonl
#   ... run dispatcher over ann-req.jsonl with AnnotationTask -> ann-out.jsonl
sft-pipeline run-stage stage3_cluster --config config/dispatcher.yaml --import-responses ann-out.jsonl

sft-pipeline run --config config/dispatcher.yaml     # samples, then stops at Stage 5
# ... the same dump / dispatcher / import loop for stage5_inference (TeacherTask)

sft-pipeline run --config config/dispatcher.yaml     # filters, then stops at the Stage 6 judge
# ... the same loop for stage6_filter (JudgeTask)

sft-pipeline run --config config/dispatcher.yaml     # applies the verdicts and exports
```

A dump contains only the requests that still need an answer, so repeating
the loop retries failures. [docs/handoff.md](docs/handoff.md) explains the
file formats and has ready-made dispatcher server and worker configs.

### What you get

```
$SFT_DATA_DIR/runs/<run_id>/
├── stage1/ stage3/ stage4/ stage5/ stage6/   # per-stage output (sharded JSONL)
├── stage6/filter_report.json                 # pass and reject counts per filter and domain
├── final/                                    # the dataset
└── checkpoints.duckdb                        # progress, for resuming
```

To scale up, remove `max_examples` from Stage 1, add datasets, raise
`stage4_sample.total_prompts`, and grow `stage3_cluster.n_clusters` and
`faiss_nlist` with the data. Set the Stage 4 quotas to match the labels
Stage 3 produces: the heuristic labels are rough, and LLM annotation gives
much better ones.

## Recreating the released dataset

[`config/hero.yaml`](config/hero.yaml) is the full recipe behind the
released dataset of about 5 million examples, with every model call sent to
OpenAI-compatible servers:

| Step | Setting in `hero.yaml` |
|---|---|
| Collect | 45 Hugging Face dataset splits from 35 repositories, about 14.8M prompts after deduplication |
| Decontaminate | 30 benchmarks (MMLU, GSM8K, MATH-500, AIME, GPQA, HumanEval, LiveCodeBench, IFEval, FinBench v2 and more) |
| Cluster and annotate | `bge-m3` embeddings, 100k k-means clusters, annotation by `Qwen/Qwen3-30B-A3B-Thinking-2507` |
| Sample | 7M target with per-domain difficulty quotas (about 6M filled) |
| Teacher | `google/gemma-4-31B-it` with thinking on: temperature 0.8, top_p 0.95, up to 32k tokens |
| Filter | The calibrated structural, heuristic and code filters (no LLM judge) |

You need a Ray cluster (Stages 1 and 3 run distributed) and two model
servers, then:

```bash
export SFT_DATA_DIR=/path/to/large/disk
export ANNOTATOR_API_BASE=http://<annotator-host>:8000/v1   # serves Qwen/Qwen3-30B-A3B-Thinking-2507
export TEACHER_API_BASE=http://<teacher-host>:8000/v1       # serves google/gemma-4-31B-it
export HF_TOKEN=hf_...                                      # gated datasets and benchmarks
sft-pipeline run --config config/hero.yaml
```

The teacher answers about 6M prompts with long reasoning traces, so it needs
many vLLM replicas behind a load balancer (see [`vllm/`](vllm/README.md)), or
dispatcher: set `stage3_cluster.annotation_backend` and
`stage5_inference.inference_mode` to `handoff` and follow
[docs/handoff.md](docs/handoff.md).

Some notes on fidelity:

- **Licensing.** The public release contains 30 sources. `hero.yaml` collects
  from every source the original run used, including four that were later
  removed from the release for licensing reasons. Check each dataset's license
  and remove the ones you may not use.
- **Decontamination.** The release was scrubbed against the benchmark list
  after filtering. `hero.yaml` scrubs before Stage 3 instead, so
  contaminated prompts never take up sampling quota. The counts therefore
  differ slightly.
- **Sampling.** The teacher samples at temperature 0.8, so responses differ
  from the released ones even with identical prompts.

## Choosing how models are called

Each stage that calls a model has its own setting, so you can mix them, for
example a local teacher with a judge behind an API.

| Stage | In-process vLLM | OpenAI-compatible API | Dispatcher (file hand-off) |
|---|---|---|---|
| 2 — prompt generation | — | `generator_endpoint` (always) | — |
| 3 — annotation | — | `annotation_enabled: true` + `annotation_api_base` | `annotation_backend: handoff` |
| 5 — teacher | `inference_mode: vllm_offline` | `inference_mode: openai_api` + `api_base` | `inference_mode: handoff` |
| 6 — LLM judge | — | `llm_judge.backend: http` + `model_endpoint` | `llm_judge.backend: handoff` |

- **In-process vLLM** (`vllm_offline`) runs the teacher inside the pipeline.
  With `n_replicas` above 1, it starts one vLLM engine per Ray actor across a
  Ray cluster.
- **OpenAI-compatible API** works with vLLM, SGLang or hosted endpoints.
  `concurrency` sets how many requests are in flight, and
  `stage5_inference.extra_body` adds server-specific fields to every teacher
  request (for example vLLM's `chat_template_kwargs` to turn on thinking).
- **Dispatcher** is a file hand-off: `run-stage <stage> --dump-requests`
  writes the pending requests, dispatcher answers them, and
  `--import-responses` reads the answers back. Imports are idempotent, and
  failed items stay pending for the next round. The matching dispatcher tasks
  are in
  [`examples/backlog_inference/tasks/sft_pipeline_tasks.py`](../examples/backlog_inference/tasks/sft_pipeline_tasks.py).
  See [docs/handoff.md](docs/handoff.md).

Thinking models put their reasoning trace in the response text. Set
`stage5_inference.delimiters` to the markers your teacher emits (for example
`<think>` / `</think>` for Qwen 3) so that Stage 6 and the export can split
the reasoning from the answer.

## The stages

Every stage can be run on its own with
`sft-pipeline run-stage <stage> --config <file>`, as long as the previous
stage's output exists. `sft-pipeline run` runs all enabled stages in order
and skips the ones already complete.

### Stage 1 — collect prompts

Reads prompts from Hugging Face datasets (`source: hf_dataset`) or local
JSONL files (`source: local_jsonl`), normalizes them and removes exact
duplicates. The `prompt_id` is the SHA-256 of the normalized text.

```yaml
stage1_collect:
  datasets:
    - source: hf_dataset
      hf_repo_id: openai/gsm8k
      hf_config: main
      hf_split: train
      prompt_field: question      # dot notation for nested fields: a.b.c
      domain_hint: math           # optional; otherwise inferred from keywords
      max_examples: 1000          # optional cap
    - source: local_jsonl
      path: /data/my-prompts.jsonl
      prompt_field: instruction
```

If `prompt_field` holds an OpenAI- or ShareGPT-style conversation, the first
user turn is used. The Stage 1 section of
[`config/hero.yaml`](config/hero.yaml) lists 45 public dataset splits with
their fields; set `HF_TOKEN` for gated ones such as `lmsys/lmsys-chat-1m`. With `distributed: true`, each source is collected
as a separate Ray task.

### Stage 2 — generate prompts (optional)

Splits your own corpora (the `corpora:` paths) into chunks and asks a
generator model, over HTTP, to write standalone questions about each chunk.
A grounding check then rejects questions that cannot be answered without the
source text. Generated prompts keep their source evidence.

```yaml
stage2_generate:
  enabled: true
  corpora:
    - source: local
      path: /data/corpora/arxiv/      # a directory or a file of text/JSON/JSONL
      domain_hint: science
  generator_model: Qwen/Qwen2.5-7B-Instruct
  generator_endpoint: http://localhost:8000/v1
  prompts_per_chunk: 4
  grounding_enabled: true
```

### Stage 2.5 — decontaminate (optional)

Removes every prompt that shares a 13-word span with an evaluation benchmark
listed under `decontaminate.evals`, so the dataset does not train on test
questions. Stage 3 then reads the cleaned pool automatically.

```bash
sft-pipeline run-stage decontaminate --config config/hero.yaml
```

[`config/hero.yaml`](config/hero.yaml) lists 30 benchmarks whose datasets,
splits and fields have been checked. Removed prompts and the benchmark each
one matched are kept under
`stage_decontam/removed/`. Details are in
[`sft_pipeline/decontam/README.md`](sft_pipeline/decontam/README.md).

### Stage 3 — cluster and label

Embeds every prompt (`BAAI/bge-m3` by default), builds a FAISS index,
clusters the embeddings (`kmeans`, `hdbscan`, `flash_kmeans`, `faiss_kmeans`
or `torch_kmeans`) and assigns a heuristic domain and difficulty. Embeddings
are cached, so a rerun does not embed again.

Optionally, an LLM annotates each prompt with its domain, difficulty, topics,
language and a one-line summary, which replace the heuristic labels. Run it
over HTTP (`annotation_enabled: true`) or with dispatcher
(`annotation_backend: handoff`). Annotations are checkpointed to
`stage3/annotations.parquet`.

For large pools, embedding can be spread over Ray workers
(`distributed: true`), and annotation can run as a separate CPU-only step
against a model server:

```bash
sft-pipeline annotate --config config/hero.yaml
```

### Stage 4 — sample

Draws `total_prompts` prompts so that the output follows `domain_quotas` and
`difficulty_quotas` (each must sum to 1), spreading the picks across
clusters. Cells with too few prompts are logged as `QUOTA MISS`. Set
`semantic_dedup_enabled: true` to also drop near-duplicates by embedding
similarity (`dedup_cosine_threshold`).

### Stage 5 — teacher inference

Sends every sampled prompt to the teacher and stores the response, the
parsed reasoning and answer, and the teacher model's name. Progress is
checkpointed every `checkpoint_every` responses. See
[Choosing how models are called](#choosing-how-models-are-called) for the
three modes.

### Stage 6 — filter

The filters run cheapest first, and a record that fails one is not checked by
the rest:

1. **Structural**: missing fields, too short or too long, repetition loops.
2. **Heuristic**: low information density, boilerplate refusals.
3. **Code**: for `code` prompts, extracts the Python in the answer and runs it
   in a locked-down Docker container (no network, read-only filesystem,
   memory and process limits).
4. **LLM judge**: scores a random sample (`sample_rate`) of the remaining
   answers and rejects those below `score_threshold`. The sample is seeded,
   so it is the same on every run.

Stage 6 processes whole shards in parallel (`n_workers`, or Ray with
`distributed: true`) and resumes shard by shard. It writes the surviving
records, a decision for every record under `stage6/_decisions/`, and
`filter_report.json`.

The default thresholds were calibrated on 1000 real Stage 5 records per
domain, using an LLM judge as the reference. The original settings wrongly
rejected 32% of good math answers and 61% of good code answers; the
calibrated ones wrongly reject about 0.1%. All four configs use these
thresholds.

### Export

After Stage 6, `run` writes the final schema to `export.final_jsonl_path` as
sharded JSONL. Set `push_to_hub: true` and `hf_repo_id` to also upload it as
a private Hugging Face dataset. To export an existing run again:

```bash
sft-pipeline run-stage export --config <config>
```

## Configuration

A run is described by one YAML file. It is validated when it loads, so
mistakes surface before any compute starts. Fields you leave out take their
defaults from the code (see the commented models in
[`sft_pipeline/config.py`](sft_pipeline/config.py)). Config files are not
merged, so each one is complete on its own.

- `{run_id}` and `{base_path}` can be used inside any path.
- `${VAR}` reads an environment variable, so paths and API keys need not be
  stored in the file.
- Use a new `run_id` after changing inputs; outputs of completed stages are
  not invalidated automatically.

| Config | Purpose |
|---|---|
| [`local.yaml`](config/local.yaml) | Starter run end to end, teacher in-process with vLLM |
| [`openai_api.yaml`](config/openai_api.yaml) | Starter run end to end, all model calls to an OpenAI-compatible API |
| [`dispatcher.yaml`](config/dispatcher.yaml) | Starter run end to end, all model calls answered by dispatcher |
| [`hero.yaml`](config/hero.yaml) | The full recipe for the released ~5M-example dataset, via OpenAI-compatible servers |

Any stage of any config can be run on its own with `run-stage`, so these
files also serve as templates for running a single stage.

## Running on a cluster

- **Ray.** Stages 1, 3 and 6 and decontamination can fan out over a Ray
  cluster (`distributed: true`), and Stage 5 runs `n_replicas` vLLM engines
  as Ray actors. Start Ray on the nodes and set `global.ray_address: auto`.
- **Slurm.** [`scripts/`](scripts) has batch scripts for Stages 1 and 3–6
  (`slurm_stage*.sh`, defaulting to `config/hero.yaml`), written for a Slurm
  cluster with
  Singularity and ROCm. Before submitting, replace `YOUR_PROJECT` in the
  `#SBATCH --account` lines, set `SCRATCH` and `SFT_DATA_DIR`, and submit
  from this directory (logs go to `logs/`).
- **Model servers.** [`vllm/`](vllm/README.md) builds a ROCm vLLM container
  and serves models from it, as one server or as a Slurm job array behind
  nginx, for the API mode.
- **Dispatcher.** For the largest runs, use the hand-off mode with
  dispatcher's preemptible workers ([docs/handoff.md](docs/handoff.md)).

To estimate GPU hours and wall-clock time for a config without running
anything:

```bash
sft-pipeline estimate --config config/hero.yaml
```

## Resuming and monitoring

```bash
sft-pipeline status --config <config>             # which stages are complete
sft-pipeline run --config <config>                # resumes; completed stages are skipped
sft-pipeline run-stage <stage> --config <config>  # one stage
```

Progress is stored in `checkpoints.duckdb` in the run directory. Stage 5
resumes per prompt; Stages 1, 3 and 6 and decontamination resume per shard
or per source. Don't run two pipelines against the same checkpoint file at
the same time.

In hand-off mode, `run` and `run-stage` exit with status 2 while a stage is
waiting for imported answers. The stage is not marked as failed.

## Visualization

A Streamlit app shows the domain, difficulty and language distributions, the
clusters, and the prompts and teacher answers of a run:

```bash
pip install -r viz/requirements.txt
python viz/export.py --run-dir $SFT_DATA_DIR/runs/<run_id> --sample 50000
streamlit run viz/app.py
```

See [`viz/README.md`](viz/README.md).

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests/ -q
```

The unit tests need no GPU and no network. Some integration tests download
small Hugging Face evaluation sets and skip when offline; set
`SFT_SKIP_NETWORK_TESTS=1` to skip them explicitly. GPU-only tests (such as
`flash_kmeans`) skip when no GPU is available. The dispatcher hand-off test
runs when dispatcher can be imported (from this repository, add
`PYTHONPATH=..`).

## Project layout

```
sft-pipeline/
├── config/            # Run configs (see Configuration)
├── docs/              # handoff.md (dispatcher), requirements-and-plan.md (design notes)
├── sft_pipeline/
│   ├── cli.py         # The sft-pipeline command
│   ├── config.py      # Config schema and loader
│   ├── checkpoint.py  # DuckDB progress tracking
│   ├── handoff.py     # File hand-off formats (dispatcher)
│   ├── stages/        # One module per stage
│   ├── clustering/    # Embedding, FAISS, clustering, LLM annotation
│   ├── decontam/      # Benchmark decontamination
│   ├── inference/     # vLLM batch loop, prompt formatting, response parsing
│   ├── filters/       # Stage 6 filters
│   └── export/        # Final dataset writer
├── scripts/           # Slurm and container setup scripts
├── vllm/              # ROCm vLLM container and serving scripts
├── viz/               # Streamlit explorer
└── tests/
```

## License

Apache License 2.0, the same as the rest of this repository. See
[LICENSE](../LICENSE).
