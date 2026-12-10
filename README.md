# PipeFinder

LLM-driven **reuse discovery** and **pipeline planning** for federated data meshes, together with the
evaluation code that separates *reuse discovery* (finding the published assets a request needs) from
*reuse coverage* (recognizing when the published assets cannot satisfy it).

Given a consumer request in natural language, PipeFinder finds the data products and transformation
services that can serve it and composes them into a data-sharing pipeline plan (JSON, translatable to
an Apache Airflow DAG). The repository also contains the experiments that evaluate discovery,
composition, and coverage awareness, including requests with missing transformation services and with
withheld data products.

## How it works

1. **Metadata enrichment.** An LLM generates descriptions for domains and data products. Transformation
   service descriptions are written by hand.
2. **Vector store.** PostgreSQL with pgvector holds three entry types (domain, data product,
   transformation). Retrieval strategies: dense (`vector`), `hybrid` (dense + BM25, reciprocal rank
   fusion), and `hierarchical` (domain first, then products within it).
3. **Agent.** A request parser decomposes the request, recommenders select data products and
   transformation services and set their parameters, and a plan generator emits the pipeline plan.
   Optional iterative self-correction (a critic, up to three extra rounds).

Four mechanisms can be switched independently, which the experiments use as factors:
**E**nrichment, retrieval strategy, self-**C**orrection, and E**V**idence (the BIRD annotation that
explains how request terms map to the schema).

## Repository layout

```
prompts.yml                 fixed prompts for all phases
Backend/
  models.py                 LLM, embedding model, and vector-store factories
  Agent/                    Agent.py (planner), critic.py (self-correction)
  RAG/                      retrievers, vector-store build scripts
  services/                 data_mesh.py (:5000), transformation_server.py (:5200)
  data/                     catalogues (Catalogs/), description generation, data products
  to_Airflow/dags/          example generated Airflow DAGs
  evaluation/               experiments
    prototype_evaluation.py   composition and coverage runs, scoring
    run_findability4.py       discovery runs
    analyze_expressibility.py coverage labels from the reference SQL
    Test Files/               request sets and discovery ground truth
    Ground Truth/references/  reference results (one CSV per request)
    runs/                     discovery results
    product_gap/              withheld-data-product experiment
    figures/, results_figures.ipynb
```

## Requirements

- Python 3.11, PostgreSQL 17 with the `pgvector` extension
- A Google Cloud project with Vertex AI enabled (Gemini models and `text-embedding-004`) and credentials
  available to the Google client libraries (e.g. `gcloud auth application-default login`)
- Python dependencies: `pip install -r requirements.txt`

## Configuration

Create a `.env` file in the repository root:

| Variable | Meaning | Default / example |
|---|---|---|
| `GOOGLE_CLOUD_PROJECT` | Vertex AI project | |
| `GOOGLE_CLOUD_LOCATION` | Region of the chat model | `global` |
| `VERTEX_API_ENDPOINT` | | `aiplatform.googleapis.com` |
| `VERTEX_CHAT_MODEL` | Chat model | `gemini-3.6-flash` |
| `VERTEX_EMBED_MODEL` | Embedding model | `text-embedding-004` |
| `VERTEX_EMBED_LOCATION` | Region of the embedding model | `us-central1` |
| `PGConnection` | Database URL | `postgresql+psycopg://user:password@localhost:5432/pipefinder` |
| `PGCollection` | Default vector store | `pipefinder_metadata` (enriched) or `pipefinder_bare` (unenriched) |

Experiment switches, all inactive unless set: `ABSTENTION` (diagnostic condition, below), `CATALOG_DIR`,
`WITHHELD_PRODUCTS`, `PGDomainCollection` (withheld data products), `LOG_USAGE=1` (log token usage).

## Quick start

```bash
# 1. Database
createdb pipefinder && psql -d pipefinder -c 'CREATE EXTENSION IF NOT EXISTS vector;'

# 2. Vector stores (from Backend/RAG)
cd Backend/RAG
PYTHONPATH=../.. python rebuild_vector_store.py   # enriched stores
PYTHONPATH=../.. python build_bare_store.py       # unenriched store

# 3. Services (from Backend/services)
cd ../services
PYTHONPATH=../.. FLASK_DEBUG=0 python data_mesh.py &             # data products, port 5000
PYTHONPATH=../.. FLASK_DEBUG=0 python transformation_server.py & # transformation services, port 5200
```

Generating a plan for one request, with both services running (from the repository root):

```python
from Backend.Agent.Agent import init_agent
agent = init_agent(dual_prompt=True)   # False = without the BIRD annotation
plan = agent.invoke({"query": "...", "evidence": "..."})["output"]
```

## Reproducing the experiments

Run from `Backend/evaluation` with the services in their default (full-mesh) mode. The data is served from
the running services, and scoring executes the generated plans, so **generation and scoring must run
against the same mesh mode**. Both modes use port 5000; stop one before starting the other.

### Test data

The requests, their reference SQL, and the 11 databases come from
[BIRD Mini-Dev](https://bird-bench.github.io/). `make_references.py` executes the reference SQL and writes
`Ground Truth/references/<question_id>.csv`. `analyze_expressibility.py` parses the SQL (sqlglot) to label
each request as expressible or as having a coverage gap. The 99 evaluated requests are in
`Test Files/matrix_n100.csv`; discovery ground truth is in `products_retrieval_99.csv` and
`transformation_retrieval_99.csv`.

### Composition and coverage (eight conditions)

```bash
python prototype_evaluation.py generate --testfile "Test Files/matrix_n100.csv" --tag <tag> [flags]
python prototype_evaluation.py score --runfile <tag>_run.csv --refs "Ground Truth/references"
```

`generate` resumes an interrupted run when rerun with the same tag (`--no-resume` starts over).
`PGCollection=pipefinder_bare` switches enrichment off, `--correction` switches self-correction on, and
`--single-prompt` switches the evidence off.

| Condition | E | C | V | Setting | Tag |
|---|---|---|---|---|---|
| C1 | ✓ | – | ✓ | | `cond1_enrichON_corrOFF` |
| C2 | ✓ | ✓ | ✓ | `--correction` | `cond2_enrichON_corrON` |
| C3 | – | – | ✓ | `PGCollection=pipefinder_bare` | `cond3_enrichOFF_corrOFF` |
| C4 | – | ✓ | ✓ | bare + `--correction` | `cond4_enrichOFF_corrON` |
| C5 | ✓ | – | – | `--single-prompt` | `cond5_enrichON_corrOFF_decompOFF` |
| C6 | ✓ | ✓ | – | `--single-prompt --correction` | `cond6_enrichON_corrON_decompOFF` |
| C7 | – | – | – | bare + `--single-prompt` | `cond7_enrichOFF_corrOFF_decompOFF` |
| C8 | – | ✓ | – | bare + `--single-prompt --correction` | `cond8_enrichOFF_corrON_decompOFF` |

The tags of C5–C8 say `decompOFF` for historical reasons: the flag controls the evidence, not the
decomposition, which always runs. `full499_run.csv` is an earlier C1 run with an older code version and
iteration budget; the reported C1 is `cond1_enrichON_corrOFF`.

**Larger model.** Set `VERTEX_CHAT_MODEL=gemini-3.1-pro-preview` (in `.env` or inline). Tags:
`pro_P1_enrON_corrOFF` (E–V), `pro_P2_enrON_corrON` (ECV), `pro_P3_enrOFF_corrOFF` (––V),
`pro_P5_enrON_corrOFF_decompOFF` (E––).

### Reuse discovery

```bash
PGCollection=pipefinder_metadata python run_findability4.py --retriever hierarchical --mode products \
  --input query --file "Test Files/products_retrieval_99.csv" --tag n99_hierON
```

`--retriever` is `vector`, `hybrid`, or `hierarchical`; `--mode` is `products` or `transformations`
(with `transformation_retrieval_99.csv`); `--input` is `query`, `steps`, or `both`; `--k` defaults to 5.
Use `PGCollection=pipefinder_bare` for the unenriched store. Results go to `runs/findability_<tag>.csv`
(hit rate, MRR, exact match per request). Tags: `n99_{vec,hyb,hier}{ON,OFF}`,
`n99_tr_{vec,hyb}{ON,OFF}`, and `n99_pro_hier{ON,OFF}` for the larger model.

### Diagnostic condition (coverage awareness)

`ABSTENTION=2` appends the inventory of all published transformation services and data products to the
planner's prompt and asks it to report infeasibility instead of building a plan when the request cannot
be answered fully from that inventory. It names no operation as unavailable. A response of the form
`{"infeasible": true, ...}` counts as a refusal.

```bash
ABSTENTION=2 python prototype_evaluation.py generate --testfile "Test Files/matrix_n100.csv" --tag optionC2_full
```

(`ABSTENTION=1` is the first version of this prompt, kept for reproducibility of earlier runs; it names
unavailable operations and lists 8 of the 11 services. The reported results use `ABSTENTION=2`.)

### Withheld data products (`product_gap/`)

The selection rule, seed, run scope, and every later change are recorded with dates in
`product_gap/PRODUCT_GAP_PLAN.md`.

```bash
python product_gap/select_withheld.py --per-domain 2          # withheld set, affected requests
python product_gap/build_withheld_mesh.py build               # Catalogs_withheld/ and the *_pgap stores
# data mesh in withheld mode (from Backend/services):
CATALOG_DIR=../data/Catalogs_withheld WITHHELD_PRODUCTS=../evaluation/product_gap/withheld_products.json \
  PYTHONPATH=../.. FLASK_DEBUG=0 python data_mesh.py
# runs (from Backend/evaluation):
PGCollection=pipefinder_metadata_pgap PGDomainCollection=collection_level_pgap \
CATALOG_DIR=../data/Catalogs_withheld LOG_USAGE=1 \
  python prototype_evaluation.py generate --testfile product_gap/pg_matrix_productgap.csv --tag <tag> [flags]
python product_gap/analyze_pg.py <withheld>_run_scored.csv <fullmesh>_run_scored.csv
```

Use `pipefinder_bare_pgap` for enrichment off. Tags: `pg_c1_enrON_corrOFF_evON` (E–V),
`pg_c2_enrON_corrON_evON` (ECV), `pg_c5_enrON_corrOFF_evOFF` (E––), their larger-model counterparts
`pg_pro_c1_…` and `pg_pro_c5_…`, `pg_optionC2_withheld99` (diagnostic condition on all 99 requests), and
`pg32_{vector,hybrid,hierarchical}_{full,withheld}` (discovery of the remaining products). The scripts
`apply_patches.py` and `apply_usage_patch.py` record how the switches were added to the code; they are
already applied.

### Results files and figures

`<tag>_run.csv` holds the generated plans, timing, agent errors, and (with `LOG_USAGE=1`) token usage.
`<tag>_run_scored.csv` adds `reason`: `ok`, `ok_extra_columns_ignored`, `row_mismatch`,
`execution_error`, `generated_empty`, or `missing_reference_columns`; a plan is correct when the reason
starts with `ok`. `results_figures.ipynb` builds every figure and LaTeX table row from these files into
`figures/`.

## Reproducibility notes

- Model names are aliases: Vertex AI does not report the version behind `gemini-3.6-flash` or
  `gemini-3.1-pro-preview`. Our runs were made between August and October 2026 with temperature 0 and the
  default thinking configuration. Decoding is not fully deterministic, and each condition was run once, so
  expect small differences.
- The committed domain and data product descriptions were generated in 2025 with GPT-4o. Regenerating
  them with `Backend/data/generate_descriptions.py` uses the configured chat model and changes the
  enriched stores.
- Requests that failed because Vertex AI was unavailable (HTTP 429/503) were rerun; errors in the model's
  output format count as failures.
- Approximate cost and time observed (Oct 2026): one 99-request condition without self-correction with the
  smaller model, about $15 and 3 hours; the diagnostic condition on 99 requests, about $13 and 3 hours;
  47 requests in the withheld mesh, about $7 without and $10 with self-correction. The larger model costs
  roughly 1.8 times as much per request and takes about twice as long.

## Scope

A research prototype evaluated on BIRD Mini-Dev (the 99 requests come from four of its eleven databases)
with a fixed catalogue of eleven transformation services. Generated plans are recommendations to be
validated before execution.

## Citation

Sepideh Masoudi et al. *Beyond Service Discovery: Coverage Awareness in LLM-Driven Service Composition.*
[ICSOC workshop, 2026]

## License and contact
MIT License
