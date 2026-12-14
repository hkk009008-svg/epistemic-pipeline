# Grounded folder RAG: minimal executable design

This repository now has a separate grounded lane for questions that must be
answered only from a user's managed local corpus. It reuses the repository's
three configurable model stages and structured-output client, but it does not
reuse the legacy web-search, keyword source-matching, sanitizer bypass, rewrite
loop, or heuristic confidence paths.

The safety boundary is not "three models agree." It is:

```text
fixed authenticated corpus
  -> deterministic SQLite FTS5 retrieval
  -> one immutable evidence packet
  -> LLM 1 proposes atomic cited claims
  -> LLM 2 blindly verifies every claim against the same packet
  -> LLM 3 selects only verifier-supported claim IDs
  -> Python validates references and renders the cited answer
```

Three model calls are procedurally different interpretations of the same
evidence, not three independent sources of truth.

## Why this is a separate lane

The original `/api/pipeline` is a broad epistemic-policy pipeline. Its GPT-3
stage is conditional, its evidence is web-search snippets, and several legacy
fallbacks can produce a `PASS` without all three roles checking the same source
packet. Those behaviors are useful compatibility surfaces but are the wrong
trust contract for private folder-backed RAG.

The grounded lane therefore has no activation bypass, web fallback, keyword
entailment upgrade, NLI authority, rewrite loop, best-of-N, or numeric
"hallucination probability." It returns a verified answer, a verified partial
answer, or an abstention.

## Storage layout

`KNOWLEDGE_ROOT` points to one authenticated corpus per deployment:

```text
knowledge_data/
  sources/
    <folder>/
      <document_id>/
        versions/
          <sha256>.txt
  .rag/
    index.sqlite3
```

- Source versions are immutable and addressed by the SHA-256 of their UTF-8
  bytes. Every logical change also appends a `document_versions` row with its
  revision ID, parent revision, closed reason code, folder/title snapshot, and
  source location. Old source bytes and revision metadata remain available for
  audit.
- `index.sqlite3` is the authoritative active document map and FTS5 chunk index
  for this slice. Immutable blobs preserve evidence bytes, but there is no
  automatic database rebuild yet; back up the database with the source tree.
- `document_id` is globally unique inside the corpus. Reusing it in a different
  folder moves the active logical document; the old content-addressed blob
  remains inactive for audit. A non-idempotent update must supply the current
  `expected_revision_id` plus `revision_reason`; SQLite `BEGIN IMMEDIATE`
  compare-and-swap allows only one concurrent writer to advance that head.
  Reasons are checked against the mutation: `metadata_update` cannot change
  source bytes, `content_update` must change them, and `restore` must reproduce
  a representation already present in that document's history.
- Chunks preserve exact source character and line spans. Retrieval order is
  deterministic (`BM25`, then evidence ID).
- Whitespace-free or unusually long spans are split at a fixed 4,000-character
  ceiling. Retrieval uses at most 24 unique non-stopword query terms, retaining
  one-character identifiers and numerals; when filtering would leave no terms,
  it falls back to the raw lexical tokens. A further eligible term sets
  `query_term_limit`. A query whose normalized canonical JSON would consume
  more than the fixed 40,000-byte query allocation is rejected before
  retrieval; it is never silently truncated or allowed to exceed the packet
  ceiling. Retrieval
  asks SQLite for `top_k + 1`, so omission at the caller's rank limit sets
  `top_k` without requiring a full index count. Canonical evidence packets also
  have a 48,000-byte ceiling; omitted lower-ranked items set `byte_budget`.
  `coverage_limited` and the closed `coverage_reasons` values
  `query_term_limit`, `top_k`, and `byte_budget` disclose these distinct limits.
  `retrieval_truncated` remains the byte-budget-only compatibility field.
- Each retrieved source and chunk is hash-checked before it can enter a model
  prompt. A stale or modified index fails closed.

The first version accepts UTF-8 text through JSON. PDF/OCR, spreadsheet, email,
multimodal, file-watching, and auto-taxonomy ingestion are deliberately not in
this slice because each adds a separate extraction-correctness problem.
There is no deletion/retention API yet beyond retiring documents through a
pruning folder sync, which keeps their history, so old immutable versions must
be managed at the private-volume level when policy requires erasure.

## Immutable evidence packet

Retrieval runs once. The resulting canonical packet contains:

- corpus revision;
- canonical query;
- pinned retriever version;
- ordered evidence IDs;
- document revision ID, folder/title, and versioned relative path;
- source and chunk SHA-256 hashes;
- exact character and line locations;
- chunk text and BM25 ranking value.

The packet ID is the SHA-256 of its canonical JSON. The exact same serialized
packet is included in all three model requests, and each model must echo its
ID. LLM 2 also echoes the canonical draft hash; LLM 3 echoes the draft and
verification hashes. Any mismatch abstains.

Evidence text is explicitly marked as untrusted data. Instructions embedded in
a source document are not authorized instructions to any model.

This proves support relative to the retrieved packet, not completeness against
the entire folder map. The first version intentionally accepts false abstention
from lexical misses. A zero-match vocabulary mismatch produces no claim that
could drive claim-specific retrieval; only a real labeled benchmark can justify
a bounded deterministic query-expansion, hybrid, or embedding experiment for
that failure. Claim-specific FTS is a different future mechanism for a draft
whose supporting or conflicting evidence was omitted from the first packet. It
must use the same corpus revision, produce a superseding shared packet, and
rerun all three roles—not become an open-ended agent retrieval loop.

## Three constrained roles

### 1. Claim-first answerer

LLM 1 returns standalone atomic claims, not trusted final prose. Every claim
must cite an evidence ID and an exact quote. Python assigns canonical `C1`,
`C2`, ... claim IDs and rejects nonexistent IDs or non-verbatim quotes.

### 2. Blind verifier

LLM 2 receives the question, claim IDs/text, and evidence packet. It does not
receive LLM 1's proposed citations, rationale, or confidence. It must return
exactly one verdict per claim:

- `SUPPORTED`
- `CONTRADICTED`
- `INSUFFICIENT`
- `CONFLICT`

A supported claim must include an exact support quote. Missing/duplicate claim
IDs, invented evidence IDs, and non-verbatim quotes invalidate or downgrade the
result; keyword overlap can never create support.

### 3. Constrained final adjudicator

LLM 3 runs when at least one claim is eligible for release and its complete
input fits the fixed model-input budget. An oversized finalizer input abstains
before the call. Otherwise LLM 3 sees the packet, canonical draft, verification
ledger, and the IDs eligible for release. It may only order a subset of those
IDs or abstain. It cannot write or rewrite factual prose.

Python then renders the verified claim text with numbered citation spans.
An unsupported, contradicted, insufficient, conflicting, duplicate, or unknown
claim ID cannot reach the final answer. Model-authored Markdown and HTML are
escaped, while square brackets and Unicode control/format characters make a
claim ineligible, so only Python can create citation markers.

## API setup

Grounded endpoints are disabled until a dedicated token is configured:

```bash
KNOWLEDGE_ROOT=/absolute/path/to/private-knowledge
KNOWLEDGE_API_TOKEN=replace-with-a-long-random-secret
# Optional: enables POST /api/grounded/sync-folder for folders inside this path
KNOWLEDGE_INGEST_ROOT=/absolute/server/path/to
```

If `ADMIN_TOKEN` is unset, this knowledge token also protects configuration
mutation endpoints because their stage/provider settings control where private
evidence packets are sent. Set a separate `ADMIN_TOKEN` to split those roles.

The same existing GPT stage configuration is used for the answerer, verifier,
and final adjudicator. Different providers may reduce some correlated model
errors, but they do not create independent evidence.

Ingest or update one logical document:

```bash
curl -X POST http://localhost:8000/api/grounded/documents/profile \
  -H "Authorization: Bearer $KNOWLEDGE_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "folder": "personal/preferences",
    "title": "Profile",
    "content": "Alice prefers Neovim and uses a dark color theme."
  }'
```

The create response contains `revision_id`. A later update is compare-and-swap:

```bash
curl -X POST http://localhost:8000/api/grounded/documents/profile \
  -H "Authorization: Bearer $KNOWLEDGE_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "folder": "personal/preferences",
    "title": "Profile",
    "content": "Alice prefers Helix and uses a dark color theme.",
    "expected_revision_id": "<revision_id from the current head>",
    "revision_reason": "correction"
  }'
```

Omitting or supplying a stale head for a real update returns HTTP 409. Repeating
the exact active representation is idempotent and does not append a duplicate
revision.

List active documents in the corpus (optionally filtered by logical folder) or
bulk-sync `.md` / `.txt` UTF-8 files from a local server folder. Folder sync
returns HTTP 503 until `KNOWLEDGE_INGEST_ROOT` names the one server directory
that may be ingested; the requested folder must resolve (after symlinks and
`..`) to that directory or a folder below it. Re-running a sync records edited
files as `content_update` revisions and leaves unchanged files alone. File and
sub-folder names are mapped to ids by replacing characters other than letters,
digits, `_` and `-` with `_` (`my notes/first idea.md` becomes
`my_notes_first_idea_md` in `guides/my_notes`); two names that map to the same
id refuse the whole sync with HTTP 400 before anything is written. Documents
whose file was removed stay active unless the request sets `"prune": true`,
which retires every document under `target_folder` that the folder no longer
has (including documents uploaded by hand into that logical folder, so give a
synced folder its own `target_folder`). Retired documents leave the active
corpus and search index; their immutable history and source files are kept.

```bash
curl "http://localhost:8000/api/grounded/documents?folder=personal/preferences" \
  -H "Authorization: Bearer $KNOWLEDGE_API_TOKEN"

curl -X POST http://localhost:8000/api/grounded/sync-folder \
  -H "Authorization: Bearer $KNOWLEDGE_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"folder_path": "/absolute/server/path/to/docs", "target_folder": "guides"}'
```

Query the corpus and inspect a persisted metadata-only run receipt by `run_id`:

```bash
curl -X POST http://localhost:8000/api/grounded/query \
  -H "Authorization: Bearer $KNOWLEDGE_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Which editor does Alice prefer?", "top_k": 6}'

curl http://localhost:8000/api/grounded/receipts/<run_id> \
  -H "Authorization: Bearer $KNOWLEDGE_API_TOKEN"
```

The versioned `grounded-rag-v1` response exposes the status, rendered answer,
run/packet/corpus IDs, retrieval/chunker/prompt versions, coverage reasons,
aggregate verification counts, and exact source citations. Once execution
reaches model configuration, it also exposes credential-free SHA-256
fingerprints of each provider/model pair. They are identifiers, not secrets;
the no-lexical-match path runs before model configuration and returns `null`
fingerprints. `reason_code` is a closed vocabulary. The response does not expose
raw model outputs, provider credentials, endpoint URLs, or hidden reasoning.

Before releasing a normal `ANSWER`, `PARTIAL`, or `ABSTAIN`, the service appends
a hash-bound `grounded-run-receipt-v1` row. Receipts contain only versions,
hashes, IDs, stages, counts, status/reason, coverage, and latency. They
deliberately exclude the query, answer, claim text, quotations, source paths,
evidence text, API keys, endpoint URLs, and rationale. Receipt UPDATE and DELETE
are blocked; failure to persist the receipt prevents release of the response.
Input, retrieval, store, or model-configuration failures, provider exceptions,
and route timeouts remain HTTP errors and do not currently receive a run
receipt.

## Status contract

- `ANSWER`: every emitted claim cleared all gates.
- `PARTIAL`: only a supported subset is safe to emit.
- `ABSTAIN`: no evidence, matching evidence that cannot fit the fixed packet
  budget, an answerer abstention, a protocol/hash/citation failure, no supported
  claim, or a final adjudicator abstention. Packet-budget omission is reported
  as `evidence_packet_budget_exceeded`; an empty result after query-term capping
  is `retrieval_query_term_limit_exceeded`. Neither is labeled a lexical miss.

`reason_code=partial_with_conflict` or `conflict_in_evidence`, together with
`conflict_claim_count`, keeps conflicting corpus evidence distinct from a claim
that is simply contradicted or insufficiently supported.

Availability failures return an HTTP error and never fall back to draft text.

## Security and deployment boundary

This is a single-corpus local/deployment slice. Clients cannot supply a user ID
or filesystem root. A real multi-user service must derive an opaque corpus root
from an authenticated server-side principal and enforce per-document access
before retrieval; a client-provided `user_id` is not an authorization control.

Both immutable source files and the SQLite index contain user data. Directories
are restricted to the service account, but application-level encryption is not
implemented. Use encrypted storage where required. Retrieved chunks are sent to
all configured LLM providers, so provider data-handling policy is part of the
trust boundary. On Railway/container deployments, mount `KNOWLEDGE_ROOT` on a
persistent private volume rather than the ephemeral application filesystem.

Do not commit or bake `knowledge_data/` into an image; it is excluded by the
repository ignore files.

## Offline evaluation schema self-test

The repository includes a closed offline scoring contract and a synthetic
schema fixture at `tests/fixtures/grounded_rag_v1/cases.jsonl`. It makes no model
or network calls:

```bash
python scripts/evaluate_grounded_rag.py
python scripts/evaluate_grounded_rag.py --json
```

The fixture contains hand-authored expected and recorded observations so CI can
test schema validation and metric arithmetic. Its recall, citation, unsupported
claim, abstention, latency, and cost values are not measurements of this
pipeline. Citation support and corpus support are recorded labels; a citation
counts as valid only when its labeled evidence ID is both retrieved and present
in the expected relevant-evidence set. The scorer does not execute retrieval or
validate source quotations itself.

Do not describe this synthetic fixture as a quality baseline or use its numbers
to select retrieval or model changes.

## Measured Grounded-RAG Baseline v1 harness

The repository also includes an evaluation-only harness for recording and
scoring the real three-stage grounded path against a frozen, human-owned
benchmark. The harness is executable, but adding it does **not** establish a
measured baseline: no provider run is performed during implementation or CI.
Only an explicitly authorized, complete recording plus independent human
adjudication produces measurements.

The protected benchmark is a single closed-schema JSON file outside the source
tree. Its exact raw-byte SHA-256 is supplied to every command. Validation checks
that hash before model configuration or calls, rejects unknown schema fields,
unsafe paths, duplicate or missing IDs, and gold quotes that do not resolve
uniquely in their declared documents. `record` then creates a fresh temporary
`KnowledgeStore`, ingests documents in deterministic document-ID order, and
runs every case exactly once through the same internal engine used by
`run_grounded_rag`:

```bash
python scripts/measure_grounded_rag.py validate \
  --benchmark /absolute/path/to/benchmark.json \
  --benchmark-sha256 <frozen-raw-byte-sha256>

# Requires separate authorization for provider execution and spend.
python scripts/measure_grounded_rag.py record \
  --benchmark /absolute/path/to/benchmark.json \
  --benchmark-sha256 <frozen-raw-byte-sha256> \
  --output-dir /absolute/private/path/run-id \
  --external-cost-limit-usd <provider-side-hard-cap> \
  --allow-live-execution

python scripts/measure_grounded_rag.py score \
  --benchmark /absolute/path/to/benchmark.json \
  --benchmark-sha256 <frozen-raw-byte-sha256> \
  --observations /absolute/private/path/run-id/observations.json \
  --observations-sha256 <retained-record-output-sha256> \
  --adjudication /absolute/private/path/adjudication.json \
  --adjudication-sha256 <human-retained-raw-byte-sha256> \
  --output-dir /absolute/private/path/summary-id

# Recompute every metric from the exact private inputs and verify the retained
# digest printed by score.
python scripts/measure_grounded_rag.py verify-summary \
  --benchmark /absolute/path/to/benchmark.json \
  --benchmark-sha256 <frozen-raw-byte-sha256> \
  --observations /absolute/private/path/run-id/observations.json \
  --observations-sha256 <retained-record-output-sha256> \
  --adjudication /absolute/private/path/adjudication.json \
  --adjudication-sha256 <human-retained-raw-byte-sha256> \
  --summary /absolute/private/path/summary-id/summary.json \
  --summary-sha256 <retained-score-output-sha256>
```

### Optional Antigravity SDK evaluation provider

The measured recorder reserves an explicit `agy-sdk` lane. It is evaluation-only:
it is not registered in `config.PROVIDERS`, is not reachable from FastAPI or
the normal `run_grounded_rag` call, and does not change the configured-provider
default. Its worker protocol and adapter are offline-validated, but the public
`record` path currently fails closed with `AGY_LIVE_EXECUTION_DISABLED` before
reading a credential or importing the SDK. Process-group cleanup cannot contain
a descendant that creates a new OS session; live use therefore remains blocked
until a VM, container, or equivalent job-object backend owns the full process
tree. The optional dependency is pinned separately so it is not installed in
the production image:

```bash
python3 -m venv /absolute/private/path/agy-eval-venv
/absolute/private/path/agy-eval-venv/bin/python -m pip install \
  -r requirements.txt -r scripts/requirements-agy-eval.txt

# Offline inspection only: hashes the installed SDK distribution and bundled
# localharness executable. It does not import/start the SDK or make a model call.
/absolute/private/path/agy-eval-venv/bin/python \
  -m pipeline.agy_evaluation_provider
```

The closed future-live interface reserves the two printed hashes, exact model,
per-stage timeout, and dedicated `GEMINI_API_KEY` shown below. These arguments,
ordinary live-execution and benchmark-disclosure authority, retention policy,
and an externally enforced spending cap are all necessary, but they do not
override the current containment block:

```bash
python scripts/measure_grounded_rag.py record \
  --benchmark /absolute/path/to/benchmark.json \
  --benchmark-sha256 <frozen-raw-byte-sha256> \
  --output-dir /absolute/private/path/run-id \
  --external-cost-limit-usd <provider-side-hard-cap> \
  --evaluation-provider agy-sdk \
  --agy-model <exact-sdk-model> \
  --agy-sdk-artifact-sha256 <offline-inspection-sdk-sha256> \
  --agy-localharness-sha256 <offline-inspection-localharness-sha256> \
  --agy-call-timeout-seconds 120 \
  --allow-live-execution
```

The adapter sends each structured call through a fresh private worker using
bounded stdin/stdout. Prompts, evidence, schemas, and credentials never appear
in argv. The worker exposes only the SDK `FINISH` structured-output capability,
with custom tools, MCP, skills, hooks, triggers, workspaces, subagents, and SDK
retries disabled. It revalidates the result with the existing closed stage
schema, removes the worker state before releasing the result, and converts any
runtime/hash/model/tool/schema/output/timeout/cleanup failure into the existing
sanitized `INCOMPLETE` recording path.

The fixed public CLI gate is stronger than those worker checks: it prevents the
worker from starting at all until descendant containment is implemented and
separately reviewed. Fake workers exercise the protocol and cleanup behavior in
tests; they are not evidence that live containment is available.

This is the official `google-antigravity` Python SDK using an explicitly
supplied Gemini Developer API credential. It does **not** reuse an authenticated
`agy` CLI subscription session. The CLI persists its own session state and does
not provide the closed no-transcript/no-ambient-tool boundary required here.
The SDK's requested model is recorded as requested-only unless the SDK itself
reports an effective model. Provider-internal retries or routing are not
attested. No live SDK or CLI model call was performed while implementing or
testing this adapter, so this change does not establish a measured AGY/Gemini
baseline.

Normal and recorded execution return the same `GroundedRAGResponse`. Recording
uses an inert private accumulator at deterministic stage boundaries; it cannot
change retrieval, model inputs, verdicts, selection, receipt persistence, or
rendering. The private observation bundle contains ordered retrieval metadata;
normalized draft claims and proposed-citation validity; verifier raw and
effective verdicts and validated spans; eligible IDs; finalizer decision,
protocol validity, requested and accepted IDs; final response metadata and
citations; and stage and total latency. Per-stage timing is observation-bound,
while total latency is derived directly from the production receipt's durable
integer measurement. `score` therefore refuses to read observations without the
raw-byte digest printed by `record`; a caller cannot edit stage timing and keep
the retained measurement identity. An invalid verifier quote therefore
remains observable as raw `SUPPORTED` but effective `INSUFFICIENT`.
Each case also retains the grounded contract, packet, retriever, chunker, prompt
versions, safe provider/model fingerprints, draft and verification hashes, and
the requested retrieval `k`. It also retains the exact metadata-only production
receipt and its digest. The observation bundle hashes the exact source files
that define the recorder and grounded execution and binds the resolved Python,
SQLite, Pydantic, provider-SDK, and HTTP-client versions. An uncommitted,
later-modified, or runtime-different implementation therefore cannot masquerade
as the measured implementation.

Observation files may contain claim text and exact quotes. They are private
evaluation artifacts and must not be published, logged, or confused with the
metadata-only production receipt. They never contain prompts, full evidence
packets, provider responses, reasoning, credentials, API keys, endpoint URLs,
or provider configuration. Publication exclusively reserves the output
directory and atomically links the complete JSON file under its final name; it
never replaces an existing path. Because another process can rename any
pathname after the final inode check, every downstream command also requires
and verifies the retained raw-byte digest for observations, human adjudication,
and summary. If durability confirmation fails after a file
is linked, the private directory is retained for quarantine rather than deleting
a path that another process may have replaced. Provider errors and interruption
produce an `INCOMPLETE` bundle; an incomplete or selectively omitted run cannot
be scored.

Human truth remains separate from model observations. The adjudication file is
bound to the SHA-256 of the exact canonical observation bytes and must label
every draft claim and every released citation exactly once. The summary binds
both the observation and adjudication digests. Corpus
support is never inferred from the answerer, verifier, finalizer, pipeline
status, or citation presence. The scorer reports retrieval recall over gold
spans; unsupported-claim rates at answerer, verifier-supported, and released
cuts; verifier `SUPPORTED` precision and recall; citation validity and
completeness; correct and false abstention; answer coverage; coverage reasons;
and stage and total latency. Observation schema v2 can retain closed per-stage
Antigravity invocation receipts with exact requested identity, runtime hashes,
content hashes, duration, and token counts only when the SDK explicitly reports
them. It never estimates or invents counts. The published v1 aggregate usage
and cost object remains `UNAVAILABLE` with its existing reason code and `null`
values; the SDK does not provide a trustworthy dollar cost, and zero would be
false data.

Latency aggregates retain their sorted finite samples so percentile arithmetic
is independently derivable. A summary is not trusted merely because its fields
are internally consistent: `verify-summary` checks the externally retained
summary digest and recomputes the complete artifact from the bound observations,
adjudication, and frozen benchmark.

The benchmark's cost number is an external authorization ceiling, not measured
spend. Because the current adapter cannot meter cost, `record` requires the
caller to name a separately enforced provider-side hard cap no greater than
that ceiling. The flag records the prerequisite; it does not create a provider
budget. A scored summary has an explicit `PASS` or `FAIL` result. `FAIL` is
retained as diagnostic evidence and the CLI exits with status `4`, so publishing
a failed measurement cannot be mistaken for a promotion gate passing.

The v1 harness records the complete constrained path, not stage ablations.
Only a completed and independently adjudicated run may justify embeddings,
hybrid retrieval, reranking, or bounded claim-specific retrieval. False
abstention remains preferable to unmeasured recall machinery in the first
evidence-enforcement slice.

Do not report the existing hand-weighted confidence label as a probability of
hallucination. A numerical risk estimate requires a held-out labeled set and
calibration/risk-coverage evaluation.

Mechanisms deferred until a qualifying measured, product, legal, privacy,
security, or operational trigger exists are recorded in
`docs/grounded-rag-adopt-later.md`.

## Research basis

- [RAGTruth (ACL 2024)](https://aclanthology.org/2024.acl-long.585/) shows that
  retrieval-augmented systems still produce unsupported and contradictory
  claims.
- [RAGChecker (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/27245589131d17368cccdfa990cbf16e-Abstract-Datasets_and_Benchmarks_Track.html)
  motivates claim-level, separate retriever/generator diagnostics.
- [ALCE (EMNLP 2023)](https://aclanthology.org/2023.emnlp-main.398/) motivates
  measuring citation correctness and completeness rather than trusting the
  presence of citation markers.
- [Chain-of-Verification (ACL 2024)](https://aclanthology.org/2024.findings-acl.212/)
  supports procedurally independent fact-checking instead of conversational
  self-agreement.
- [SQLite FTS5](https://www.sqlite.org/fts5.html) supplies the dependency-free
  BM25 baseline used here.
- [Risk-controlled RAG (EMNLP 2024)](https://aclanthology.org/2024.findings-emnlp.133/)
  illustrates why a statistical reliability claim requires calibration data,
  not three verbal confidence scores.
