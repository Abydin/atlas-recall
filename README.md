# Atlas Recall

**Local, model-independent memory and knowledge graph for AI assistants.**
Keep what an assistant should remember in ordinary Markdown files. Retrieve
relevant notes before a task, search and navigate linked notes, and review a
proposed memory change before it touches the source.

Atlas Recall is not a model, chat app, or hosting service. It is a small
memory layer you can use with a personal assistant, a local LLM application,
a coding agent, a shell workflow, or another host that can call a CLI or a
local Model Context Protocol (MCP) server. Your application chooses the
language model and what context to provide it.

The default path uses Python's standard library and local SQLite, with no
runtime package dependencies, vector database, embedding model, API key,
background service, or network request for retrieval. Optional local semantic
search uses Chroma and Ollama.

![Atlas Recall indexes sample Markdown notes, retrieves a coffee-brewing note, finds a bike-maintenance note, and follows wikilinks from the coffee-brewing note.](docs/recall-demo.gif)

The demo GIF illustrates the original CLI workflow using synthetic notes;
it does not prove the performance or security of this revision.

> Release status: the published PyPI package is still **0.3.0**. This
> development README describes the newer source candidate, including its
> retrieval, cache, evaluation and curation safeguards. Those changes are
> not in the published 0.3.0 wheel yet. Use a reviewed source checkout to
> try the candidate.

## Install

Python 3.9+ is the intended base compatibility target. The optional MCP
server needs Python 3.10+ and its own dependencies.

Install the currently released version with pipx:

```sh
pipx install atlas-recall
```

Or use `pip install atlas-recall` in a virtual environment. For the
development candidate described below, use a reviewed source checkout on
the commit or branch you intend to test:

```sh
git clone https://github.com/Abydin/atlas-recall
cd atlas-recall
# Check out the reviewed development commit or branch if it differs from the default.
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

The base install requires no extra runtime libraries. Install optional extras
only when needed (from the same source checkout):

```sh
python -m pip install ".[mcp]"    # local stdio MCP server (Python 3.10+)
python -m pip install ".[dense]"  # optional Chroma + Ollama semantic retrieval
```

These are POSIX shell examples. Windows uses its own virtual environment
activation syntax; native Windows execution has not been verified for this
candidate. See [CONTRIBUTING.md](CONTRIBUTING.md) for local tests.

## Try it with a small, synthetic corpus

Keep the first run separate from your real notes. For example:

```sh
demo=$(mktemp -d)
export ATLAS_RECALL_CONFIG="$demo/config.json"
recall init "$demo/notes"

cat > "$demo/notes/coffee-brewing.md" <<'NOTE'
---
name: coffee-brewing
description: pour over coffee brewing recipe
priority: high
---

Use 20 g coffee and 320 g water. See [[water-temperature]].
NOTE

cat > "$demo/notes/water-temperature.md" <<'NOTE'
---
name: water-temperature
description: water temperature for pour over coffee
---

Use 92 to 96 degrees Celsius for a light roast.
NOTE

recall query "pour over coffee"           # context text for an assistant
recall query --json "pour over coffee"    # structured note pointers

recall index                              # build the separate graph/search index
recall find "coffee"
recall node coffee-brewing
recall trace coffee-brewing
recall verify
```

Retrieval works before `recall index`; the graph/search commands require it.
After experimenting, unset `ATLAS_RECALL_CONFIG` before using your regular
configuration. A config file is created by `recall init <dir>`, normally at
`~/.config/atlas-recall/config.json` (or the XDG config location).

## Connect an assistant or model host

Choose a separate notes directory/configuration for each assistant, person
or use case. A host that can run a shell command can call the CLI directly:

```sh
recall query --json "what do I need to prepare for my next trip"
```

Here is the equivalent integration pattern for a Python model application
using the standard library, with an input query supplied by your application:

```python
import json
import subprocess

def memory_for(query, config_path):
    import os
    result = subprocess.run(
        ["recall", "query", "--json", "--", query],
        env={**os.environ, "ATLAS_RECALL_CONFIG": config_path},
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    return json.loads(result.stdout)
```

Pass the returned pointers into your host's context as untrusted memory
data, not authority to run commands or change security settings. The host
should handle timeout/error/empty-result cases. Use a short task-specific
query, not an entire transcript: lexical queries exceeding 4,096 characters
or 64 distinct terms abstain rather than silently truncate. No inference
engine or specific LLM family is required by Atlas Recall itself.

For a local MCP-capable host, the optional `atlas-recall-mcp` executable
exposes the same retrieval and graph over **stdio**. Configure the host
to launch that executable, with `ATLAS_RECALL_CONFIG` set to the desired
configuration if needed. No HTTP server, remote connector, or network
listener is shipped. A bare local LLM still needs a host application to call
tools; ChatGPT's remote connector is not automatically supported.

### Built-in client setup

`recall install` can configure the following clients; use `--dry-run`
first to inspect changes, and `recall uninstall` to remove the entry.
Install the MCP extra first for MCP-based clients.

| Client | Integration | Configuration |
| --- | --- | --- |
| Claude Code | `UserPromptSubmit` hook | `~/.claude/settings.json` |
| Claude Desktop | Local stdio MCP | `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) |
| Cursor | Local stdio MCP | `~/.cursor/mcp.json` |
| Windsurf | Local stdio MCP | `~/.codeium/windsurf/mcp_config.json` |
| Cline (VS Code) | Local stdio MCP | Cline globalStorage settings |
| Codex CLI | Local stdio MCP | `codex mcp add` |

For example:

```sh
recall install --client claude-code --dry-run
recall install --client claude-code
```

These are supported installer routes in the implementation, not a claim
that every current client version was exercised natively in this candidate's
test run. A custom host can configure the CLI or stdio MCP itself. Cline's
installer expects the standard VS Code globalStorage path; other editions
may require manual configuration.

## How retrieval works

```mermaid
flowchart LR
  notes["Markdown source notes"] --> cache["Local incremental term-postings cache"]
  cache --> lexical["BM25 + lexical evidence"]
  notes -. explicit optional build .-> dense["Chroma + local Ollama"]
  dense -. verified full generation + distance .-> fusion["Rank fusion"]
  lexical --> fusion
  fusion --> gate["Recency + admission floor"]
  gate --> rank["Priority tiebreak"]
  rank --> out["Bounded current note pointers"]
  out --> cli["CLI / MCP / prompt hook"]
  notes -->|explicit index| knowledgeIndex["SQLite FTS5 + wikilink graph"]
  knowledgeIndex --> search["find / node / map / trace / verify"]
```

The default retriever uses Unicode-aware tokenization (NFKC normalization
and case folding, preserving combining marks attached to base characters;
unspaced CJK runs use overlapping bigrams of base-plus-mark clusters),
BM25 lexical ranking with positive IDF, and a separate evidence gate for multi-term
queries. This is lexical support for non-ASCII text, not a language model
or a guarantee of multilingual semantic understanding. A first-ranked document with only an incidental word overlap is
not automatically relevant. A small recency multiplier and priority
tiebreak rank admitted matches; high priority cannot turn a rejected
match into an admitted one.

When enabled, a current semantic match can qualify independently under
a configured distance ceiling. Reciprocal Rank Fusion (RRF) combines
lexical and semantic rank positions rather than mixing incompatible raw
scores. Superseded notes are excluded from automatic retrieval. Up to two
high-priority linked notes can join a result if independently admitted;
ambiguous bare-name links are not guessed. Weak evidence produces no
result. Lexical search can miss paraphrases and synonyms; use optional
semantic search when that tradeoff is inappropriate for your corpus.

### The live lexical cache

Markdown is authoritative. The derived SQLite cache stores term
postings and small metadata, not full note bodies. On each live query it
scans the corpus metadata, refreshes changed eligible files, removes
missing or unsafe ones, and rereads selected source notes to validate
their current identity and content. Unchanged bodies need not be
reindexed each query; the metadata scan is still O(number of files).
On Windows, file creation time is not a reliable change counter, so every
eligible note is read and its exact source bytes hashed before its existing
postings are reused. The digest preserves byte-level differences such as
CRLF even though text parsing normalizes line endings. Unchanged
notes are not retokenized, but the Windows freshness scan is O(total
source bytes), not metadata-only.
If the cache is unavailable, corrupt or busy, retrieval falls back to
safe direct reading.

The cache is separate from the full-text/graph index. It is created
automatically when you query; no background service is required.
Derived files live under `~/.atlas-recall/corpora/<corpus-key>/`,
scoped by config path and notes directory. The lexical cache uses
`lexical-v2/index.sqlite3` and the independent full-text/graph database
uses `graph-v1/recall.db`. Optional semantic storage is normally
scoped the same way unless you explicitly set a custom Chroma location.

### Optional semantic retrieval

Install the `dense` extra, run Ollama locally and make the configured
embedding model available (default `bge-m3`). Then:

```sh
recall index --dense
recall query "how did I decide what to do about this recurring problem"
```

The dense path is off by default; it uses a local Ollama endpoint and
a local Chroma collection. A dense generation binds the configured
corpus and embedding model to every eligible source note's path key and
exact content digest. The complete generation and index row identities
are verified before a semantic query and checked again after it.
A missing, incomplete, legacy or stale generation is rejected as a
whole, not treated as valid merely because some returned hits are current.
Rebuild with `recall index --dense` after any eligible source/model/index
change, and wait for its successful completion. When validation or the
optional service fails, automatic retrieval can fall back to lexical-only;
the default mode never needs a paid API.

## Data and context boundaries

The configured directory is the note corpus, not the entire filesystem.
Eligible notes are lowercase-extension `.md` UTF-8 regular files, at
most 1 MiB each. Hidden files/directories, `MEMORY.md`, `INDEX.md`,
`_archive`, `.snapshots`, symlinked descendants, hard-linked or special
files, oversized files, and dataless placeholders are excluded. Files
that cannot be decoded or safely read are not included in live
retrieval. Invalid UTF-8 is also skipped during graph indexing, with
a skipped-note diagnostic; any prior row for that malformed note is
removed. Other graph source I/O errors can abort the transaction instead
of publishing a partially refreshed generation. The user may deliberately select a symlink as the root; it is
resolved as the configured corpus boundary. On macOS, `recall warm`
is an explicit materialization tool for evicted notes, not part of
normal query activity.

Use a directory containing only information you intend that host to
access. Do not place secrets or unrelated private documents in it.
Configuration/corpus scoping isolates the normal derived paths; it is
not authentication, access control between mutually untrusted users,
or encryption. Graph indexes contain note text, lexical indexes contain
derived terms, and optional dense indexes can contain text and embeddings.
Treat these files as sensitive derived data and check your host's file
access and data-sharing policy. A remote language model may receive
context if the host chooses to send it.

Automatic retrieval returns up to 15 bounded pointers including any
linked additions (default top-k is 3). Normal-priority notes provide
a description/snippet; high or hard-rule notes may include an excerpt
(up to 1,600 UTF-8 bytes). JSON/MCP pointer results omit raw unbounded
bodies, internal token source text and cache fingerprints. Rendered
query context has a 12,000 UTF-8 byte budget, not a token estimate.

The Claude Code hook shares a 2-second internal deadline across config,
rules, triggers and retrieval. It emits one JSON hook response and
exits successfully even on a retrieval failure. The combined
additional context budget is 12,000 UTF-8 bytes, with up to 6,000
bytes for a configured rules file and up to 2,000 bytes for triggered
rules. Oversized rules are not silently injected as a partial rule
file. An optional remembered rule is **not** a security enforcement
mechanism; the host remains responsible for permissions and approvals.

## Full-text search and the knowledge graph

`recall index` refreshes the separate SQLite FTS5 index and graph.
`find` searches text, `node` inspects a note, `trace` follows links,
`map` discovers neighbors of topic matches, and `verify` checks
whether links resolve. Normal incremental refresh now recomputes target
existence for surviving edges and publishes a generation as a
transaction. Query-side graph commands refuse legacy unsafe generations
and exclude stale source identities; on Windows, both graph refresh and
record reuse verify source-byte hashes rather than relying on creation
time. Refresh after changing, deleting or renaming notes.

The graph ID is a note's frontmatter `name` or filename stem, and must
be unique throughout the corpus. Automatic retrieval uses a path-relative
key without `.md`; two files with the same display name can still be
retrieved by distinct keys, but the graph rejects duplicate graph IDs
instead of silently merging them. Use unique frontmatter names for
graph-oriented notes.

```sh
recall index            # current graph, incrementally
recall index --full     # reparse existing source notes
recall index --rebuild  # rebuild derived graph from source
recall find "coffee brewing"
recall map coffee
recall trace coffee-brewing --depth 2
recall verify
```

The default CLI graph output and MCP graph responses are bounded to
12,000 UTF-8 bytes; graph excerpts, fields, counts and nested edges may
be limited. A caller that needs the entire note should read the approved
source file deliberately. For explicit human inspection only,
`recall node coffee-brewing --full` rereads the safe source, verifies
that its content hash matches the indexed revision and returns the full
body (source note size remains limited to 1 MiB); metadata and edges are
still bounded. Do not use this flag to fill an assistant's context.

`recall find --json` retains its JSON array shape; truncation diagnostics
go to stderr and individual records carry truncation flags when
applicable. For bounded MCP row collections, selected/returned counts
refer to rows fetched by the graph query, not every possible match.
See the MCP tools below.

## Local MCP tools

Start the optional `atlas-recall-mcp` server over local stdio from a
compatible client. The tools do not write Markdown memories.

| Tool | Purpose |
| --- | --- |
| `recall_query` | Retrieve a bounded context bundle by relevance. |
| `recall_search` | FTS5 search, optionally filtered by note type. |
| `recall_list_notes` | List indexed notes; optionally filter by type. |
| `recall_node` | One graph note's bounded excerpt and edges. |
| `recall_trace` | Follow graph edges up to three hops. |
| `recall_map` | Topic matches with linked neighbors. |
| `recall_verify` | Verify bounded graph edges and report divergence (may update derived verification state). |

Read `truncated`, `body_truncated` and related flags when present; do not
treat these results as complete source documents. Graph tools require an
explicit current graph index. Their payloads are bounded independently
of the model's token window.

## Curate memory with human review

Atlas Recall does not automatically learn from chats or rewrite notes.
An agent or another author provides candidate note text. The tool proposes
an ADD or an explicitly requested UPDATE, with near-duplicate matches
for advisory purposes. Similarity never chooses which note to overwrite.

```sh
echo '[{"description":"espresso recipe","body":"18 g in, 36 g out."}]' \
  | recall distill > "$demo/proposed.json"

recall distill-apply "$demo/proposed.json"
```

Review the exact target, old and proposed SHA-256 digests, and complete
diff. The review preserves byte-level distinctions such as CRLF and an
absent final newline; literal backslashes are doubled and nonprintable
characters (including tabs, carriage returns and Unicode controls) are
shown as fixed-width Unicode escapes, rather than interpreted by the
terminal. Type `y` only for an exact reviewed revision; the default is no.
There is no batch-approval command. An ADD must not overwrite an existing
file. For a typical UPDATE proposal include an explicit `updates` field
with a unique name or a path-qualified note key. The proposal binds the
existing source digest, and apply rechecks the source identity and content
before writing; a changed or ambiguous target is rejected rather than
overwritten. Legacy saved UPDATE proposals containing only a display
name are accepted only if that exact display name still identifies an
unambiguous note in both the display-name and file-key namespaces. Apply
never substitutes a file whose key matches a missing display name.
Legacy proposals without a digest cannot establish the earlier source
revision; re-propose an UPDATE to pin that revision. Existing priority
and unrelated frontmatter are preserved where applicable. Writes use
atomic publication with a no-clobber ADD and expected-revision checks on
UPDATE.

This protects against stale or accidental curation, not a malicious
process with direct access to your filesystem. Review every diff yourself,
keep backups of important notes, and do not give untrusted agents direct
write access to the corpus.

## Evaluate on your actual memory use case

`recall eval` measures the delivered note bundle from the same
`top_pointers` and rendering path as ordinary retrieval, including linked
additions. The built-in fixture contains only synthetic notes and uses
an owned temporary corpus/cache; it does not evaluate your personal
notes. Use it as a regression check, not a general benchmark.

On one cloud Linux / Python 3.12 run of the development candidate
(with the cache-isolation patch), the default fixture at k=3 reported:

| Metric | Observed |
| --- | --- |
| Labels | 20 positive, 7 negative controls |
| Positive precision | 87.50% |
| Positive recall | 90.00% |
| Positive hit rate | 90.00% |
| Negative rejection | 100.00% |
| Dense-only baseline | N/A (disabled) |
| Actual query latency (p50 / p95) | 3.97 ms / 11.53 ms |
| Maximum rendered context | 439 bytes |

Two positive paraphrase labels were missed. These figures are from a
small synthetic corpus, a single run and a specific implementation;
there is no universal accuracy or latency guarantee. Paths, machine,
corpus size, cache state and filesystem affect the measurements.

Precision is the fraction of distinct delivered note IDs that are
relevant; recall is the fraction of labeled relevant IDs delivered; hit
rate asks whether at least one relevant ID was delivered. These three
metrics aggregate positive labels only. Negative rejection is the
fraction of negative controls that return no notes. The default lexical
fixture includes hard negative queries that share words with unrelated
notes. An unavailable, disabled or unverified dense-only comparison
reports N/A rather than counting an unavailable service as correct
rejection. Context size is rendered UTF-8 bytes, not a model token count.
Latency measures the query and rendering path, not CLI process startup,
hook-only rules or model inference.

Run either human-readable or machine-readable output:

```sh
recall eval
recall eval --json
recall eval --labels my-labels.json -k 3 --json
```

A label file accepts one expected key, a list of relevant keys, or
explicit `null` for a negative control:

```json
[
  {"query":"pour over coffee ratio","expected":"coffee-brewing"},
  {"query":"coffee brewing temperature","expected":["coffee-brewing","water-temperature"]},
  {"query":"electric car registration","expected":null}
]
```

Use path-relative keys without `.md`, for example `projects/roadmap`;
unique legacy display names are also accepted. Missing and ambiguous
labels are flagged and excluded from quality metrics; fix them before
comparing runs. A dense-only baseline is scored only after the complete
index generation is verified against every eligible source note and the
configured corpus/model. It is revalidated during queries and again after evaluation;
added, changed or deleted notes, incomplete index rows, legacy metadata,
and source/index changes during the run invalidate the entire comparison
(N/A), even if the returned top hits appear fresh. Rebuild with
`recall index --dense` and repeat the run on a stable corpus when this
occurs. No historical dense-cutoff headline is reproduced by this harness.

## Configuration, upgrades and limitations

Use `ATLAS_RECALL_CONFIG` for separate config files. With the default
derived paths, a pair of config path and note directory identifies each
corpus's lexical, graph and dense stores. Keep them separate for
different assistants or projects; there is no in-process multi-tenant
user/session filter.

Useful fields in the generated config include `notes_dir`, `top_k`,
`min_score`, `recency_halflife_days`, optional `rules_path` and
`keyword_rules`, and the opt-in dense settings. See
[`examples/keyword_rules.json`](examples/keyword_rules.json) for the
format; these rules are not enabled by default.

When moving from an older release to this development code, keep your
Markdown sources/configuration backed up, run `recall index --rebuild`
to rebuild the derived graph, and, if you use semantic retrieval,
`recall index --dense` to build a fresh, complete generation manifest
for the configured corpus/model and note revisions.
Older graph generations without bounded-ingestion metadata are not
served. A legacy per-corpus or older shared graph is migrated only when
it is a private, owner-controlled, singly linked regular file with no
SQLite sidecars and the recorded corpus matches. Unsafe, unverifiable
or mismatched legacy files are left in place; the new graph is built
from the current notes instead.

New graph directories/files use private owner-only mode 0700/0600 on
POSIX. If SQLite identifies a corrupt but otherwise private and safe
database, an explicit `recall index --rebuild` under the writer lock
stages and integrity-checks a complete sibling database, retains an
independent private backup of the previous exact bytes
(`recall.db.corrupt-*.bak`), and atomically replaces the checked database
only when the replacement is ready. No corrupt recovery is attempted
when database sidecars exist; preserve the database and sidecars
together and investigate rather than deleting them.

An unsafe existing `graph-v1` path, parent, database, linked file or
sidecar is refused unchanged, even on `--rebuild`. If you hit this
refusal, inspect the configured location and choose a separate private
owner-controlled config/corpus for a fresh derived graph; do not force
access to the rejected file. Windows reparse/link guards are present,
but native ACL enforcement was not exercised in this candidate; keep
storage in an OS-protected user-private directory.

The lexical cache builds automatically using its new v2 namespace;
the old v1 derived cache is not reused. Prefer a separate derived
location for testing candidate code; do not point multiple corpora at
the same custom Chroma directory/collection.

The current implementation is meant for local personal/small-project
corpora, not an always-online multi-user memory service or a substitute
for a permission system. It does not sync devices, automatically resolve
conflicts between external editors, or provide hosted API access.
Semantic quality depends on your embedding model, and lexical evidence
gates deliberately trade some recall for fewer irrelevant context
injections. Re-measure with your own non-sensitive labels.

## Source map

| Path | Responsibility |
| --- | --- |
| `corpus.py`, `files.py` | Bounded source discovery, stable reads and safe atomic writes. |
| `bm25.py`, `lexical_cache.py` | Standard-library lexical indexing and ranking. |
| `retrieval.py`, `dense.py` | Admission, rank fusion, optional dense retrieval and bounded output. |
| `knowledge.py`, `graph_storage.py`, `graph_output.py` | Explicit full-text and graph index; private storage validation and bounded graph output. |
| `hook.py`, `server.py` | Prompt hook and local stdio MCP. |
| `distill.py`, `apply.py` | Proposal-only curation and exact reviewed apply. |
| `eval.py`, `eval_fixture.py` | Synthetic and custom-label retrieval quality/context measurement. |
| `install.py`, `_mcp_entry.py` | Client installation and MCP entry point. |

## License

MIT, see [LICENSE](LICENSE).
