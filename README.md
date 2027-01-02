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

![Atlas Recall indexes sample Markdown notes, retrieves a coffee-brewing note, finds a bike-maintenance note, and follows wikilinks from the coffee-brewing note.](https://raw.githubusercontent.com/Abydin/atlas-recall/a09d67eb36bc71256cfefa44865dd42c94642436/docs/recall-demo.gif)

The demo GIF illustrates the original CLI workflow using synthetic notes;
it does not prove the performance or security of this revision.

> This README documents Atlas Recall **0.4.0**. See the
> [changelog](https://github.com/Abydin/atlas-recall/blob/master/CHANGELOG.md)
> for changes and upgrade notes. Check `recall --version` to confirm your
> installed package; the memory-import commands require 0.4.0 or later.

## Install

Python 3.9+ is the intended base compatibility target. The optional MCP
server needs Python 3.10+ and its own dependencies.

Install the available PyPI version with pipx:

```sh
pipx install atlas-recall
recall --version
```

Or use `pip install atlas-recall` in a virtual environment. Existing users
can upgrade with `pipx upgrade atlas-recall` or
`python -m pip install --upgrade atlas-recall`. To test a particular source
revision instead, use a reviewed checkout on the commit or branch you
intend to test:

```sh
git clone https://github.com/Abydin/atlas-recall
cd atlas-recall
# Check out the reviewed development commit or branch if it differs from the default.
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

The base install requires no extra runtime libraries. Install optional extras
only when needed, e.g. `python -m pip install "atlas-recall[mcp]"` or
`python -m pip install "atlas-recall[dense]"` from PyPI. For a source
checkout, use:

```sh
python -m pip install ".[mcp]"    # local stdio MCP server (Python 3.10+)
python -m pip install ".[dense]"  # optional Chroma + Ollama semantic retrieval
```

These are POSIX shell examples. Windows uses its own virtual environment
activation syntax. The CI portability matrix exercises the installed wheel
on hosted Linux, macOS and Windows runners. Interactive terminal migration
smoke uses a POSIX PTY; Windows preview and approval behavior are covered
by actual CLI preview and rejection checks plus the test suite, not a
native interactive PTY smoke. See
[CONTRIBUTING.md](https://github.com/Abydin/atlas-recall/blob/master/CONTRIBUTING.md)
for local tests.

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
that every current client version was exercised natively in the
portability tests. A custom host can configure the CLI or stdio MCP itself. Cline's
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

## Bring existing memories from another AI

Atlas Recall can start with a memory collection you already own. It cannot
read another provider's private memory store or automatically move every
chat, and it does not require access to your provider account. Use an
export you obtained yourself. Keep the original export outside the
configured notes directory and make a backup of your existing notes.

- **Claude:** export or copy the memory as Markdown or plain text
  when your client supports that. Claude has an official
  [memory import/export guide](https://support.claude.com/en/articles/12123587-import-and-export-your-memory-from-claude).
  Unpack any archive yourself into a private local directory; Recall
  intentionally does not extract archives or scan entire directories.
- **ChatGPT:** saved memories and conversation history are different.
  Copy the saved facts you want to keep into Markdown. If you use the
  [conversation export](https://help.openai.com/en/articles/9106926-transfer-exported-conversations-between-chatgpt-accounts),
  review it first; a past question is not necessarily a memory.
- **Gemini:** Google Takeout may provide historical conversations for
  your account; formats and availability vary. Review them locally and
  copy the useful facts into Markdown/plain text. No native Gemini JSON
  parser is assumed.
- **Codex:** copy useful facts from memory notes you own into a separate
  Markdown or plain-text file. `AGENTS.md` and project rules are
  instructions, not inherently memories; do not import those wholesale.
- **Cursor:** [project rules](https://cursor.com/blog/agent-best-practices)
  can contain useful contextual facts. Copy only the relevant facts from
  your actual notes/rules into a new `.md` or `.txt` file for review;
  this is not direct import of Cursor's private storage or rule format.
- **GitHub Copilot:** its
  [repository custom instructions](https://docs.github.com/en/copilot/how-tos/copilot-on-github/customize-copilot/add-custom-instructions/add-repository-instructions)
  can provide project context. Copy durable facts into separate notes,
  not the instruction files wholesale. No Copilot export schema or
  account access is assumed.
- **Local assistants (Ollama-backed apps, Open WebUI, custom tools) and
  other hosted assistants:** copy or export the memory notes you own
  into Markdown or plain text. Some clients, e.g.
  [Open WebUI](https://docs.openwebui.com/features/chat/chat-export-format/),
  also export conversation JSON; curate useful facts locally before
  importing, because raw logs are not saved memory. Atlas Recall is
  provider-neutral; it does not need any provider API, account,
  credential or direct access to private memory internals.

Native history extraction currently supports only the documented ChatGPT
conversation JSON structure below. All other sources (including Claude
and Gemini) use the same generic local Markdown/text import path. A
provider label records where you say a note came from; it does not verify
that provider's account or export format. The installed-wheel smoke suite
uses synthetic notes for all nine source labels. These test the shared
local import contract, not the providers' proprietary APIs or export
formats.

### Preview and import a reviewed memory file

Use a private terminal, not a shared log or an agent transcript. These
commands require Atlas Recall 0.4.0 or later. Confirm with
`recall --version`, configure the destination once with
`recall init /path/to/notes`, then:

```sh
recall import-preview /path/to/private-export/MEMORY.md --provider claude
# Copy the full Plan SHA-256 displayed by the preview, then:
recall import-apply /path/to/private-export/MEMORY.md --provider claude --plan-sha256 FULL_PLAN_SHA
# Review the exact proposed destination, byte diff and digest; type y if correct.
recall index
```

One explicit UTF-8 `.md` or `.txt` file (up to 128 KiB) per normal
preview/apply invocation is supported. The optional provider label is one
of `generic` (default), `claude`, `codex`, `cursor`, `copilot`,
`chatgpt`, `gemini`, `local`, or `other`. Use the same label in preview and apply; account identifiers
are not accepted. Split large exports into separately named, focused
files first. A
source file called `MEMORY.md` is accepted even though that special
filename is excluded from ordinary indexing. Import generates a new,
portable reference name rather than copying the original path.

Preview writes nothing and displays a digest bound to the source bytes,
file identity, current corpus, rules target, declared provider, destination
and rendered note. Apply
requires that exact digest, an interactive terminal, and a fresh human
review of the entire ADD diff. A changed source or corpus before apply,
or while reviewing, requires a new preview. The current configuration is
also reread after approval. The write reuses the existing
atomic no-clobber curation path; it never updates an existing note.
There is no batch-approval or network/model call. An approved new note is
a normal-priority historical reference, not a rule, and the configured
hard-rules path cannot be populated by the importer.

The importer keeps the declared source provider, source basename and
SHA-256, plus valid ISO `date`, `created_at` and `updated_at` frontmatter
when present in a Markdown file, retaining the original fractional
timestamp spelling. Only a clearly delimited, unambiguous flat scalar
frontmatter block is treated as metadata (including at least one known
metadata key). Opening and closing fences must be column-zero `---`;
trailing spaces/tabs are accepted but indentation is not. Other fields
in that recognized block, including names,
priority, supersession and arbitrary keys, are discarded. An ambiguous
leading horizontal-rule block, prose, comments, repeated keys or
unsupported complex YAML is retained as historical text. An initial
metadata-key prefix containing a known field but lacking a closing
fence is rejected, even when subsequent lines contain prose. A lone
horizontal rule or a rule followed by ordinary/blank-separated prose
remains historical text. Nothing in a retained block gains authority as
metadata.

Plain text is kept as historical text; it never interprets
frontmatter-like lines as metadata. The approved body retains indentation
and significant Markdown spaces; only line endings are normalized to LF
and the note ends in one LF. Dedup compares normalized bodies, ignoring
only blank boundary lines (not indentation or hard-break spaces).
Existing note comparisons use the conservative import splitter on
the verified raw text, without changing ordinary corpus graph identity
or parsing. For existing notes only, a clearly formed one-level
scalar metadata map adds a second comparison against its parsed body;
an identical full raw copy is still a duplicate. Map children must be
contiguous; an indented scalar after a blank separator within the same
map may be Markdown code and is compared only as full raw text. Blank
separators between complete column-zero fields/maps do not bridge child
indentation. New source notes keep unsupported/nested frontmatter as
historical text, and ambiguous existing blocks retain their full text
for comparison. A name collision or a changed previously imported source
basename is withheld as a conflict. Similar or contradictory statements
from different files are **not** semantically reconciled. Curate those
manually, and use `recall distill` / `recall distill-apply` for an
intentional reviewed UPDATE. On large corpora the importer bounds its
snapshot review to 10,000 eligible notes and 64 MiB of source bytes,
with a 20,000 entry cap on the top-level directory.

Secret-shaped patterns such as exposed credentials, API key assignments,
bearer tokens and private key headers cause the entire candidate to be
withheld without displaying the matched value. This is an incomplete
heuristic, not a secret detector or privacy guarantee: remove sensitive
material yourself before preview, review every proposed byte, and keep
terminal output private. The source must be a regular single-link file,
not a symlink, special file or an indexed note. Do not run imports while
another process is changing the corpus: the review detects changes before
publication, but is not a security boundary against a malicious process
with direct filesystem access.

### Review several memory files in one terminal session

```sh
recall import-batch /private/exports/preferences.txt /private/exports/project.md --provider local
recall index
```

Supply up to 25 explicit `.md` or `.txt` files. Do not point at a directory:
the importer never recursively scans for files. For each note in the
given order, it builds a fresh digest against the current corpus and
displays the full ADD review before asking separately for `y` or no. A
decline skips that note; it does not approve the next. An error stops the
batch and reports imported, skipped, error and unprocessed counts;
earlier approved notes remain. Duplicate detection also sees the notes
approved earlier in that batch. There is no all-yes switch or
noninteractive mode. For distinct export files with the same basename
(e.g. multiple providers' `MEMORY.md`), first give them distinct
descriptive names; same-basename conflicts are deliberately withheld.
For mixed providers, group files by provider label or leave it generic.

### Review ChatGPT history without importing it

```sh
recall import-preview /path/to/private-export/conversations.json --format chatgpt
```

The supported conversation JSON is a list of conversation objects with
`mapping` and `current_node`, and parent-linked active branch messages.
Only plain-text user messages from the active branch are shown, with
conversation/message positions and a UTC timestamp if valid. Assistant,
system, developer, tool, attachment and inactive-branch content is not
shown. Malformed/cyclic branches and duplicate JSON keys are rejected;
secret-shaped or unsupported records are withheld. The file limit is
16 MiB and 50,000 mapping nodes; review output is capped at 100 records,
8 KiB per record and 64 KiB of text. Duplicate and omitted counts are
reported. Export formats may vary; unsupported formats fail closed.

This review does **not** generate an apply digest, write a file, or turn
raw history into searchable memories. Select durable, accurate facts,
preferences or project context yourself, write them into a separate
Markdown file and use the Markdown preview/apply workflow above. No
provider logins, export uploads to an external service or automated
summary are needed. Re-index after approving any new notes.

## Evaluate on your actual memory use case

`recall eval` measures the delivered note bundle from the same
`top_pointers` and rendering path as ordinary retrieval, including linked
additions. The built-in fixture contains only synthetic notes and uses
an owned temporary corpus/cache; it does not evaluate your personal
notes. Use it as a regression check, not a general benchmark.

On one Linux / Python 3.12 run during 0.4.0 development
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
[`examples/keyword_rules.json`](https://github.com/Abydin/atlas-recall/blob/a09d67eb36bc71256cfefa44865dd42c94642436/examples/keyword_rules.json) for the
format; these rules are not enabled by default.

When upgrading from an older release to 0.4.0, keep your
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
but native ACL enforcement was not separately verified; keep
storage in an OS-protected user-private directory.

The lexical cache builds automatically using its new v2 namespace;
the old v1 derived cache is not reused. Prefer a separate derived
location for testing development revisions; do not point multiple corpora at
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
| `import_memory.py` | Provider-neutral local Markdown/text migration and review-only conversation extraction. |
| `eval.py`, `eval_fixture.py` | Synthetic and custom-label retrieval quality/context measurement. |
| `install.py`, `_mcp_entry.py` | Client installation and MCP entry point. |

## License

MIT, see [LICENSE](https://github.com/Abydin/atlas-recall/blob/a09d67eb36bc71256cfefa44865dd42c94642436/LICENSE).
