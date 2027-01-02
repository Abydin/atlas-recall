# Contributing

## Setup

Use an isolated checkout and test data, not your personal notes or live
assistant configuration. The development base path has no runtime
package dependencies beyond Python's standard library and SQLite; the FTS5
extension is required for graph/full-text features.

```sh
git clone https://github.com/Abydin/atlas-recall
cd atlas-recall
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
```

Upgrade pip when testing Python 3.9 if the bundled version predates
editable-install support. Add `[mcp,dev]` on Python 3.10+ for MCP tests;
add `[dense,dev]` for optional Chroma/Ollama integration work. Installing
the extra is not proof of real dense retrieval: explicitly test with an
isolated local index and running local model, or report that path unverified.

## Ground rules

- **Keep the default independent of models and external services.** Base
  retrieval should remain standard-library-only. Optional integrations
  belong behind extras. Keep personal assistant usage and generic shell/
  stdio hosts first-class, rather than hardcoding a coding agent.
- **Keep Markdown authoritative and scoped.** Do not bypass source
  containment, size and identity checks, or follow hidden/unsafe paths.
  Derived caches must be rebuildable and must not become a stale source of
  truth. Test malformed, changed, deleted, ambiguous and inaccessible notes.
- **Keep curation propose-then-review.** An agent must not silently overwrite
  a note chosen by similarity. Verify the exact destination, full reviewed
  diff and expected source revision; test stale UPDATEs, refused or
  interrupted writes, and no-clobber ADDs.
- **Keep context bounded.** Test the actual CLI/MCP/hook payloads and
  truncated excerpts using UTF-8 byte sizes, including multibyte text and
  high-priority long notes. Byte counts are not a token estimate.
- **Measure both hits and abstentions.** Run `recall eval --json` before
  and after tuning lexical evidence, recency, rank fusion or dense
  thresholds. Compare positive precision, recall, hit rate, hard-negative
  rejection, delivered context bytes and latency. Test one-/two-note
  corpora, multiple relevant keys, duplicated names, and non-English text.
  If a dense service is unavailable, mark it N/A instead of comparing it as
  a failed or empty retriever. Do not make a global benchmark claim based
  on the built-in synthetic fixture.
- **Use invented test data.** Never copy an actual user's note, prompt,
  client/project details, raw chat, internal path or credentials into
  examples, tests, logs or package contents. Public benchmark labels and
  notes must be authored from scratch.

## Tests and local release checks

```sh
pytest tests/
recall eval
recall eval --json
```

The built-in evaluation creates its own synthetic notes and temporary
lexical cache. Test against representative user corpora only when they
are explicitly authorized and stay private; publish synthetic reproduction
cases rather than private datasets. Use a throwaway HOME and
`ATLAS_RECALL_CONFIG` for tests of config or derived cache behavior.

Verify package contents separately from the git checkout: a source test
does not prove the installed wheel contains the same files. The CI
workflow is configured for Python 3.9 through 3.13 on Linux (3.9 uses
Ubuntu 24.04 because 26.04 lacks that upstream build), and the
3.9 (base minimum), 3.10 (MCP minimum), and 3.13 boundaries on macOS and
Windows. Every matrix job runs the tests and builds a wheel, then installs
that wheel in a separate temporary virtual environment and exercises its
actual console scripts. Python 3.10+ also starts a real MCP stdio session
and checks retrieval, FTS search, node lookup and graph traversal;
Python 3.9 verifies the optional MCP entry point reports its clear
unsupported-environment diagnostic. The optional dense stack is not
exercised by this portability matrix.

To run the installation smoke locally (from a clean checkout):

```sh
python -m pip install build
python -m build --wheel
python scripts/smoke_wheel.py dist
```

If the target platform has a local cache of dependency wheels, pass
`--wheelhouse /path/to/wheels` to the last command for an offline
installation. The smoke script creates a synthetic notes corpus, fake
home and separate config under an automatically cleaned temporary directory.
It does not alter agent configuration, use real notes or call a model.
Local success on one OS does not establish portability: verify the actual
macOS/Windows CI jobs before claiming the matrix passes. Do not bump the
release version or publish automatically as part of a source fix.

For an explicitly authorized package release, prepare the version in both
`pyproject.toml` and `src/atlas_recall/__init__.py`, update the changelog
and release-specific documentation, and build **both** the source archive
and wheel from the reviewed clean source:

```sh
python -m pip install build twine
python -m build
python -m twine check dist/*
python scripts/smoke_wheel.py dist
```

Verify archive contents, build the source archive in an isolated environment,
and verify package metadata and console scripts. Confirm CI on the exact
release source before publishing. Never include credentials or real user
data in an artifact. Publish only with an existing authorized maintainer
account and verify the published version and files before reporting success.

## Reporting a bug

Open an issue with the OS, Python version, `recall --version` (or installed
package version and source commit), reproduction command and expected vs.
observed behavior. For retrieval quality, include a fabricated or redacted
note and its labeled query. For a performance report, include corpus size,
cache state, and measured output bytes/latency. Do not post actual private
notes, keys, full configs or credentials.

### Publishing a reviewed release to PyPI

The manually dispatched `publish.yml` workflow publishes only a reviewed,
already-published GitHub release from the `master` branch. Configure the PyPI
project's Trusted Publisher with owner `Abydin`, repository `atlas-recall`,
workflow `publish.yml`, and environment `pypi`. Restrict that GitHub environment
to the protected master branch and trusted maintainers; never add an API token
or enable publishing from pull requests. Keep workflow changes review-gated.

After release CI and independent artifact review, obtain the full release
commit SHA and the SHA-256 digests of the exact GitHub wheel and source
archive. Dispatch the workflow on master with those four inputs, initially
with **dry_run** enabled. After successful validation, dispatch again with
the same reviewed values and dry_run disabled. The publishing job alone has
OIDC permission; it does not check out the repository or run package code.
Verify the PyPI release filenames and hashes match the reviewed GitHub assets.
Do not overwrite an existing PyPI file or use an unreviewed release.
