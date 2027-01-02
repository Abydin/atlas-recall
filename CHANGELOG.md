# Changelog

## 0.4.0

A beta release focused on portable, model-independent local memory,
reviewed migration, and more conservative retrieval.

### Added

- Provider-neutral local memory migration:
  `recall import-preview`, `recall import-apply`, and
  `recall import-batch`. Import explicitly selected Markdown/text notes
  with declared provenance, exact reviewed plan digests, separate
  per-note terminal approval, bounded input, normalized-text duplicate
  checks and no-clobber publication. Existing notes are not overwritten.
- Review-only extraction from the supported ChatGPT conversation JSON
  format. Raw chat history does not become searchable memory
  automatically. Other AI tools use curated Markdown/text; the provider
  label records declared provenance, not verified provider export
  compatibility.
- Bounded lexical/graph context, current-source evidence checks,
  conservative relevance/abstention behavior, and synthetic evaluation
  of delivered context, including negative rejection.
- Expanded release tests for isolated corpora, Unicode, Windows/POSIX
  storage handling, graph recovery, and actual installed CLI/MCP
  entry points.

### Changed and hardened

- The default retrieval path uses the Python standard library and
  SQLite; removed the mandatory external BM25 dependency. Local
  semantic retrieval remains optional.
- Private, per-corpus derived lexical/graph storage, explicit safe
  index rebuild/recovery, and current-generation validation for the
  optional dense index.
- Strict source containment, file identity and size checks, bounded
  output, and safer exact-revision curation. Retained Markdown content
  is treated as historical reference, not privileged agent rules.
- Import preserves Markdown body indentation, meaningful whitespace
  and ambiguous leading prose. Secret-shaped inputs are withheld
  conservatively; this is an incomplete heuristic, not a secret
  scanner or privacy guarantee.
- Updated model-independent setup/usage documentation, architecture
  diagram and synthetic demo.

### Upgrade from 0.3.0

Back up your Markdown notes and configuration. After upgrading, rebuild
the derived graph with `recall index --rebuild`. If you use optional
semantic retrieval, rebuild the dense generation with
`recall index --dense`. The lexical cache uses a new namespace; older
derived caches are not reused. Unsafe or unverifiable legacy graph files
are left in place. See the configuration and upgrade section in the
README before handling a refused storage path.

The base package supports Python 3.9+; the optional MCP server requires
3.10+. Atlas Recall is a local tool, not a hosted or multi-user memory
service, universal provider importer, device sync service, or permission
system. Real dense retrieval and native client/ACL behavior are not
established by the standard portability matrix.
