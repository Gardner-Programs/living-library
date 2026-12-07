# Living Library: embeddings, search and maintenance

## Switching embedding models

Every vector in a store must come from one model, so saves and searches refuse to
run if the active model differs from the one the store was built with. To switch,
set `LIVING_LIBRARY_EMBEDDING_MODEL` to the new model and rebuild every vector in one shot:

```bash
LIVING_LIBRARY_EMBEDDING_MODEL=all-mpnet-base-v2 python -m living_library.cli reembed
```

It shows the plan (count, old and new model, cost) and asks before running. It
always writes a snapshot next to the database first (`akashic.db.pre-reembed-<timestamp>`). The
swap is atomic: the vector table is recreated at the new dimension and the stored
model identity updated in a single transaction, so a failure leaves the store as
it was. Running it with the same model just rebuilds the index. Remember to give
the auto-save hook the same `LIVING_LIBRARY_EMBEDDING_MODEL`.

Re-embed, retitle, and resummarize keep the newest five snapshots per operation
by default. Set `LIVING_LIBRARY_BACKUP_RETENTION` to a positive integer to change this;
older snapshots with that operation's label are removed after each new backup.

## Search

`search` uses four rankings: keyword (FTS5) and
semantic (vector) search over conversation titles and summaries, plus the same
two over sections. Reciprocal Rank Fusion merges the two keyword lists and the
two semantic lists, then keyword against semantic, so an exact rare-word hit is
not outvoted by conversations that are only loosely similar in both vector
lists. Section keyword search covers each section's full text, and
section vectors embed the section text itself (sections are sized to fit the
model). Section hits collapse to their conversation, best rank first. REST:
`GET /search?query=...` adds the optional `chunk_id`, `snippet`, `position` and
`of`, and `GET /sections/{chunk_id}?older=1&newer=1&max_chars=4000` scrolls.

Search returns only real matches: every query word appears in the conversation
(stopwords like "the" or "how" are ignored, and the words may be in different
sections), or it is close in meaning (vector distance at most
`LIVING_LIBRARY_MAX_DISTANCE`, default 1.0). An empty result means nothing
matched. Each result has `score`, `matched` (`keyword`, `semantic`) and `weak`;
`--weak` (CLI) or `strong_only=false` (REST, MCP) also lists weak neighbours.

Filter by source prefix or date: `search "..." --exclude-source fleet: --since 7d`
(CLI), `source`/`exclude_source`/`since` query parameters (REST), or
`sources`/`exclude_sources`/`since` on `search_memory` (MCP). `since` takes `12h`,
`7d`, `2w` or a date; sources match by prefix, so `fleet:` covers every fleet run.

Saving embeds new sections only: on each re-save of a growing session, sections
whose text is unchanged keep their summary and vector.

## Measuring search

`eval` runs a list of queries and reports recall@k (was the expected
conversation in the top k?) and mean reciprocal rank:

```bash
python -m living_library.cli eval eval/queries.local.json --k 5 --verbose
```

A query file is a JSON list of `{"query": "...", "expected": [ids], "note": "..."}`.
Real queries name private conversations, so keep them in `eval/*.local.json`
(gitignored); `tests/eval/` holds a synthetic set that CI runs.

## Rebuilding sections

Conversations saved before sections existed, or before long turns were split,
can be rebuilt from their transcripts. `rechunk` (or `rechunk --missing`)
selects conversations with no sections, oversized ones, or sections without
vectors (every conversation, right after upgrading to section search); `--all`
rebuilds every conversation. A store of about 800 conversations (50,000
sections) takes roughly half an hour on a laptop CPU. Like `resummarize`, it backs up the database first:

```bash
python -m living_library.cli rechunk --yes
```

## Schema updates

Running `init` on an existing database applies any supported schema migrations
and records the schema version in `store_meta`. Migrations run forward in order,
and each version update commits with its migration. Existing unversioned stores
are upgraded from their current conversation columns, preserving stored rows.
If the database has an invalid version or a version newer than this release
supports, `init` stops with an error instead of changing its recorded version.

The `examples/` folder has a few sample conversations to try. `docs/demo.sh` is the
scripted version of the flow above, used to record the demo GIF.
