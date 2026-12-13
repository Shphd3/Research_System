# Formal lane appendix

Load this only when a result is promoted (meeting conclusion, paper, long-term
map) or the researcher asks for a formal record, meeting brief, handoff, sync or
publication. The evidence standard is the same as the exploration lane; only
the record form differs. Promotion cites the exploration log's raw data instead
of rewriting history.

## Record ownership

| Record | Owns |
|---|---|
| Project route | Stable paths into questions, without a second status table |
| Anchor | Mechanism, linked evidence, current judgment and open decision |
| Dated log | Prediction, run history, failures and what changed |
| Protocol | Named comparison, thresholds, scope, authorization and dated amendments |
| Summary | Decisive formal comparison and its implications |
| Detailed / execution record | Actual implementation, provenance, deviations, complete evidence and receipts |
| Story / Graph / sync / final report | Requested views derived from owner records |
| `docs/execution_envelope.md` | Profiles, images, submission and execution certificates |

Ordinary work uses the [dated log](iteration_protocol.md#execution) and its Anchor. Update the question only when an inference or next choice changes. No additional Summary, formal promotion, bilingual copy or weekly report is required by default. Historical Focus files were retired on 2026-11-09. Resolve them through `docs/research_locations.json`.

For named formal work link the owning Anchor, log, Protocol, Summary and Detailed evidence. Freeze the contract before execution. Use a versioned shared setup across matched arms and record the differences. Keep failures and changed assumptions in chronological order. If a manifest or log supplies details, cite it from Detailed. Keep the deciding observation and its limits legible in the Summary. Never paste the same analysis into every file or backfill predictions. Retain frozen records.

Separate provisional AI interpretation from a researcher's decision. A settled question requires a researcher-confirmed bounded answer. Write its final report only on request.

## Meetings

A requested brief goes in `daily_research_reports/MMDD/meeting_report/` and is
linked from that day's index. The [Meeting guide](../.agents/skills/research-communication/references/meeting.md) covers the writing. The optional log digest produces a draft.

## Sync, handoff and publication (explicit trigger only)

- Prepare reading copies and handoffs for the requested sources and destination. See the [current handoff index](../sync/README.md).
- Reuse `tools/build_reading_bundle.py`; preserve source bytes and pending
  states; verify links before delivery. Prefer a manifest of source paths and
  hashes over copying bytes when the reader has repository access.
- Commit, push, publish and Graph edits need an explicit request. Before a
  commit run `python tools/check_git_payload.py` and relevant tests.

## Storage

Track text, scripts, configs and small provenance manifests. Raw outputs,
caches, checkpoints and large payloads stay execution-side (`/data/.../MoE_Router`).
Cleanup moves payloads to a dated archive with a manifest; it never deletes the
only copy of frozen evidence.

## Writing references

[report_writing.md](report_writing.md) and [markdown_math.md](markdown_math.md)
apply to formal records and briefs. Changed math needs
`python tools/check_markdown_math.py <files>`.
