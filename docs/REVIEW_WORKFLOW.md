# Evidence review contribution: steps 8, 9, 10, 13, 14 and 15

Vishnu Srivardhan Gollakaram · CCS · IIM Bangalore · 2 December 2026

## What changed

This contribution builds on the existing 16-box pipeline. It does not replace the team's retrieval, stance model, gate thresholds, provider gateway or shared state. Its focus is making an assessment traceable, a human review accountable, and a report clear about its approval status.

| Step | Delivered behavior | Boundary |
|---|---|---|
| 8 — Assessment | Generated sentences without in-scope evidence citations are dropped. Deterministic evidence summaries remain available. | A valid citation is not proof of entailment or source authenticity. |
| 9 — Evidence sufficiency | Result cards expose the existing gate result, reasons, per-claim status, source inventory and explanation-check notes. | Gate policy/thresholds are unchanged; observed row/group totals include excluded evidence and are not a second gate. |
| 10 — Explanation/correction | Corrections derive from the citation-checked true-version summary; trimming retains attribution. Heuristic confidence is explicitly qualified. | The separate, uncited model correction is no longer trusted. Confidence has not been independently calibrated. |
| 13 — Human review | Authenticated review desk; inspect evidence; approve, revise, reject or request evidence; mandatory rationale; evidence attestation; stale-form protection; recorded actor/time/override; append-only events. | Request evidence records a research task and retains the queue entry. It does not automatically run a search. |
| 14 — Result presentation | Full case workspace, gate explanation, original sources, prefilled correction, recorded decisions, clear provisional status. | The existing app branding and other pipeline screens remain intact. |
| 15 — Report/alert output | Downloadable Markdown and JSON reports; approved correction text only after a decided review. | No email, webhook or WhatsApp delivery is configured or claimed. |

The shared `state.py`, `config.py` and root `requirements.txt` are unchanged. The additional nested result metadata is backward compatible. `apply_review` is intentionally stricter: callers now supply a trusted actor, revision, rationale and inspected evidence IDs.

## Run and configure the review desk

Use Python 3.12 and the repository's normal data setup (`DATA.md`). For an existing Python environment:

```bash
python -m pip install -r requirements-review.txt
python -m streamlit run app/streamlit_app.py
```

The extra requirements file includes the team's pinned runtime plus Authlib. `app/requirements.txt` delegates to it so a Streamlit Community Cloud deployment using `app/streamlit_app.py` installs authentication support. The upstream runtime includes large model dependencies; provision enough disk and RAM. This contribution does not change those pins or claim a successful fresh Cloud deployment.

Configure an OIDC application with your provider. Add the exact callback URL to the provider and place the following **template** in Streamlit secrets. Replace placeholders with real values; never commit the completed file.

```toml
[auth]
redirect_uri = "https://YOUR-APP.streamlit.app/oauth2callback"
cookie_secret = "REPLACE-WITH-A-LONG-RANDOM-SECRET"
client_id = "YOUR-OIDC-CLIENT-ID"
client_secret = "YOUR-OIDC-CLIENT-SECRET"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"

[review]
allowed_subjects = ["https://accounts.google.com|YOUR-STABLE-SUBJECT-ID"]
```

For local development the callback is `http://localhost:8501/oauth2callback`. Obtain `iss` and `sub` from the provider's verified identity information using an administrator-controlled setup; do not guess them from an email address. The allowlist stores `issuer|subject`, not a mutable display name. The app rejects missing, invalid or expired identity tokens and rechecks identity when executing a review job. Do not log tokens or client secrets.

An unconfigured installation keeps checking available but closes the shared review desk and history. There is no hardcoded password or anonymous reviewer bypass. Existing general check processing still has the repository's process-global usage counters and configuration; multi-tenant isolation and per-user quotas require a separate deployment design.

Official setup references:
- https://docs.streamlit.io/develop/api-reference/user/st.login
- https://docs.streamlit.io/develop/api-reference/user/st.user
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies

## Reviewer procedure

1. Select a pending case. Read the proposed verdict and the reason it needs review.
2. Inspect every material claim part and the gate's reasons. Source-group totals alone are not a sufficiency test.
3. Open original sources. Check the quoted passage, publication date, event date, context, independence and provenance. A familiar publisher logo is insufficient.
4. Select only evidence IDs you actually inspected. The selection is an attestation; the software cannot prove you opened a source.
5. Choose an action and write a useful rationale. A decisive approval/revision needs at least one inspected source. Rationale length is an input minimum, not a quality metric.
6. If revising the verdict or overriding an unresolved gate, explicitly confirm the override and explain it in at least 40 characters. Other actions require at least 20 characters.
7. Download the report if needed. Pending or rejected cases cannot export an approved alert. Reports still contain the claim and source excerpts; share deliberately.

| Action | Effect |
|---|---|
| Approve | Preserve the proposed verdict; close the queue; record the reviewer and inspected sources. |
| Revise | Store a valid revised verdict and reviewed correction; clear the old true-version wording; retain the automated explanation as historical evidence analysis. |
| Reject | Set Unverifiable; clear the previous factual correction; record a neutral do-not-forward message; close the queue. |
| Request evidence | Record the exact gap, retain provisional status and keep the case in the queue. A researcher must collect the requested material and run a fresh check if the evidence changes. |

To revisit a closed case, sign in as an authorized reviewer, open History, and select its row. Below the result card, Review history lists the recorded decisions with the latest first, including each reviewer’s rationale, inspected source IDs, and any override.

For an evidence request, the reviewer may later close the original case with a rejection or approve after appropriate research, but cannot attach new evidence through this desk. A fresh run creates a new case; mention the earlier run ID in the rationale to maintain continuity. Do not modify checkpoints by hand to add evidence.

## Python integration

`apply_review` is an internal, trusted-operator function, not an authenticated HTTP endpoint. Any other web/API caller must enforce its own authentication and authorization before calling it. The Streamlit boundary already does this.

```python
from misinfo_agent.review import get_card, apply_review

card = get_card(thread_id)
updated = apply_review(
    thread_id, "approve",
    reviewer_id=verified_issuer_and_subject,
    expected_revision=card["review_revision"],
    evidence_ids=["E1", "E3"],
    note="E1 is the original dated record. E3 independently confirms its context.",
)
```

If another reviewer has completed the case, or any relevant state/evidence changed since the form opened, the server rejects the decision. Reload and inspect again. Approval does not invoke the LLM or search provider. The optional legacy `HUMAN_BLOCKING=True` terminal/interrupt flow retains its previous trusted-operator semantics; the new authenticated desk and event journal target the default non-blocking flow. Do not expose the terminal resume path as a public unauthenticated API.

## Persistence and recovery

The audit SQLite database is authoritative for review decisions. A transaction:

1. acquires a write lock and verifies queue membership and revision;
2. appends an immutable review event;
3. updates only the verdict and human action on the original run summary, preserving its original cost/latency;
4. removes the pending row, or retains it for a request for evidence;
5. records a pending projection task.

After commit, the checkpoint and approved-memory parquet are synchronized. They are separate files, so this is **not** an atomic transaction across all stores. On projection failure, the result says the decision was saved but synchronization needs retry. `get_card` overlays the durable event on its matching checkpoint so an approved case does not appear undecided. Further decisions on a case with an incomplete projection are refused until recovery.

Retry from the same environment and storage paths:

```python
from misinfo_agent.review_store import sync_projections
count = sync_projections()
```

Custom paths can be passed as `checkpoint_path`, `db_path`, and `additions_path`. Recovery records completion separately from immutable events. Memory additions use a review event ID to prevent duplicates after a partial failure, and write via a same-directory temporary file plus rename. The legacy terminal audit writer is not coordinated with this new review lock: do not run legacy blocking reviews concurrently against the same additions file.

If a checkpoint changed outside this workflow, recovery refuses to overwrite it. Stop writers, back up the audit/checkpoint/parquet files together, compare the event's before-revision and the current checkpoint, and resolve the conflicting operation before retrying. Do not delete review events to hide a conflict. SQLite triggers protect events from routine UPDATE/DELETE; a database administrator can still modify the file, so this is not a cryptographically tamper-proof log.

Use durable storage and tested backups for real records. Local files on an ephemeral hosted instance are insufficient for production retention. Multi-instance deployments require coordinated durable stores; this contribution targets one application instance with SQLite.

## Export contract

`reporting.public_report` is an explicit whitelist. Raw submissions, image paths, secrets and reviewer identity/history are excluded from the default public JSON/Markdown report. Case reports still contain extracted claims, source excerpts and source URLs. Full reviewer identity/history appears only in the authenticated review desk.

- `schema_version`: `1.0`.
- `confidence_note`: explicitly says the score is heuristic.
- `delivery_status`: always `not_sent`.
- `alert_export_allowed`: derived from approval status, a decided verdict and nonempty correction.
- Unsafe URL schemes and embedded credentials are removed from exported source links.
- Markdown escapes source text so it cannot inject active HTML or Markdown links.

Reports describe the gate result already recorded. They do not call the model, apply new thresholds or claim that a valid reference entails the associated sentence. A future delivery adapter must accept only approved reports, record idempotency/destination/delivery results, and never send merely because a report was downloaded.

## Validation and remaining release work

See [VALIDATION_REVIEW_WORKFLOW.md](VALIDATION_REVIEW_WORKFLOW.md) for exact local test results, the untouched-main comparison and outstanding limitations. The GitHub workflow exercises the offline contribution suite on pull requests and feature branches. It omits model packages because these tests stub retrieval; it is not a whole-system accuracy benchmark.

Before a real release: integrate the branch, configure and test OIDC in the target environment, provide the missing private corpus/fixtures, validate model/provider behavior on a held-out labelled set, visually inspect desktop/mobile in the deployment browser, and verify durable storage/restore. No accuracy improvement, completed live deployment or configured external delivery is claimed by this contribution.
