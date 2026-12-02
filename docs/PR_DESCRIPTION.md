# Make evidence assessment and human review traceable

Generated explanations could keep uncited sentences, and queue reviewers could approve a case without opening its full evidence. This contribution requires in-scope citations, derives corrections from the checked summary, exposes the existing gate's reasoning, and adds an authenticated evidence-first review desk for steps 8, 9, 10, 13, 14 and 15.

Reviews require an actor, rationale, inspected sources and a current case revision. An append-only SQLite journal records decisions and overrides; recoverable checkpoint/memory synchronization handles partial saves without duplicate additions. Reports distinguish provisional assessments from reviewed corrections and never claim an external message was sent.

The shared state, gate policy, provider gateway and root dependency pins are unchanged. Internal `apply_review` callers must adopt the stricter arguments. The optional legacy blocking terminal flow retains its previous behavior. Authlib is added through the review/app requirements includes; OIDC and an issuer/subject allowlist must be configured before using the shared desk.

Validation: The targeted offline tests pass, including Streamlit widget tests, concurrent reviewers, stale forms, invalid sources, expired identities, export safety and projection recovery. See [the validation record](VALIDATION_REVIEW_WORKFLOW.md) for current counts and the full-suite comparison. Live provider inference, deployment login and browser visual inspection remain release checks.

Design references: Student360, TaleTwinkle, CCS IIMB and the other four accessible personal repositories; documented with pinned commits in `docs/DESIGN_REFERENCES.md`.
