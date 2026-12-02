# Validation record — evidence review workflow

Validated on 2 December 2026 against upstream commit `9ce256341c63ca321b34af06667b918999480517`.

## Results

| Check | Observed result |
|---|---|
| Targeted contribution / integration / Streamlit suite | 108 passed |
| Full suite, modified branch | 18 failed, 439 passed, 3 deselected, 4 errors in 11.81s |
| Full suite, untouched upstream in a separate worktree | 18 failed, 402 passed, 3 deselected, 4 errors in 13.00s |
| New failing test IDs compared with upstream | None |
| Python compilation | Passed for `misinfo_agent` and `app` |
| Whitespace / patch check | `git diff --check` passed |
| Browser visual inspection | Not completed; browser connection did not become usable |
| GitHub Actions run | Workflow added; not run remotely because the branch is not pushed |
| Live inference / corpus accuracy / real OIDC callback | Not performed |

The full suite is **not green**. Matching the baseline failure set demonstrates no additional observed failures in this environment; it is not a production-readiness or accuracy claim.

## Environment

Python 3.12.16. Dependencies use the repository's pinned versions except that the offline test environment omitted `torch`, `sentence-transformers`, `transformers`, `tokenizers`, `huggingface_hub`, `hf-xet` and `safetensors`. The first full install attempted large CUDA dependencies and exceeded the cache filesystem capacity. Targeted tests stub retrieval and providers, so these model packages are unnecessary for that suite. The same reduced environment was used for both upstream and changed full-suite runs. Root requirements remain unchanged.

The missing corpus includes `data/raw/classified_v2.parquet`; other gitignored fixture/cache data are also unavailable. Existing failures also include the encoder-package import, the FAISS/NumPy parity check (missing `data/memory/emb.npy`) and a source-tier assertion. These require separate diagnosis with the team's intended data/runtime. No private data was fabricated to make tests pass.

## Reproduce the targeted suite

```bash
python -m pytest -q \
  tests/test_citation_contract.py tests/test_review_workflow.py tests/test_review_ui.py \
  tests/test_assess.py tests/test_graph.py tests/test_pending_reviews.py \
  tests/test_ui_components.py tests/test_contract.py tests/test_decide.py
```

The GitHub workflow builds the corresponding CPU-only offline test environment by filtering only the model packages listed above from the shared pins. Full application installs should follow the main setup guide, including model/data requirements.

## Behaviors exercised

- Drop uncited and cross-claim citations; retain citations at output word limits; derive correction wording from the checked true-version text.
- Preserve gate results/reasons and identify duplicate source groups in the display inventory without redeciding the verdict.
- Require stable reviewer identity, current revision, meaningful rationale, valid evidence IDs and explicit verdict overrides.
- Reject stale forms and a second simultaneous reviewer; preserve the original run's usage/latency.
- Clear rejected correction text; retain evidence-request cases in the queue.
- Keep immutable events, show saved decisions despite checkpoint failure, recover projections and avoid duplicate approved-memory rows after partial writes.
- Keep raw submissions/reviewer identity out of default reports, escape hostile Markdown/HTML and reject unsafe source URLs.
- Show the full case and prefilled correction in Streamlit; submit selected evidence/revision; suppress decision forms on completed cases; fail closed without authentication configuration.

The real-app Streamlit test restores the upstream app's process-wide demo flags afterward, so it does not contaminate graph/search tests.

## Unchanged failing tests in both full-suite runs

```text
ERROR tests/test_memory.py::test_date_before_removes_later_rows
ERROR tests/test_memory.py::test_domain_filter_returns_only_that_domain
ERROR tests/test_memory.py::test_exact_memory_claim_is_rank_one
ERROR tests/test_memory.py::test_unknown_domain_raises
FAILED tests/test_facts.py::test_registered_file_keeps_the_claim_date_recorded_in_the_csv
FAILED tests/test_gate.py::test_f01_true_count_is_not_refuted
FAILED tests/test_gate.py::test_stored_f01_is_not_false_and_f02_stays_refuted
FAILED tests/test_images.py::test_same_photo_paraphrased_caption_is_reused
FAILED tests/test_investigate.py::test_encoder_loads_once
FAILED tests/test_memory.py::test_faiss_and_numpy_return_the_same_ids
FAILED tests/test_prior_match.py::test_dates_are_compared_before_plain_numbers
FAILED tests/test_prior_match.py::test_extra_number_is_not_a_contradiction
FAILED tests/test_prior_match.py::test_five_lakh_matches_digit_lakh
FAILED tests/test_prior_match.py::test_hindu_manager_is_never_exact
FAILED tests/test_prior_match.py::test_lemon_cancer_swap_is_never_exact
FAILED tests/test_prior_match.py::test_llm_veto_does_not_run_unless_the_pair_is_exact
FAILED tests/test_prior_match.py::test_percent_is_one_value_and_blocks_exact
FAILED tests/test_prior_match.py::test_picture_claim_is_never_exact_from_text_alone
FAILED tests/test_prior_match.py::test_rupee_amount_conflict_is_never_exact
FAILED tests/test_prior_match.py::test_sri_lanka_phrase_still_matches_when_wording_is_not_locked
FAILED tests/test_prior_match.py::test_sri_lanka_versus_india_blocks_exact
FAILED tests/test_rsp_tiers.py::test_rsp_and_curated_tiers
```

## Initial handoff status

At initial validation, no upstream branch, PR or live deployment had been created because the connected GitHub account had only read access. Write access was subsequently granted; this contribution is being published as a feature branch and PR. No live deployment is included. The handoff package includes a patch against the base commit and full tracked source; it contains no data directory, credentials or virtual environment. An authorized maintainer can apply the patch and open the feature PR. Test OIDC login, desktop/mobile visuals, provider behavior and backup recovery in the destination environment before release.
