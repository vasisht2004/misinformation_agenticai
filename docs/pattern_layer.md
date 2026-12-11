# Pattern layer

## Report

Tightness cutoff **0.8118823230670354**. **396 of 910** families pass (median member-to-centroid cosine on the original 1024-d vectors is at least the cutoff). All 5 audited mixed families fall below it (557, 723, 108, 787, 747). 12 of the 15 audited single-story families stay at or above it. The three that fall below are 270 (median 0.784, the borderline Pfizer/Bourla family), 452 (0.712), and 119 (0.757). The cutoff is family 695's own median, the loosest audited single-story family that still passes. `data/patterns/family_tightness.csv` has every family. `family_meta.json` stores `tightness_cutoff`, `tightness_how`, and `n_families_passing_tightness`.

A matched family adds **4** to the raw reach sum (`REACH_FAMILY_HITS`), the same amount as WhatsApp's "Forwarded many times", and the existing log cap of 20 still applies. The archived family size is not added. `scripts/priority_sensitivity.py` on the three fixtures (none of them has a family) is unchanged:

```
base
  garlic forward           High   0.737
  calm sports rumour       Low    0.117
  quiet new health claim   Medium 0.530

harm       +20%     1    quiet new health claim
every other ±20%     0
```

The 26-claim cache-only rerun is in `data/eval/patterns_check/`. No Tavily call and no Gemini call. Verdict and gate match the post-16 file on **25 of 26**.

- `90aad4c39280` is one of those 25. Verdict False on both. The route is `reuse_prior`, so the gate box wrote no decision. The post-16 file stored that as an empty gate. This run's state has no gate key. The card's sufficiency line says "not_run" only as the fallback for a missing key.
- `23bf697131b4` (Banana Sport sunscreen) was not re-derived. Two of its four searches were absent from the search cache, the stance prompt was absent from the LLM cache, and the run stopped there. The post-16 verdict remains Unverifiable, gate insufficient. It is not counted as a match.

Of the 25 completed cards: **3** got a family (`f13`, `f14`, `0179258fa67c`), **0** got a photo hint, **2** got a warning-sign span (`f09`, `f12`, both the submitted word "RBI").

Three sections, as the card printed them:

**f14** — "Chandrayaan-3 landed on the Moon in 2019." Verdict stayed False.

> Why this looks suspicious
> Miracle or absolute claim
> Recurring rumour: 'Videos capture space views from Chandrayaan-3' — fact-checked 91 times since 2019
> Past cases were mostly Out of context (78%)
> newsmeter, 2023-08-08
> newsmeter, 2023-08-25
> These are warning signs from past fact-checks, not the verdict.

**0179258fa67c** — the Indian-pilots claim. Verdict stayed Unverifiable.

> Why this looks suspicious
> Fear or outrage
> Unverifiable source
> Recurring rumour: 'clogged chicago cabin dirty toilets haj' — fact-checked 16 times since 2019
> Past cases were mostly Out of context (93.8%)
> PTI, 2025-03-11
> WebQoof, 2020-05-10
> These are warning signs from past fact-checks, not the verdict.

**f09** — "RBI announced the withdrawal of ₹2,000 notes from circulation in May 2023." Verdict stayed True.

> Why this looks suspicious
> RBI: "RBI"
> Fake or vague authority
> These are warning signs from past fact-checks, not the verdict.

Pytest: **523 passed, 3 deselected**. The browser showed the f14 card and the pilots card. The PTI link opened in a new tab. The Streamlit server was stopped.

## Choices

The cutoff maximises `(mixed families strictly below) / 5 + (single-story families at or above) / 15` over the 20 audited medians and the midpoint between each consecutive pair. A tie takes the higher cutoff, so a family only as tight as a mixed one stays hidden. A family passes when its median is greater than or equal to the cutoff. The cosine is `dot(member, centroid) / ||member||` on the saved 1024-d vectors. Noise rows (family id −1) are skipped. This mode does not refit UMAP or HDBSCAN and does not call a model.

`REACH_FAMILY_HITS = 4` because a tight family is evidence the story is already circulating, on the same scale as a viral WhatsApp label. Adding the raw size (up to 469) would push `log1p` past `REACH_LOG_CAP` and pin reach at 1, which would drown harm. A family that fails the tightness cutoff is never written onto the state, so it adds nothing. The three sensitivity fixtures have no `patterns.family`, so their bands do not move.

The photo hint is shown only when the trick model's top class, in `classes_` order (the column order of `predict_proba`, not the prompt order), is exactly "Out of context" and the probability is at least `chosen_threshold` in `trick_meta.json` (0.65). Every other class is dropped.

The card quotes style spans from the raw message and lists extract's red-flag labels. Caps, exclamation marks, and emoji are included only when they cross the same bars `alarm_style` already uses. The two past fact-checks are links (site and date, new tab). `true_version` is kept on the dict and is not printed as a sentence, so the section cannot be read as the verdict. The section is omitted when there is no span, no red flag, no family, and no photo hint.

Box 5 embeds the claim once and passes that vector to search and to the pattern layer. The vector is not stored. `PATTERNS_ENABLED` defaults to True. Off, or any missing file under `data/patterns`, leaves `patterns` empty, logs one warning, and the rest of the check still runs. The verdict, the gate, and the confidence score do not read `patterns` or the flag. Priority reads it only for the reach term.

The manipulation-type share is the fraction of that family's archive rows whose `manipulation_type` equals the summary's top label. The count reads that one column of `meta.parquet`. The article body is not read.

A family with a Gemini name is still quoted as that title. A keyword name is not: the card says `Recurring rumour like: "<closest member claim>"`, using the archive wording nearest this claim. Named offices (RBI, a ministry, a court) are no longer warning-sign spans. Only a vague phrase such as "doctors say" or "according to reports" is. The warning level that uses this layer is separate from the verdict and is described in `docs/warning_level.md`.
