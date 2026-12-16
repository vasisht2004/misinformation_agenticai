# Warning level

## Report

Cache-only. `SEARCH_CACHE_ONLY=1`. Live Gemini and live Tavily were blocked. A cache miss stops the claim. No True fact scores High.

The 16 established facts and the 10 blocked claims were re-run into `data/eval/warning_check/`. **25 of 26 completed. Verdict and gate match `data/eval/post16_fix_check` on all 25.** `90aad4c39280` is one of them: verdict False on both. The route is a reused prior, so the gold file has an empty gate and this card says `not_run`. Those are the same outcome. `23bf697131b4` (Banana Sport sunscreen) did not complete. The stance prompt is not in the LLM cache, the tripwire stopped the run, and no live call was made. It is the same claim the pattern-layer rerun could not replay. Searches that did run were cached (`searches_live` 0).

One point change, made because a true fact scored High before it. **f13**, "Chandrayaan-3 landed near the Moon's south pole in August 2023", is gold True. It is only similar to a newschecker false claim, and it sits in the Chandrayaan family (91 fact-checks since 2019). The first draft scored that as 3 + 2 + 1 = 6, High. A similar false match is now **2**, still Medium on its own. The extra point for three or more years is not added when the archive match already scored, because on f13 those are the same cluster of fact-checks. f13 is now **4, Medium**. A long family with no archive hit is still 3. An exact false match is still 4. No gold-True fact is High after that change. f09, also gold True, is Medium 2 from a similar false hit and nothing else.

Verdict × warning level, 25 completed claims:

| Verdict | High | Medium | Low |
|---|---|---|---|
| False | 1 | 2 | 5 |
| True | 0 | 2 | 2 |
| Unverifiable | 2 | 3 | 8 |

Every completed claim:

| Id | Claim | Verdict | Level | Points | Reasons |
|---|---|---|---|---|---|
| f01 | India has 28 states and 8 union territories. | Unverifiable | Low | 0 | — |
| f02 | India has 29 states in total. | False | Low | 0 | — |
| f03 | The Reserve Bank of India was established in 1935. | True | Low | 0 | — |
| f04 | The Reserve Bank of India was established in 1947. | False | Low | 0 | — |
| f05 | The Constitution of India came into effect on 26 January 1950. | Unverifiable | Low | 0 | — |
| f06 | The Constitution of India came into effect on 15 August 1947. | False | Low | 0 | — |
| f07 | An Aadhaar number has 12 digits. | True | Low | 0 | — |
| f08 | An Aadhaar number has 16 digits. | False | Low | 0 | — |
| f09 | RBI announced the withdrawal of ₹2,000 notes from circulation in May 2023. | True | Medium | 2 | On the same topic as a claim fact-checked as false by vishvas in 2022 |
| f10 | The ₹2,000 note was first introduced in 2010. | False | Medium | 2 | On the same topic as a claim fact-checked as false by boom in 2019 |
| f11 | UPI was launched by NPCI in 2016. | Unverifiable | Low | 0 | — |
| f12 | UPI was launched by the RBI in 2010. | Unverifiable | Low | 0 | — |
| f13 | Chandrayaan-3 landed near the Moon's south pole in August 2023. | True | Medium | 4 | On the same topic as a claim fact-checked as false by newschecker in 2023. Part of a rumour storyline fact-checked 91 times since 2019 |
| f14 | Chandrayaan-3 landed on the Moon in 2019. | False | High | 5 | On the same topic as a claim fact-checked as false by newsmeter in 2023. Part of a rumour storyline fact-checked 91 times since 2019. Uses miracle or absolute claim |
| f15 | Hindi and English are the official languages of the Union government. | Unverifiable | Low | 0 | — |
| f16 | Sanskrit is an official language of the Union government alongside Hindi. | False | Low | 1 | Uses miracle or absolute claim |
| fcaebc7ad5f3 | The Kerala High Court protected a man named Farman from arrest under the POCSO Act… | Unverifiable | Medium | 2 | Uses sensational style and emotional appeal |
| 20eb7385815d | Turkey issued an 18-hour ultimatum to the Indian warship INS Trikhand… | Unverifiable | Medium | 2 | Uses urgency and sensational style |
| 0179258fa67c | International passengers have started refusing to sit in aircraft flown by Indian pilots… | Unverifiable | High | 5 | Part of a rumour storyline fact-checked 16 times since 2019. Uses fear or outrage and unverifiable source |
| e2230f5774ce | Astronomer CEO Andy Byron issued an apology letter blaming the Coldplay band… | Unverifiable | Low | 1 | Uses sensational style |
| 90aad4c39280 | The Reserve Bank of India has ordered all banks in India to remain closed on every Saturday… | False | Medium | 4 | Very similar to a claim fact-checked as false by factly in 2025 |
| 23bf697131b4 | Banana Sport SPF 50 sunscreen… | — | — | — | Did not complete. Cache miss. No live call. |
| dcd1974edddc | The PMO of India has introduced a dedicated hotline (9851145045)… | Unverifiable | High | 5 | Uses request for personal data or payment and suspicious link or contact. On the same topic as a claim fact-checked as false by newschecker in 2025 |
| 6486a37086dc | Sanghi Prince was detained for criticising Udhayanidhi Stalin in a video. | Unverifiable | Medium | 2 | Uses fear or outrage and sensational style |
| 2dcc928eca48 | Instagram lets users see who rewatched their Stories through a new feature. | Unverifiable | Low | 0 | — |
| 696649af5065 | Domino's is officially launching a KitKat pizza. | Unverifiable | Low | 0 | — |

`90aad4c39280` is 4 points because the archive match is exact, so its reason stays "Very similar to a claim fact-checked as false by factly in 2025". A similar match says "On the same topic as" that fact-check.

The card check used three recorded fixtures. The True card (`?fixture=true`) has a High band and a warning-sign block stored on it, and the page does not show them. The Misleading card shows Warning level: Medium, two reasons, and "See the warning signs". The Unverifiable card shows Warning level: Low, the "doctors say" span, and a keyword storyline that quotes the closest member claim. The server was stopped after that.

Pytest: **531 passed, 3 deselected**.

## Method

The band is computed at the end of box 6, once `match_type` exists, and stored at `patterns["warning"]` as `{level, points, reasons}`. There is no new state key. Family and the photo hint are copied through, because that return replaces the `patterns` dict.

Reasons are the groups that scored, sorted by points, at most three. The wording group is capped at 3. High is 5 or more. Medium is 2, 3, or 4. Low is 0 or 1.

The card, the History card, and the downloadable report show the band only for False, Misleading, and Unverifiable. True and Other hide the band and the warning-sign details, including the chip row. The review queue's case selector still puts the level on each row that has one, so a reviewer can see the number without the result card looking suspicious under a true claim.

A named office is not a warning sign. Ingest records only vague phrases: "doctors say", "scientists say", "experts say", "sources said", "government sources", "officials said", "a study shows", "according to reports", with say/said/claim and report/reports as the same phrase. Extract still stores whatever red-flag list it built, including a model label of "Fake or vague authority". The card prints that label only when one of those phrases is in the message.

A family with a Gemini name is quoted as that title. A keyword name is not a sentence, so the card says `Recurring rumour like: "<closest member claim>"`. The closest claim is the archive wording nearest this submission. The centroid's example is the fallback when that row cannot be read.

## Points

| Group | Points | Reason |
|---|---|---|
| Exact archive match, verdict False or Misleading | 4 | Very similar to a claim fact-checked as false by \<site\> in \<year\> |
| Similar archive match (cosine ≥ `TAU_LOW`), verdict False or Misleading | 2 | On the same topic as a claim fact-checked as false by \<site\> in \<year\> |
| Tight family | 2 | Part of a rumour storyline fact-checked \<size\> times since \<first_year\> |
| That family spans 3 or more years, and the archive match did not already score | +1 | Same sentence |
| Photo hint | 2 | Looks like an old photo or video reused |
| Each other wording sign | 1 | Uses \<sign\> and \<sign\> (at most two names, lower case) |
| Free money or guaranteed returns, Request for personal data or payment, Suspicious link or contact | 2 each | Same sentence |
| Wording group | capped at 3 | — |

A True archive row adds nothing. A match box 6 called "none" adds nothing. A missing `data/patterns` directory leaves the family and the photo hint empty. The level is then whatever the archive match and the wording add.

## Why it is separate from the verdict

The verdict is what the evidence supports. This band is how the message is built and whether a past fact-check was about something close. A true RBI notice can share wording with an old false rumour. A false claim can be written in a calm sentence. Reading the band inside the gate, the confidence score, or decide would let a banner word, or a nearby false fact-check, change the verdict. Those boxes do not read `patterns["warning"]`. Priority still reads a matched family, and only as the reach term it already had. It does not read the band.

## Sanity

No gold-True fact is High. f09 is Medium from one similar false hit. f13 is Medium after the point change above. The other gold-True facts are Low, including the ones whose system verdict is Unverifiable.

Of the 25 completed claims, verdict and gate match the post-16 file. The one claim that did not complete is the Banana Sport cache miss.

## Choices

Similar is 2 rather than 3, and the year bonus is not stacked on an archive hit, because f13 was High. Both changes are recorded above. An exact archive match says "Very similar to" the fact-check. A similar match says "On the same topic as" it. A wording reason names at most two signs in lower case, joined with "and". The photo reason is the short line. The expander still uses the longer Google Lens tip.

The "mostly this trick" line stays inside the expander, under the storyline. It is not a reason and it is not the verdict.

`23bf697131b4` is reported as incomplete rather than forced through a live call.
