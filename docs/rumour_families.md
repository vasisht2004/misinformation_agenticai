# Rumour families

## Report

- Runtime: 984.5 s for the completed run (clustering 5.4 s, naming 978.2 s). It reused the UMAP layout, which had been fit in 54.9 s. An earlier process was interrupted after that fit and before naming finished; this run did not fit UMAP again.
- Families: 910. Unclustered: 32.00% (16672 of 52099). Largest family: 469 (0.90% of claims).
- Gemini calls used: 92 (non-cached call_structured invocations; 82 succeeded, 10 failed, 8 cache hits, 35 schema retries on top). Named 90 of 100 targeted families. Quota stop: no.
- Top 10 families by comeback years (n_distinct_years, the number of distinct calendar years the family was fact-checked):
  1. Public attacks BJP leaders in India — size 456, 2017–2026 (10), Politics & elections, Out of context.
  2. Yogi Adityanath involved in political controversies — size 300, 2017–2026 (10), Politics & elections, Out of context.
  3. Amit Shah remarks on various issues — size 233, 2017–2026 (10), Politics & elections, Out of context.
  4. Muslim man marries his own daughter — size 229, 2017–2026 (10), Society & other, Out of context.
  5. Visuals of Ayodhya Ram Mandir — size 184, 2017–2026 (10), Religion & communal, Out of context.
  6. kidnapping child organ kidnappers kidnapped kidnap — size 166, 2017–2026 (10), Crime & law, Out of context.
  7. Massive cash seized from politician — size 131, 2017–2026 (10), Politics & elections, Out of context.
  8. Poor condition of government school classrooms — size 124, 2017–2026 (10), Politics & elections, Out of context.
  9. Damaged roads and potholes in India — size 102, 2017–2026 (10), Politics & elections, Out of context.
  10. Muslim population growth and demographic overtake — size 99, 2017–2026 (10), Religion & communal, Out of context.
- Tests: `tests/test_families.py` 14 passed. Full suite 515 passed, 3 deselected (live tests, skipped by default).
- Failures: no quota stop, and UMAP did not fall back to PCA. The 15/5 HDBSCAN fit was inside both caps, so the 10/3 fit was not run. 10 of the 100 naming calls still failed the schema after retries; those families kept their keyword names. 8 of the 100 answers were cache hits from the interrupted first attempt, and 92 were new `call_structured` invocations (82 succeeded, 10 failed), plus 35 schema retries inside those invocations.
- Human check of the 20 random families: 15 of 20 (75%) are one storyline. Mixed: 557 (airspace), 723 (Rahul Gandhi, two stories), 108 (Starbucks), 787 (Qutub Minar), 747 (skeletons). Borderline yes: 270, 425, 802.

Labels on domain and manipulation type are Gemini-made (Prompt A) and not yet human-validated. A family name is a title for a storyline, not a verdict.

## Choices

**No article body, no pairwise matrix.** The read is limited to COLUMNS. The body is not a feature of the storyline, and it is large. Cosines are only member-to-own-centroid on the original vectors. A 52,099 by 52,099 matrix is not built.

**UMAP, then PCA if it cannot finish.** The layout is 10 dimensions, cosine, 15 neighbours, min_dist 0, seed 42. min_dist 0 packs similar claims so a density cluster can see one story. n_jobs is 1 because a fixed seed is not stable across threads, and this UMAP forces a single job when a seed is set. umap-learn 0.6 warns that an unset compatibility_layout will switch to a new optimiser later, so the fit pins compatibility_layout=True, which is the legacy pipeline this version already ran. The fit runs in a child process. If that child is still alive after 25 minutes, or it errors, or umap-learn cannot be imported, the parent terminates it and fits a 64-d randomized PCA with seed 42. The child does not call Gemini.

**One BLAS thread for the heavy fit.** Another agent is using this same checkout. The child inherits OMP, OpenBLAS, MKL, vecLib and Numba thread caps of 1, set in the parent before the process starts so they apply before the child imports NumPy. PCA and HDBSCAN in the parent run under threadpoolctl's limit of 1 for the same reason. The labels do not depend on using every core.

**HDBSCAN uses Euclidean distance on the layout.** UMAP already turned cosine neighbourhoods into a Euclidean picture. Clustering that picture with cosine would measure a different distance from the one the layout was drawn with. The task says to cluster the reduced vectors and does not name another metric, so this is sklearn's Euclidean default. Excess of mass (eom) stays on: leaf mode would split one story into wording variants. copy=True is set explicitly because sklearn 1.9 warns that the default flips from False to True in 1.10, and the reduced matrix is small.

**A single cluster is allowed.** sklearn's default refuses to emit one cluster and labels every row -1. That would hide a collapsed layout from the 10% rule and would also fail the synthetic check (one tight family, one outlier). allow_single_cluster only matters when the condensed tree has a single cluster. It does not glue separate families together when more than one exists.

**When the second fit runs, and which one is kept.** The first fit is min_cluster_size 15 and min_samples 5. The second fit (10 and 3) runs only if more than 60% of claims are -1 or one family holds more than 10% of claims. A run inside both caps beats a run outside them. Otherwise the lower score wins: unclustered fraction, plus how far the largest family's share sits over 10% (zero when it does not). A tie goes to more families, then to the 15/5 fit, which is the setting the task asked for.

**Keywords are class-based TF-IDF.** score(word, family) = (count in the family / kept tokens in the family) * log(1 + A / count in the archive). A is the mean number of kept tokens per family. The archive count includes claims left at -1, so a word that is common in the unclustered mass is not distinctive either. This is c-TF-IDF: frequent here, rare in the rest. A word in only one claim is dropped (min_df 2); it cannot be a recurring story. Equal scores break alphabetically so the keyword name does not depend on hash order. Tokens are ASCII letters and digits of length at least 2, which matches an English archive and keeps a number such as 500.

**Ties in the label mode, and what a year is.** Top domain and top manipulation type are the most common label. A tie uses alphabetical order so the winner does not depend on which row came first in the parquet. manipulation_type is the trick in the tables. Years come from the year column. A missing year is parsed from date, and only then. Both labels were made by Gemini with Prompt A and are not human-validated.

**Examples are the centre, not the edge.** The claims shown for a family are the ones closest to its centroid, cosine on the original vectors, duplicate wording skipped. The name prompt gets up to 8. The random audit gets 5. A random member can be a claim HDBSCAN glued on at the fringe, which would not tell us whether the centre is one story. The centroid is the unit-length mean of the members' original vectors, not a centre in the 10-d layout: a new query is a 1024-d embedding, and a 10-d point cannot be compared with it.

**Who gets a model name.** The 100 largest families, smaller family id first on a size tie, each get one llm.call_structured call. The cache stays on, temperature is 0, purpose is family_name, prompt version is family_name_v1. A name longer than 6 words, or a name that uses a verdict word as a whole word, fails Pydantic and the gateway retries. If it still fails, the keyword name stays. A quota error stops the loop; later families keep keyword names. Families outside the top 100 are not sent. Keyword names are the top c-TF-IDF tokens joined, at most 6, lower case, because they are extracted words and not a sentence.

**Comeback years and the random sample.** Comeback years means n_distinct_years: how many distinct calendar years the family was fact-checked in. The archive does not record a gap detector, and a story that returns in a later year is what that count measures. Ties break by larger size, then smaller family id. The 20 random families are a NumPy Generator seeded with 7, drawn without replacement from the sorted family ids, so the draw depends on the seed and the id set rather than on dict order.

**What is saved, and when a layout is reused.** family ids are HDBSCAN's labels. -1 means no family. Centroid row i is family_centroids_ids.json[i], family ids ascending. claim_families.parquet stays in archive row order so it stays aligned with emb.npy. If family_reduced.npy and family_reduction.json match this version, the row count and the embedding file size, a later run reuses that layout. Delete those two files to fit again. Nothing under data/ is committed.

## Method

The input is `data/memory/emb.npy`, unit-length BGE-M3 vectors, row-aligned with `data/memory/meta.parquet`. The vectors are reduced, then clustered with `sklearn.cluster.HDBSCAN`. Each family is summarised from its members: size, years, sites, the most common domain, the most common manipulation type, six c-TF-IDF keywords, and the claims closest to the centroid. The centroid is the unit-length mean of the members' original 1024-d vectors. The 100 largest families are named with `misinfo_agent/prompts/family_name_v1.txt` through `llm.call_structured`. Every other family keeps the keyword name.

The match threshold for the app is in `data/patterns/family_meta.json`.

For every claim HDBSCAN assigned to a family, take the cosine between its original 1024-d vector and that family's unit-length centroid (the L2-normalised mean of the members' original vectors). member cosine = dot(member, centroid) / ||member||, because the centroid is stored unit-length and a drifted archive row is not treated as unit without checking. The threshold is NumPy's linear 10th percentile of those cosines. Claims labelled -1 are excluded: they have no centroid. One number, not one per family, because the app needs a single match cutoff.

## Parameters

- Reduction: umap. Parameters: `{"n_components": 10, "metric": "cosine", "n_neighbors": 15, "min_dist": 0.0, "random_state": 42, "n_jobs": 1, "compatibility_layout": true}`.
- Reduction runtime: 54.9 s. Reused from disk: True.
- UMAP package: 0.6.0. scikit-learn: 1.9.1. numpy: 2.5.4.
- HDBSCAN: Euclidean, cluster_selection_method eom, allow_single_cluster True, copy True, n_jobs 1. First fit min_cluster_size 15, min_samples 5. Retry, only if a cap is missed: min_cluster_size 10, min_samples 3.
- Claims read: 52099. Embedding shape: [52099, 1024].
- Years filled from date: 0. Years still missing: 0.
- Norm drift recorded for the saved centroids (max |‖c‖ − 1|): 2.220446049250313e-16.

## Clustering runs

- min_cluster_size 15, min_samples 5: 910 families, 32.00% unclustered, largest 469 (0.90%), score 0.320006, within caps: True, runtime 5.4 s.
- Kept: primary.

## Gemini

Targeted 100 families (limit 100). Gemini calls used: 92. This count is call_structured invocations that were not cache hits, successes and failures together. Schema retries (35) are extra attempts inside those invocations and are not a second family. Cache hits: 8. Names accepted: 90. Prompts with fewer than 8 distinct claims: 0. Quota stop: no.

Calls that did not produce a name:

- family 189: family_name: output did not match the schema
- family 867: family_name: output did not match the schema
- family 657: family_name: output did not match the schema
- family 583: family_name: output did not match the schema
- family 309: family_name: output did not match the schema
- family 239: family_name: output did not match the schema
- family 212: family_name: output did not match the schema
- family 873: family_name: output did not match the schema
- family 479: family_name: output did not match the schema
- family 812: family_name: output did not match the schema

## Top 20 families by distinct years

Comeback years is n_distinct_years. Top trick is manipulation_type.

| rank | family_id | name | size | years | top domain | top trick |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 830 | Public attacks BJP leaders in India | 456 | 2017–2026 (10) | Politics & elections | Out of context |
| 2 | 463 | Yogi Adityanath involved in political controversies | 300 | 2017–2026 (10) | Politics & elections | Out of context |
| 3 | 546 | Amit Shah remarks on various issues | 233 | 2017–2026 (10) | Politics & elections | Out of context |
| 4 | 880 | Muslim man marries his own daughter | 229 | 2017–2026 (10) | Society & other | Out of context |
| 5 | 704 | Visuals of Ayodhya Ram Mandir | 184 | 2017–2026 (10) | Religion & communal | Out of context |
| 6 | 867 | kidnapping child organ kidnappers kidnapped kidnap | 166 | 2017–2026 (10) | Crime & law | Out of context |
| 7 | 329 | Massive cash seized from politician | 131 | 2017–2026 (10) | Politics & elections | Out of context |
| 8 | 357 | Poor condition of government school classrooms | 124 | 2017–2026 (10) | Politics & elections | Out of context |
| 9 | 769 | Damaged roads and potholes in India | 102 | 2017–2026 (10) | Politics & elections | Out of context |
| 10 | 364 | Muslim population growth and demographic overtake | 99 | 2017–2026 (10) | Religion & communal | Out of context |
| 11 | 523 | New government taxes on common services | 94 | 2017–2026 (10) | Finance & scams | Out of context |
| 12 | 873 | bengal cattle west traders nadia cows | 94 | 2017–2026 (10) | Religion & communal | Out of context |
| 13 | 711 | Rahul Gandhi photographed with family members | 92 | 2017–2026 (10) | Politics & elections | Out of context |
| 14 | 75 | West Bengal CM Mamata Banerjee actions | 89 | 2017–2026 (10) | Politics & elections | Edited or doctored |
| 15 | 231 | Factories produce artificial and plastic foods | 87 | 2017–2026 (10) | Society & other | Out of context |
| 16 | 549 | Reserve Bank of India currency changes | 82 | 2017–2026 (10) | Finance & scams | Fabricated |
| 17 | 762 | Photographs of unusual animals and formations | 76 | 2017–2026 (10) | Science & technology | Out of context |
| 18 | 503 | India's economic ranking and growth | 73 | 2017–2026 (10) | Finance & scams | Misleading statistic |
| 19 | 69 | claims various including circulating ai regarding | 63 | 2017–2026 (10) | Politics & elections | Out of context |
| 20 | 487 | since 2014 single past riot riots | 53 | 2017–2026 (10) | Politics & elections | Fabricated |

## 20 random families

Drawn with `numpy.random.default_rng(7)` from the sorted family ids, without replacement. 20 families are listed. The five claims are the five distinct wordings closest to the family centroid. The last column is a human check.

**Result: 15 of 20 random families (75%) contain one storyline.** Mixed families: 557 (airspace), 723 (Rahul Gandhi, two stories), 108 (Starbucks), 787 (Qutub Minar), 747 (skeletons). Borderline yes: 270, 425, 802.

| family_id | name | size | example claim | One storyline? (yes/no) |
| --- | --- | --- | --- | --- |
| 270 | bourla albert pfizer ceo rady fraud | 21 | Pfizer CEO Albert Bourla was arrested by the FBI and charged with fraud on 05 November 2021. | yes |
| 270 | bourla albert pfizer ceo rady fraud | 21 | Pfizer CEO Albert Bourla was arrested by the FBI for fraud regarding the COVID-19 vaccine. | yes |
| 270 | bourla albert pfizer ceo rady fraud | 21 | Pfizer CEO Albert Bourla was arrested by the FBI on charges of fraud. | yes |
| 270 | bourla albert pfizer ceo rady fraud | 21 | Pfizer CEO Albert Bourla was arrested by the FBI on multiple counts of fraud. | yes |
| 270 | bourla albert pfizer ceo rady fraud | 21 | Pfizer CEO Albert Bourla stated that the company aims to reduce the world's population by half by 2023. | yes |
| 841 | namaz agra notices offering rampur meerut | 18 | Video shows Uttar Pradesh police taking strict action against Muslims for offering namaz on roads. | yes |
| 841 | namaz agra notices offering rampur meerut | 18 | Visuals show Uttar Pradesh police lathi-charging a crowd for offering namaz on the road. | yes |
| 841 | namaz agra notices offering rampur meerut | 18 | Video shows Uttar Pradesh police beating people offering namaz on roads. | yes |
| 841 | namaz agra notices offering rampur meerut | 18 | Video shows police in Uttar Pradesh lathi-charging a crowd offering namaz on the road. | yes |
| 841 | namaz agra notices offering rampur meerut | 18 | Video shows people getting punished for offering Namaz on the road in Uttar Pradesh. | yes |
| 557 | flights airspace trade hilsa supply bhutan | 46 | Bangladesh has closed its airspace for India. | no |
| 557 | flights airspace trade hilsa supply bhutan | 46 | Air India has cancelled all international flights due to fuel shortages. | no |
| 557 | flights airspace trade hilsa supply bhutan | 46 | Bangladesh has closed its airspace to Indian aircraft in response to escalating tensions between India and Pakistan. | no |
| 557 | flights airspace trade hilsa supply bhutan | 46 | India refused to grant airspace to Pakistan for humanitarian aid flights to Sri Lanka for flood relief. | no |
| 557 | flights airspace trade hilsa supply bhutan | 46 | India refused to grant airspace to Pakistan for humanitarian aid flights headed to Sri Lanka. | no |
| 610 | hope york times editor page published | 50 | The New York Times published a front-page article praising Prime Minister Narendra Modi as the 'Last, Best Hope of Earth'. | yes |
| 610 | hope york times editor page published | 50 | The New York Times published a front-page article praising Prime Minister Narendra Modi. | yes |
| 610 | hope york times editor page published | 50 | The New York Times published a front-page article praising Prime Minister Narendra Modi during his US visit, calling him the 'Last, Best Hope of Earth'. | yes |
| 610 | hope york times editor page published | 50 | The New York Times published a front-page article calling Narendra Modi the 'Last, Best Hope Of Earth'. | yes |
| 610 | hope york times editor page published | 50 | The New York Times published a cover page featuring Prime Minister Narendra Modi calling him the 'Last, Best Hope of Earth'. | yes |
| 452 | adani railways group sold trains privatised | 49 | Indian Railways has been sold or taken over by the Adani Group. | yes |
| 452 | adani railways group sold trains privatised | 49 | Indian Railways has been taken over by the Adani Group. | yes |
| 452 | adani railways group sold trains privatised | 49 | The Indian government has sold the railways to the Adani Group. | yes |
| 452 | adani railways group sold trains privatised | 49 | Indian Railways is being sold to the Adani Group and its name is being changed to Adani Railways. | yes |
| 452 | adani railways group sold trains privatised | 49 | Trains owned by Indian Railways have been sold to Adani. | yes |
| 202 | martyred innocent kashmiri kulgam youths search | 23 | Indian forces martyred two innocent Kashmiri youths during a search operation in Kupwara. | yes |
| 202 | martyred innocent kashmiri kulgam youths search | 23 | Indian troops martyred two innocent Kashmiri youth in a staged encounter in Kathua. | yes |
| 202 | martyred innocent kashmiri kulgam youths search | 23 | Indian forces have martyred 5 innocent Kashmiri youth in Kulgam. | yes |
| 202 | martyred innocent kashmiri kulgam youths search | 23 | Indian troops martyred three innocent Kashmiri youth in Kupwara district in an act of state terrorism. | yes |
| 202 | martyred innocent kashmiri kulgam youths search | 23 | Indian troops have martyred an innocent Kashmiri youth in Srinagar, Jammu and Kashmir in a fake encounter. | yes |
| 723 | drama rath pausing jagannath yatra puri | 24 | The video shows Rahul Gandhi saying Bharat Jodo Yatra will stop when it stops working. | no |
| 723 | drama rath pausing jagannath yatra puri | 24 | Rahul Gandhi said he will stop Bharat Jodo Yatra when it does not work. | no |
| 723 | drama rath pausing jagannath yatra puri | 24 | Rahul Gandhi said he would stop the Bharat Jodo Yatra if it didn't work. | no |
| 723 | drama rath pausing jagannath yatra puri | 24 | The viral video shows Rahul Gandhi calling the Rath Yatra in Puri, Odisha a "drama," suggesting he insulted the religious tradition. | no |
| 723 | drama rath pausing jagannath yatra puri | 24 | Rahul Gandhi referred to the Puri Jagannath Rath Yatra as a 'drama' and insulted devotees. | no |
| 49 | agnipath scheme secunderabad agneepath aspirant protestor | 30 | Video shows protests against the Agnipath military recruitment scheme. | yes |
| 49 | agnipath scheme secunderabad agneepath aspirant protestor | 30 | Video shows protests over the Agnipath military recruitment scheme in India. | yes |
| 49 | agnipath scheme secunderabad agneepath aspirant protestor | 30 | Video shows an army aspirant attacking the police in Bihar during protests against the Agnipath scheme. | yes |
| 49 | agnipath scheme secunderabad agneepath aspirant protestor | 30 | Video shows an army aspirant attacking Bihar Police during protests against the Agnipath scheme. | yes |
| 49 | agnipath scheme secunderabad agneepath aspirant protestor | 30 | Video shows protests in Delhi against the Agnipath scheme. | yes |
| 425 | dip holy mela sangam kumbh dimple | 27 | Images show Samajwadi Party leader Akhilesh Yadav taking a holy dip at the Maha Kumbh Mela 2025 in Prayagraj. | yes |
| 425 | dip holy mela sangam kumbh dimple | 27 | Video shows Samajwadi Party leader Dimple Yadav taking a holy dip at the 2025 Maha Kumbh Mela. | yes |
| 425 | dip holy mela sangam kumbh dimple | 27 | Video shows Samajwadi Party leader Dimple Yadav taking a holy dip at the 2025 Prayagraj Kumbh Mela. | yes |
| 425 | dip holy mela sangam kumbh dimple | 27 | Photo shows actor Prakash Raj taking a holy dip at the ongoing Maha Kumbh Mela in Prayagraj. | yes |
| 425 | dip holy mela sangam kumbh dimple | 27 | Video shows Dimple Yadav taking a holy bath at the 2025 Maha Kumbh Mela in Prayagraj. | yes |
| 256 | tejas airshow jet drill sengupta wartime | 20 | Video shows the exact moment an Indian Air Force Tejas fighter jet crashed at the Dubai Airshow. | yes |
| 256 | tejas airshow jet drill sengupta wartime | 20 | Video shows the actual crash of the Indian Air Force Tejas fighter jet during the Dubai Airshow. | yes |
| 256 | tejas airshow jet drill sengupta wartime | 20 | Video shows the moment the Indian Air Force's Tejas jet crashed during its display at the Dubai Airshow on November 21. | yes |
| 256 | tejas airshow jet drill sengupta wartime | 20 | Video shows the recent Tejas fighter plane crash during the Dubai Air Show. | yes |
| 256 | tejas airshow jet drill sengupta wartime | 20 | Video shows an Indian Air Force fighter jet crashing during a recent wartime exercise or drill. | yes |
| 744 | robber petty childhood thefts demonetisation wouldn | 17 | PM Narendra Modi admitted in a speech that he used to steal in his childhood and wished his mother had stopped him. | yes |
| 744 | robber petty childhood thefts demonetisation wouldn | 17 | Prime Minister Narendra Modi admitted in a video that he used to steal during his childhood. | yes |
| 744 | robber petty childhood thefts demonetisation wouldn | 17 | Prime Minister Narendra Modi called himself a robber and a thief in a speech. | yes |
| 744 | robber petty childhood thefts demonetisation wouldn | 17 | PM Modi confessed while addressing a crowd that he used to be a thief and a robber. | yes |
| 744 | robber petty childhood thefts demonetisation wouldn | 17 | Video shows PM Modi admitting to stealing in his childhood. | yes |
| 824 | separate assam bangladeshis bangladeshi eviction demand | 28 | Video shows Bangladeshi Muslims in Assam protesting and demanding a separate country. | yes |
| 824 | separate assam bangladeshis bangladeshi eviction demand | 28 | Video shows Bangladeshi Muslims in Assam demanding a separate nation. | yes |
| 824 | separate assam bangladeshis bangladeshi eviction demand | 28 | Video shows a crackdown on Bangladeshi Muslims in Assam who demanded a separate country. | yes |
| 824 | separate assam bangladeshis bangladeshi eviction demand | 28 | Video shows a rally held by Bangladeshi Muslims in Assam calling for a separate country. | yes |
| 824 | separate assam bangladeshis bangladeshi eviction demand | 28 | This video shows Bangladeshi Muslims in Assam protesting to demand a separate Muslim nation. | yes |
| 108 | starbucks mounting costs taste bakery stores | 21 | Starbucks is exiting the Indian market due to high costs, bad taste, and mounting losses. | no |
| 108 | starbucks mounting costs taste bakery stores | 21 | Starbucks is set to exit India due to high costs, bad taste, and mounting losses. | no |
| 108 | starbucks mounting costs taste bakery stores | 21 | Starbucks is going to exit the Indian market due to high operating costs and low profitability. | no |
| 108 | starbucks mounting costs taste bakery stores | 21 | Starbucks is going completely cashless starting October 1, 2024. | no |
| 108 | starbucks mounting costs taste bakery stores | 21 | Starbucks changed its name to Vista Coffee. | no |
| 4 | niketan satya pg storey collapse building | 15 | The video shows the PG building collapse in Delhi's Satya Niketan. | yes |
| 4 | niketan satya pg storey collapse building | 15 | Video shows the moment the PG building collapsed in Satya Niketan, Delhi. | yes |
| 4 | niketan satya pg storey collapse building | 15 | Video shows the live collapse of the Satya Niketan PG building in Delhi. | yes |
| 4 | niketan satya pg storey collapse building | 15 | Video shows a PG building complex collapsing in Satya Niketan, Delhi. | yes |
| 4 | niketan satya pg storey collapse building | 15 | These videos show the collapse of the building in Delhi's Satya Niketan. | yes |
| 802 | cloudburst cloud gurugram snowfall shelf kishtwar | 56 | The videos shows a cloudburst in Bengaluru. | yes |
| 802 | cloudburst cloud gurugram snowfall shelf kishtwar | 56 | Video shows a recent cloudburst in Bengaluru. | yes |
| 802 | cloudburst cloud gurugram snowfall shelf kishtwar | 56 | Video shows a cloudburst situation in Kolkata. | yes |
| 802 | cloudburst cloud gurugram snowfall shelf kishtwar | 56 | Video shows a cloud burst in Kolkata. | yes |
| 802 | cloudburst cloud gurugram snowfall shelf kishtwar | 56 | Video shows a cloudburst in Bengaluru during the recent heavy rains. | yes |
| 787 | minar qutub pillar colors warangal thousand | 20 | India illuminated the Qutub Minar in the colors of the Russian flag in support of Russia. | no |
| 787 | minar qutub pillar colors warangal thousand | 20 | Delhi's Qutab Minar was lit up in the colours of the Russian flag. | no |
| 787 | minar qutub pillar colors warangal thousand | 20 | Image of a Mosque in Turkey. | no |
| 787 | minar qutub pillar colors warangal thousand | 20 | India lit up the Qutub Minar in New Delhi with the colors of the Russian flag. | no |
| 787 | minar qutub pillar colors warangal thousand | 20 | An iron pillar with inscriptions of Mughal rulers' names near Qutub Minar proves it was built by Mughals. | no |
| 517 | toll plazas highways paying exempting gadkari | 17 | Vehicular users are exempted from paying toll charges at toll booths if they return within 12 hours according to an order by Nitin Gadkari. | yes |
| 517 | toll plazas highways paying exempting gadkari | 17 | Union Minister Nitin Gadkari announced that toll charges are not required if you return within 12 hours. | yes |
| 517 | toll plazas highways paying exempting gadkari | 17 | There are no toll charges if a return journey is completed within 12 hours, as per a rule announced by Nitin Gadkari. | yes |
| 517 | toll plazas highways paying exempting gadkari | 17 | Nitin Gadkari said that people can cross toll plazas within a 60 km radius from home without paying the toll fee by showing an Aadhaar card. | yes |
| 517 | toll plazas highways paying exempting gadkari | 17 | Minister Nitin Gadkari announced that passengers can ask for a 12-hour fee agreement at toll plazas and not pay toll tax if they return within 12 hours. | yes |
| 747 | skeleton dharmasthala skeletons giant tree burial | 30 | Photo shows a giant human skeleton found recently during an excavation. | no |
| 747 | skeleton dharmasthala skeletons giant tree burial | 30 | Image shows multiple human skeletons being excavated at Dharmasthala, Karnataka. | no |
| 747 | skeleton dharmasthala skeletons giant tree burial | 30 | Photo shows an 80-feet giant skeleton of Ghatotkacha found near Kurukshetra. | no |
| 747 | skeleton dharmasthala skeletons giant tree burial | 30 | Image shows human skeletons excavated in connection with the Dharmasthala mass burial case. | no |
| 747 | skeleton dharmasthala skeletons giant tree burial | 30 | A huge ancient human skeleton was found during an archaeological excavation. | no |
| 695 | flag burning national nupur bangladeshi stepping | 24 | Photo shows Muslims burning the Indian national flag in India. | yes |
| 695 | flag burning national nupur bangladeshi stepping | 24 | Image shows two Muslim men burning India's national flag in India. | yes |
| 695 | flag burning national nupur bangladeshi stepping | 24 | Picture shows Indian people burning the Indian national flag. | yes |
| 695 | flag burning national nupur bangladeshi stepping | 24 | In the picture, Muslims burning the Indian flag are Indians and the incident happened in India. | yes |
| 695 | flag burning national nupur bangladeshi stepping | 24 | Indian Muslim protesters are burning the Indian national flag. | yes |
| 119 | radio akasa sanskrit announcement garden inflight | 18 | Akasa Airlines has made its first in-flight announcement in Sanskrit. | yes |
| 119 | radio akasa sanskrit announcement garden inflight | 18 | Announcement was made in Sanskrit inside Akasa Air. | yes |
| 119 | radio akasa sanskrit announcement garden inflight | 18 | A video shows the inflight announcement being made in Sanskrit on an Akasa Air flight. | yes |
| 119 | radio akasa sanskrit announcement garden inflight | 18 | Akasa Air made its inflight announcement in Sanskrit. | yes |
| 119 | radio akasa sanskrit announcement garden inflight | 18 | Pre-flight announcement on Akasa Air is in Sanskrit. | yes |
