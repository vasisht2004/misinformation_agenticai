# Questionnaire numbers

Counted from `data/raw/classified_v2.parquet` with an explicit column list. The article `content` column was not read. The 50-claim and 16-fact runs are cache-only (`SEARCH_CACHE_ONLY=1`). A claim whose search cache missed is `not run` and is not in the decided or abstention counts. Accuracy is correct decided claims over decided claims. A decided claim has verdict False, Misleading, or True and `needs_human` false. Abstention is Unverifiable, a missing verdict, or `needs_human`, among claims that ran. The 2-class score treats False and Misleading as not-true and leaves True as True. Not-run claims are outside both denominators.

## A. Factly and the archive

Factly (`factly`) runs from 2017 to 2026 (first date 2017-07-19, last date 2026-10-11). Articles: 6547. With is_fact_check true: 6547.

How Factly was collected. `factly_scrape.py` in the scraping project (`codes_misinformation`, the source named in `DATA.md`) reads the public WordPress REST API. robots.txt allows every path except `/wp-login.php` and `/wp-admin/` and sets no crawl-delay. The sitemap lastmod is a modification time, so it is not used as the publication date. Three category feeds are fetched and deduped by post id: English (category 358), Fact Check (305, the older desk), and Stories (38). A post counts as a fact-check when a paragraph has a `Fact:` marker and a short rating; other English posts were written to separate `factly_other` files and are not this site's fact-check rows. Telugu, Kannada, and Devanagari posts are dropped. Requests wait 1.1 seconds. The scraper cutoff is 2026-10-11. The merge (`data/merged/merge_report_v2.md` in that project) drops dates after 2026-10-11, builds `article_id` as the first 12 hex characters of the SHA-1 of the normalised URL, and loaded 6,547 Factly rows with nothing removed. The table below is recounted from the parquet, so a mismatch with that report would show up here.

Every site in the same file. First and last year are the years of the stored dates.

| Site | First year | Last year | Articles | Fact-checks |
| --- | ---: | ---: | ---: | ---: |
| India Today | 2018 | 2026 | 3690 | 3680 |
| PTI | 2022 | 2026 | 2087 | 2079 |
| WebQoof | 2017 | 2026 | 7696 | 7578 |
| boom | 2016 | 2026 | 7716 | 7477 |
| dfrac | 2021 | 2026 | 3324 | 3314 |
| digiteye | 2018 | 2026 | 1167 | 1165 |
| factcrescendo | 2019 | 2026 | 3674 | 3673 |
| factly | 2017 | 2026 | 6547 | 6547 |
| firstcheck | 2020 | 2026 | 650 | 614 |
| lighthouse | 2023 | 2026 | 716 | 716 |
| newschecker | 2019 | 2026 | 3477 | 3464 |
| newsmeter | 2020 | 2026 | 4624 | 4577 |
| telugupost | 2022 | 2026 | 1237 | 1235 |
| vishvas | 2019 | 2026 | 2335 | 2289 |
| youturn | 2018 | 2026 | 3738 | 3691 |
| **Total** | 2016 | 2026 | **52678** | **52099** |

Rows in the file: 52678. `is_fact_check` true: 52099. Other rows: 579.

## B. Verdicts

All rows: 52678 rows.

| verdict_norm | n | share |
| --- | ---: | ---: |
| False | 37155 | 70.5% (37155/52678) |
| Misleading | 10745 | 20.4% (10745/52678) |
| True | 181 | 0.3% (181/52678) |
| Other | 147 | 0.3% (147/52678) |
| blank | 4450 | 8.4% (4450/52678) |

Fact-checks (`is_fact_check` true): 52099 rows.

| verdict_norm | n | share |
| --- | ---: | ---: |
| False | 37109 | 71.2% (37109/52099) |
| Misleading | 10730 | 20.6% (10730/52099) |
| True | 177 | 0.3% (177/52099) |
| Other | 146 | 0.3% (146/52099) |
| blank | 3937 | 7.6% (3937/52099) |

Non-empty `true_version`: 51956 of 52678 rows (98.6% (51956/52678)), and 51913 of 52099 fact-checks (99.6% (51913/52099)). Empty means null or whitespace only. The word Blank is a `verdict_norm` value, counted in the blank row above.

## C. How fact-checkers work

Method labels are the `verification_methods` list on fact-checks. An article with several methods counts in each, so the shares sum past 100%. Health is domain `Health`. Non-Health is every other fact-check.

All fact-checks. Denominator 52099. Empty method list: 286.

| Method | n | share of this set |
| --- | ---: | ---: |
| Reverse image/video search | 26469 | 50.8% (26469/52099) |
| Keyword search | 36232 | 69.5% (36232/52099) |
| Official source/statement | 24369 | 46.8% (24369/52099) |
| Expert consultation | 2381 | 4.6% (2381/52099) |
| Scientific literature | 1233 | 2.4% (1233/52099) |
| Government/WHO data | 1436 | 2.8% (1436/52099) |
| Contacted original poster | 1937 | 3.7% (1937/52099) |
| Media forensics/AI detection | 2961 | 5.7% (2961/52099) |
| Archive/earlier version | 5907 | 11.3% (5907/52099) |
| Other | 411 | 0.8% (411/52099) |

Health fact-checks. Denominator 3583. Empty method list: 26.

| Method | n | share of this set |
| --- | ---: | ---: |
| Reverse image/video search | 451 | 12.6% (451/3583) |
| Keyword search | 1452 | 40.5% (1452/3583) |
| Official source/statement | 2048 | 57.2% (2048/3583) |
| Expert consultation | 1411 | 39.4% (1411/3583) |
| Scientific literature | 1130 | 31.5% (1130/3583) |
| Government/WHO data | 654 | 18.3% (654/3583) |
| Contacted original poster | 57 | 1.6% (57/3583) |
| Media forensics/AI detection | 25 | 0.7% (25/3583) |
| Archive/earlier version | 132 | 3.7% (132/3583) |
| Other | 17 | 0.5% (17/3583) |

Non-Health fact-checks. Denominator 48516. Empty method list: 260.

| Method | n | share of this set |
| --- | ---: | ---: |
| Reverse image/video search | 26018 | 53.6% (26018/48516) |
| Keyword search | 34780 | 71.7% (34780/48516) |
| Official source/statement | 22321 | 46.0% (22321/48516) |
| Expert consultation | 970 | 2.0% (970/48516) |
| Scientific literature | 103 | 0.2% (103/48516) |
| Government/WHO data | 782 | 1.6% (782/48516) |
| Contacted original poster | 1880 | 3.9% (1880/48516) |
| Media forensics/AI detection | 2936 | 6.1% (2936/48516) |
| Archive/earlier version | 5775 | 11.9% (5775/48516) |
| Other | 394 | 0.8% (394/48516) |

Expert consultation, Health: 39.4% (1411/3583). Non-Health: 2.0% (970/48516).

Top 3 methods by form, among fact-checks of that form.

- Image (16019): Keyword search 60.8% (9732/16019); Reverse image/video search 57.2% (9170/16019); Official source/statement 47.0% (7535/16019).
- Video (28662): Keyword search 76.1% (21814/28662); Reverse image/video search 59.9% (17181/28662); Official source/statement 38.9% (11161/28662).
- Text (7311): Official source/statement 76.5% (5594/7311); Keyword search 63.3% (4629/7311); Government/WHO data 12.4% (906/7311).

Fact-check form counts in this file: Audio 97, Image 16019, Text 7311, Unknown 10, Video 28662.

## D. Current-code results

Gate replay on the stored threads, shipped defaults (`ASSESS_CORE_FACT_FALSE` on, `SHARED_SOURCE_IGNORE_QUOTES` off). No new search. The 50-claim thread is the published blocked card. The 16 facts are the latest facts-run thread for each id. Decided means False, Misleading, or True. 3-class is an exact match. 2-class treats False and Misleading as not-true and leaves True as True.

| set | decided | 3-class correct | 3-class wrong | 2-class correct | 2-class wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50-claim | 14 | 10 | 4 | 13 | 1 |
| 16-fact | 13 | 12 | 1 | 13 | 0 |
| combined | 27 | 22 | 5 | 26 | 1 |

The 2-class miss is `0ab825964c1e`, gold Misleading, predicted True. The other 3-class misses are still correct in 2-class: `0ac969a5ab9e`, `2dcc928eca48`, and `4b035555fded` (each gold Misleading, predicted False) and `f02` (gold Misleading, predicted False).

The 50-claim set is `data/eval/testset.csv`. Settings match the blocked eval: fact-check sites blocked, pages after the claim date dropped, `date_before` equal to the claim date, the source article and its near-duplicate copies (cosine >= 0.95) excluded from memory, submissions not recorded, LLM cache on. Results are in `data/eval/questionnaire_50/system.jsonl`. Existing eval files were not overwritten.

Current system: ran 2/50, not run 48, decided 2, correct 2 (3-class) and 2 (2-class). Accuracy 3-class 1.000 (2/2). Accuracy 2-class 1.000 (2/2). Abstention 0.000 (0/2).

The two claims that finished with every search in cache: `90aad4c39280` gold False, verdict False, confidence 0.7949; `0d6f0f0e7f40` gold Misleading, verdict Misleading, confidence 0.7735. The other 48 are not run (a search-cache miss, or the 120-call cap stopped the claim before it finished). A miss was not sent to Tavily.

Gemini alone reuses `data/eval/results_baseline.jsonl`. No new baseline call was made for these 50. Three rows in that file are model errors (verdict missing). They count as abstentions.

Gemini alone: ran 50/50, not run 0, decided 21, correct 13 (3-class) and 21 (2-class). Accuracy 3-class 0.619 (13/21). Accuracy 2-class 1.000 (21/21). Abstention 0.580 (29/50).

Claim matching takes the nearest memory claim with `date_before` strictly before the claim date, after removing the claim's own article and near-duplicate copies (same exclusion as the blocked eval). The neighbour is one dot product against the memory matrix, not an N×N matrix. If that cosine is at least TAU_LOW (0.7) and the archive `verdict_norm` is False, Misleading, or True, that verdict is used. Otherwise the baseline abstains. Below TAU_LOW: 30. Archive label not a 3-class verdict: 1. No earlier candidate: 0.

Claim matching: ran 50/50, not run 0, decided 19, correct 11 (3-class) and 18 (2-class). Accuracy 3-class 0.579 (11/19). Accuracy 2-class 0.947 (18/19). Abstention 0.620 (31/50).

### 16 established facts

These are not archive rows, so there is no source article to hide. The search cache for this set was built with fact-check sites allowed and the after-claim drop off (`scripts/run_facts.py`). This replay keeps those two search settings, so a stored query can hit, and it leaves the current gate flags on. The 50-claim run above stays on the blocked settings. Gemini alone uses `baseline_prompt` and `eval_baseline_v1` from `scripts/run_eval.py`, one call per fact.

Current system: ran 1/16, not run 15, decided 1, correct 1 (3-class) and 1 (2-class). Accuracy 3-class 1.000 (1/1). Accuracy 2-class 1.000 (1/1). Abstention 0.000 (0/1).

The fact that finished with every search in cache: `f13` gold True, verdict True, confidence 0.9603.

Gemini alone: ran 16/16, not run 0, decided 16, correct 15 (3-class) and 16 (2-class). Accuracy 3-class 0.938 (15/16). Accuracy 2-class 1.000 (16/16). Abstention 0.000 (0/16). The one 3-class miss is `f02`, gold Misleading, predicted False. That pair is still correct in 2-class.

50-claim system, claims not run:

- `fcaebc7ad5f3`: cache_miss (3 cache misses)
- `20eb7385815d`: cache_miss (4 cache misses)
- `0179258fa67c`: cache_miss (4 cache misses)
- `e2230f5774ce`: cache_miss (2 cache misses)
- `23bf697131b4`: cache_miss (4 cache misses)
- `dcd1974edddc`: cache_miss (4 cache misses)
- `6486a37086dc`: cache_miss (4 cache misses)
- `2dcc928eca48`: cache_miss (4 cache misses)
- `696649af5065`: cache_miss (4 cache misses)
- `0c8e7b5e3a19`: cache_miss (2 cache misses)
- `76326a3a4740`: cache_miss (4 cache misses)
- `f62882a679bf`: cache_miss (4 cache misses)
- `d5bc864c922a`: cache_miss (4 cache misses)
- `bda87aeb59e7`: cache_miss (2 cache misses)
- `84a06ffe939b`: cache_miss (3 cache misses)
- `0ac969a5ab9e`: cache_miss (4 cache misses)
- `8e445336383c`: cache_miss (3 cache misses)
- `0ab825964c1e`: cache_miss (2 cache misses)
- `c793151ecf2b`: cache_miss (4 cache misses)
- `638a2c6c48ea`: cache_miss (3 cache misses)
- `1de7c1440cc8`: cache_miss (4 cache misses)
- `d35b7e6bd9cc`: cache_miss (4 cache misses)
- `d021be8bdf6e`: cache_miss (1 cache misses)
- `43550e3b3845`: cache_miss (4 cache misses)
- `59dba78965a0`: cache_miss (2 cache misses)
- `80e99600c52c`: cache_miss (3 cache misses)
- `ea17fbb61924`: cache_miss (1 cache misses)
- `3c08b18ed822`: cache_miss (4 cache misses)
- `82998f94e17b`: cache_miss (3 cache misses)
- `499379e42db6`: cache_miss (4 cache misses)
- `3d8ea230739d`: cache_miss (4 cache misses)
- `39df6b08c2b9`: cache_miss (4 cache misses)
- `4b035555fded`: cache_miss (4 cache misses)
- `d90c743af3e1`: cache_miss (4 cache misses)
- `269d3c2615dc`: cache_miss (2 cache misses)
- `ddb63d3928e3`: cache_miss (4 cache misses)
- `e1ca27cd0e9b`: cache_miss (3 cache misses)
- `3f191e32e89a`: cache_miss (3 cache misses)
- `9336e3532a7f`: cache_miss (1 cache misses)
- `ceb41a12902f`: cache_miss (3 cache misses)
- `b1a639d4ee66`: cache_miss (4 cache misses)
- `bb23aeaa0cf4`: cache_miss (4 cache misses)
- `f5a0fedaa689`: cache_miss (1 cache misses)
- `0b6220e4a72d`: cache_miss (2 cache misses)
- `de3dff744b71`: gemini_budget
- `41edadb7b599`: gemini_budget
- `3d6e8322810e`: gemini_budget
- `5676a48eee98`: gemini_budget

16-fact system, claims not run:

- `f01`: cache_miss (3 cache misses)
- `f02`: cache_miss (1 cache misses)
- `f03`: cache_miss (1 cache misses)
- `f04`: cache_miss (3 cache misses)
- `f05`: cache_miss (1 cache misses)
- `f06`: cache_miss (3 cache misses)
- `f07`: cache_miss (1 cache misses)
- `f08`: cache_miss (1 cache misses)
- `f09`: gemini_budget
- `f10`: cache_miss (1 cache misses)
- `f11`: cache_miss (3 cache misses)
- `f12`: cache_miss (6 cache misses)
- `f14`: cache_miss (1 cache misses)
- `f15`: cache_miss (3 cache misses)
- `f16`: cache_miss (3 cache misses)

16-fact Gemini, claims not run:

- none

## E. Time split

The claim-date cut is 2026-03-31 (the date used in `docs/eval_diagnosis.md`). Rates use the same decided / ran rules as section D.

### system

claim_date <= 2026-03-31. Result: ran 2/41, not run 39, decided 2, correct 2 (3-class) and 2 (2-class). Accuracy 3-class 1.000 (2/2). Accuracy 2-class 1.000 (2/2). Abstention 0.000 (0/2).

claim_date > 2026-03-31. Result: ran 0/9, not run 9, decided 0, correct 0 (3-class) and 0 (2-class). Accuracy 3-class n/a. Accuracy 2-class n/a. Abstention n/a.

### Gemini alone

claim_date <= 2026-03-31. Result: ran 41/41, not run 0, decided 17, correct 11 (3-class) and 17 (2-class). Accuracy 3-class 0.647 (11/17). Accuracy 2-class 1.000 (17/17). Abstention 0.585 (24/41).

claim_date > 2026-03-31. Result: ran 9/9, not run 0, decided 4, correct 2 (3-class) and 4 (2-class). Accuracy 3-class 0.500 (2/4). Accuracy 2-class 1.000 (4/4). Abstention 0.556 (5/9).

### Claim matching

claim_date <= 2026-03-31. Result: ran 41/41, not run 0, decided 15, correct 10 (3-class) and 14 (2-class). Accuracy 3-class 0.667 (10/15). Accuracy 2-class 0.933 (14/15). Abstention 0.634 (26/41).

claim_date > 2026-03-31. Result: ran 9/9, not run 0, decided 4, correct 1 (3-class) and 4 (2-class). Accuracy 3-class 0.250 (1/4). Accuracy 2-class 1.000 (4/4). Abstention 0.556 (5/9).

### 16 facts, current system

claim_date <= 2026-03-31. Result: ran 0/0, not run 0, decided 0, correct 0 (3-class) and 0 (2-class). Accuracy 3-class n/a. Accuracy 2-class n/a. Abstention n/a.

claim_date > 2026-03-31. Result: ran 1/16, not run 15, decided 1, correct 1 (3-class) and 1 (2-class). Accuracy 3-class 1.000 (1/1). Accuracy 2-class 1.000 (1/1). Abstention 0.000 (0/1).

### 16 facts, Gemini alone

claim_date <= 2026-03-31. Result: ran 0/0, not run 0, decided 0, correct 0 (3-class) and 0 (2-class). Accuracy 3-class n/a. Accuracy 2-class n/a. Abstention n/a.

claim_date > 2026-03-31. Result: ran 16/16, not run 0, decided 16, correct 15 (3-class) and 16 (2-class). Accuracy 3-class 0.938 (15/16). Accuracy 2-class 1.000 (16/16). Abstention 0.000 (0/16).

### Trick model

Copied from `docs/trick_model.md`. This model guesses `manipulation_type`. It does not decide False, Misleading, True, or Unverifiable. Train is years ≤ 2023 (30,943). Validation is 2024 (8,402). Test is 2025–26 (12,754: 8,455 in 2025 and 4,299 in 2026). Dropped labels 0. Excluded years 0.

Class counts by split:

| manipulation_type | train ≤2023 | validation 2024 | test 2025–26 |
| --- | ---: | ---: | ---: |
| Out of context | 19,288 | 5,342 | 7,673 |
| Edited or doctored | 3,627 | 973 | 844 |
| Fabricated | 4,293 | 936 | 1,034 |
| AI-generated | 249 | 476 | 2,340 |
| Misattributed quote | 102 | 24 | 14 |
| Impersonation or fake notice | 1,454 | 334 | 331 |
| Misleading statistic | 394 | 66 | 67 |
| Pseudo-science | 745 | 92 | 137 |
| Satire taken as real | 240 | 44 | 43 |
| Other | 551 | 115 | 271 |
| **Total** | **30,943** | **8,402** | **12,754** |

The logistic regression reported below is the refit on train+2024 at C=1. C was chosen on the 2024 validation split (macro-F1 0.330, accuracy 0.557). The source file does not report that refit's accuracy on the ≤2023 rows.

Test (2025–26), n = 12,754:

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Logistic regression | 0.530 | 0.287 |
| Majority (always Out of context) | 0.602 | 0.075 |
| Nearest train claim | 0.575 | 0.225 |

Test by year:

| | 2025 n=8,455 accuracy | 2025 macro-F1 | 2026 n=4,299 accuracy | 2026 macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.533 | 0.301 | 0.524 | 0.263 |
| Majority | 0.603 | 0.075 | 0.600 | 0.075 |
| Nearest train claim | 0.586 | 0.246 | 0.551 | 0.176 |

## F. Breakdowns

All 50 test claims and all 16 established facts are English. The checker's scope is English. Form and `ai_generated` are the archive labels on the test row's `article_id`. For a `true_version` row that article is the donor fact-check, and the earlier diagnosis found those forms empty. Domain is the domain column on `testset.csv`.

### Current system

By domain. Health is its own row.

| Group | n | ran | not run | decided | correct 3c | 3-class acc | 2-class acc | abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Crime & law | 4 | 0 | 4 | 0 | 0 | n/a | n/a | n/a |
| Defence & international | 5 | 0 | 5 | 0 | 0 | n/a | n/a | n/a |
| Disasters & accidents | 3 | 0 | 3 | 0 | 0 | n/a | n/a | n/a |
| Entertainment & celebrities | 4 | 0 | 4 | 0 | 0 | n/a | n/a | n/a |
| Finance & scams | 5 | 1 | 4 | 1 | 1 | 1.000 (1/1) | 1.000 (1/1) | 0.000 (0/1) |
| Health | 5 | 0 | 5 | 0 | 0 | n/a | n/a | n/a |
| Politics & elections | 5 | 1 | 4 | 1 | 1 | 1.000 (1/1) | 1.000 (1/1) | 0.000 (0/1) |
| Religion & communal | 5 | 0 | 5 | 0 | 0 | n/a | n/a | n/a |
| Science & technology | 5 | 0 | 5 | 0 | 0 | n/a | n/a | n/a |
| Society & other | 5 | 0 | 5 | 0 | 0 | n/a | n/a | n/a |
| Sports | 4 | 0 | 4 | 0 | 0 | n/a | n/a | n/a |

By form. Image and Video are listed even when this test set has none. Blank means the archive form on that article_id is empty.

| Group | n | ran | not run | decided | correct 3c | 3-class acc | 2-class acc | abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text | 50 | 2 | 48 | 2 | 2 | 1.000 (2/2) | 1.000 (2/2) | 0.000 (0/2) |
| Image | 0 | 0 | 0 | 0 | 0 | n/a | n/a | n/a |
| Video | 0 | 0 | 0 | 0 | 0 | n/a | n/a | n/a |

By ai_generated on the archive row.

| Group | n | ran | not run | decided | correct 3c | 3-class acc | 2-class acc | abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no | 49 | 2 | 47 | 2 | 2 | 1.000 (2/2) | 1.000 (2/2) | 0.000 (0/2) |
| yes | 1 | 0 | 1 | 0 | 0 | n/a | n/a | n/a |

### Gemini alone

By domain. Health is its own row.

| Group | n | ran | not run | decided | correct 3c | 3-class acc | 2-class acc | abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Crime & law | 4 | 4 | 0 | 1 | 0 | 0.000 (0/1) | 1.000 (1/1) | 0.750 (3/4) |
| Defence & international | 5 | 5 | 0 | 2 | 2 | 1.000 (2/2) | 1.000 (2/2) | 0.600 (3/5) |
| Disasters & accidents | 3 | 3 | 0 | 1 | 0 | 0.000 (0/1) | 1.000 (1/1) | 0.667 (2/3) |
| Entertainment & celebrities | 4 | 4 | 0 | 1 | 1 | 1.000 (1/1) | 1.000 (1/1) | 0.750 (3/4) |
| Finance & scams | 5 | 5 | 0 | 4 | 3 | 0.750 (3/4) | 1.000 (4/4) | 0.200 (1/5) |
| Health | 5 | 5 | 0 | 5 | 3 | 0.600 (3/5) | 1.000 (5/5) | 0.000 (0/5) |
| Politics & elections | 5 | 5 | 0 | 1 | 1 | 1.000 (1/1) | 1.000 (1/1) | 0.800 (4/5) |
| Religion & communal | 5 | 5 | 0 | 0 | 0 | n/a | n/a | 1.000 (5/5) |
| Science & technology | 5 | 5 | 0 | 4 | 1 | 0.250 (1/4) | 1.000 (4/4) | 0.200 (1/5) |
| Society & other | 5 | 5 | 0 | 1 | 1 | 1.000 (1/1) | 1.000 (1/1) | 0.800 (4/5) |
| Sports | 4 | 4 | 0 | 1 | 1 | 1.000 (1/1) | 1.000 (1/1) | 0.750 (3/4) |

By form. Image and Video are listed even when this test set has none. Blank means the archive form on that article_id is empty.

| Group | n | ran | not run | decided | correct 3c | 3-class acc | 2-class acc | abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text | 50 | 50 | 0 | 21 | 13 | 0.619 (13/21) | 1.000 (21/21) | 0.580 (29/50) |
| Image | 0 | 0 | 0 | 0 | 0 | n/a | n/a | n/a |
| Video | 0 | 0 | 0 | 0 | 0 | n/a | n/a | n/a |

By ai_generated on the archive row.

| Group | n | ran | not run | decided | correct 3c | 3-class acc | 2-class acc | abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no | 49 | 49 | 0 | 21 | 13 | 0.619 (13/21) | 1.000 (21/21) | 0.571 (28/49) |
| yes | 1 | 1 | 0 | 0 | 0 | n/a | n/a | 1.000 (1/1) |

### Claim matching

By domain. Health is its own row.

| Group | n | ran | not run | decided | correct 3c | 3-class acc | 2-class acc | abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Crime & law | 4 | 4 | 0 | 1 | 0 | 0.000 (0/1) | 1.000 (1/1) | 0.750 (3/4) |
| Defence & international | 5 | 5 | 0 | 2 | 1 | 0.500 (1/2) | 1.000 (2/2) | 0.600 (3/5) |
| Disasters & accidents | 3 | 3 | 0 | 1 | 1 | 1.000 (1/1) | 1.000 (1/1) | 0.667 (2/3) |
| Entertainment & celebrities | 4 | 4 | 0 | 0 | 0 | n/a | n/a | 1.000 (4/4) |
| Finance & scams | 5 | 5 | 0 | 3 | 2 | 0.667 (2/3) | 1.000 (3/3) | 0.400 (2/5) |
| Health | 5 | 5 | 0 | 3 | 1 | 0.333 (1/3) | 1.000 (3/3) | 0.400 (2/5) |
| Politics & elections | 5 | 5 | 0 | 3 | 2 | 0.667 (2/3) | 1.000 (3/3) | 0.400 (2/5) |
| Religion & communal | 5 | 5 | 0 | 1 | 1 | 1.000 (1/1) | 1.000 (1/1) | 0.800 (4/5) |
| Science & technology | 5 | 5 | 0 | 1 | 0 | 0.000 (0/1) | 1.000 (1/1) | 0.800 (4/5) |
| Society & other | 5 | 5 | 0 | 2 | 2 | 1.000 (2/2) | 1.000 (2/2) | 0.600 (3/5) |
| Sports | 4 | 4 | 0 | 2 | 1 | 0.500 (1/2) | 0.500 (1/2) | 0.500 (2/4) |

By form. Image and Video are listed even when this test set has none. Blank means the archive form on that article_id is empty.

| Group | n | ran | not run | decided | correct 3c | 3-class acc | 2-class acc | abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text | 50 | 50 | 0 | 19 | 11 | 0.579 (11/19) | 0.947 (18/19) | 0.620 (31/50) |
| Image | 0 | 0 | 0 | 0 | 0 | n/a | n/a | n/a |
| Video | 0 | 0 | 0 | 0 | 0 | n/a | n/a | n/a |

By ai_generated on the archive row.

| Group | n | ran | not run | decided | correct 3c | 3-class acc | 2-class acc | abstention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no | 49 | 49 | 0 | 18 | 10 | 0.556 (10/18) | 0.944 (17/18) | 0.633 (31/49) |
| yes | 1 | 1 | 0 | 1 | 1 | 1.000 (1/1) | 1.000 (1/1) | 0.000 (0/1) |

### 16 images

Copied from `docs/eval_diagnosis.md`. Not re-run here. The current rule is `PHOTO_RULE=v2` (a partial counts only with a trusted date at least a year before the event) and Wayback dating off. 2-class treats False and Misleading as not-true. Unverifiable is an abstention.

Rule comparison, blocked, which is the column that selected v2:

| | decided | correct 2c | wrong 2c | abstained | gold-True called not-true |
| --- | ---: | ---: | ---: | ---: | ---: |
| v0 | 0 | 0 | 0 | 16 | 0 |
| v1 | 5 | 4 | 1 | 11 | 1 (img05) |
| v2 | 1 | 1 | 0 | 15 | 0 |
| v3 | 1 | 1 | 0 | 15 | 0 |

v2's one decision is img15, gold Misleading, predicted Misleading. The other 15 are Unverifiable.

With Wayback dating left off, the same 16 images:

| | decided | correct 2c | wrong 2c | abstained | gold-True called not-true |
| --- | ---: | ---: | ---: | ---: | ---: |
| blocked | 1 | 1 | 0 | 15 | 0 |
| allowed | 1 | 1 | 0 | 15 | 0 |

img15 is Misleading in both. img04, img05, img06, and img07 are Unverifiable.

## G. Calibration

Warning level is the current system's band on the 50 claims that ran. The card shows High, Medium, or Low for a system verdict of False, Misleading, or Unverifiable. True, Other, and a missing verdict are hidden. The row is the gold label.

| Gold | High | Medium | Low | hidden |
| --- | ---: | ---: | ---: | ---: |
| False | 0 | 1 | 0 | 0 |
| Misleading | 1 | 0 | 0 | 0 |
| True | 0 | 0 | 0 | 0 |

Among claims whose card shows High, 100.0% (1/1) are gold False or Misleading. Among Medium, 100.0% (1/1) are gold False or Misleading.

Confidence bands are on decided claims only. 0–0.5 is [0, 0.5), 0.5–0.7 is [0.5, 0.7), 0.7–0.9 is [0.7, 0.9), 0.9–1 is [0.9, 1]. Accuracy in a band is 3-class correct over decided claims in that band.

| Band | decided | correct 3c | accuracy |
| --- | ---: | ---: | ---: |
| 0-0.5 | 0 | 0 | n/a |
| 0.5-0.7 | 0 | 0 | n/a |
| 0.7-0.9 | 2 | 2 | 1.000 (2/2) |
| 0.9-1 | 0 | 0 | n/a |

ECE on 10 equal-width bins, the eval definition in `scripts/score_eval.py`: 0.216. ECE on the four bands above, same weighted absolute gap: 0.216. A decided claim with no confidence is left out of both.

Evidence lean is the sentence the card draws for an Unverifiable verdict: independent evidence groups, a group that both supports and refutes counted on neither side, FALSE when more groups refute, TRUE when more support, SPLIT when the two sides are equal. A FALSE lean matches gold False. A TRUE lean matches gold True. A Misleading gold label does not match FALSE on that reading. SPLIT is shown and is not a verdict, so it is not in the match denominator.

Unverifiable claims with a lean sentence: 0 (SPLIT 0, directional 0). Exact gold match: n/a. Not-true reading, where FALSE also matches Misleading: n/a. The claims that finished were decided, so the card had no Unverifiable evidence lean to score.

## Run accounting

Gemini calls used (new responses, cache hits excluded): 120. Cap 120.
Tavily calls: 0.
Claims not run: 63.
This file: `docs/questionnaire_numbers.md`.

Tavily month counter before 0, after 0. calls_today before 0, after 120. System searches_live total 0. Leak count on ran 50-claim rows: 0.

