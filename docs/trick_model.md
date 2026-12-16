# Trick model

A hint for the result card. It guesses which trick (`manipulation_type`) a claim uses, from the claim's meaning vector. It does not decide False, Misleading, True, or Unverifiable. Labels were made by Gemini with Prompt A and are not hand-checked.

## Report

Test set: **12,754** claims (2025: 8,455, 2026: 4,299). Train 30,943 (years ≤ 2023). Validation 8,402 (2024). Dropped labels: 0. Excluded years: 0.

| | Accuracy | Macro-F1 |
|---|---:|---:|
| Logistic regression (C=1, refit on train+2024) | 0.530 | 0.287 |
| Majority baseline (always Out of context) | 0.602 | 0.075 |
| Nearest train claim | 0.575 | 0.225 |

Chosen threshold **0.65** (lowest validation cut at which shown hints were at least 80% correct: 80.3% of 2,710 validation rows). On test it would hint **32.4%** of claims (4,138 / 12,754) at **76.9%** accuracy. The 80% bar reached on 2024 does not hold on 2025–2026. At 0.60 the test coverage is 39.7% (5,061) and the accuracy is 74.5%.

Of the 4,138 test hints at 0.65, 2,984 are Out of context and 92.3% of those match the label. Every other shown class is under 66% correct. Misattributed-quote hints at this cut are 3.4% correct (58 claims). Satire hints are 5.3% correct (113 claims). The pooled 76.9% is carried by the confident Out of context guesses.

Best three classes by test F1: **Out of context** (0.748), **Pseudo-science** (0.364), **Impersonation or fake notice** (0.354). Pseudo-science and impersonation rank high because recall is high. Precision is 0.234 and 0.250, so most of those guesses are wrong.

Worst three: **Misattributed quote** (0.036, 14 test rows), **Satire taken as real** (0.052, 43 rows), **Other** (0.163, 271 rows).

Pytest: `tests/test_trick_model.py` 6 passed. Full suite **501 passed, 3 deselected** (live tests), 0 failed.

The first red-flag pass fitted, then crashed while reading `support` from `precision_recall_fscore_support(..., average="binary")`, which is `None` on scikit-learn 1.9. That reporting line was fixed and the script was rerun. The rerun reproduced the same trick-model test scores. Red flags then finished: test macro-F1 **0.337** against an always-no-flag macro-F1 of **0.000**. Saved as `data/patterns/trick_redflags.joblib`.

## What was saved

| File | What it is |
|---|---|
| `data/patterns/trick_model.joblib` | Dict with `model`, `classes` (column order of `predict_proba`), `threshold` 0.65, `C` 1.0, and a purpose string. Below the threshold, show no hint. |
| `data/patterns/trick_meta.json` | Class lists, C search, threshold grids, test metrics, confusion matrices, training date, checksum. |
| `data/patterns/trick_redflags.joblib` | One-vs-rest model, the 11 flag names in `config.RED_FLAGS` order, C=10. A flag is on when its probability is at least 0.5. |

Training date 2026-12-03 (2026-12-03T16:15:29+05:30). SHA-256 of `data/memory/meta.parquet`: `5ecea6d16673b797ae81ee1ffb87a81dd9aa7da244d86a7cbacf85b35b51080b`. scikit-learn 1.9.1. A sample of train-row norms sits 1.2e-7 off 1.0, so a dot product is a cosine.

`classes` inside the joblib file is sklearn's sorted order, which is the order of `predict_proba` columns: AI-generated, Edited or doctored, Fabricated, Impersonation or fake notice, Misattributed quote, Misleading statistic, Other, Out of context, Pseudo-science, Satire taken as real. Pairing those probabilities with Prompt A order would name the wrong trick.

## Choices

| Choice | Why |
|---|---|
| Drop a label only when it is blank, null, or one of unknown / none / n/a / na / null / nan. Keep "Other". | The task says to drop empty or unknown labels and keep every remaining class. "Other" is one of the ten Prompt A labels. This archive had no blank and no unknown, so the drop count is 0. The rule still runs. |
| A year that is missing, or outside ≤2023 / 2024 / 2025–2026, is excluded and counted on its own. | A missing year cannot be placed in the time split. Folding it into train would teach the model an undated claim. This file had a year on every row. Excluded count is 0. |
| No shuffle. Rows stay in `emb.npy` order. | The split is by year. Archive order is the order box 5 wrote. The nearest-neighbour tie-break (first maximum) is then the earlier fact-check, and it does not depend on a fresh shuffle. |
| Features are the 1024-d vector only. No scaler. `article_id` and `domain` are read because the task named those columns, and they are not features. | The guess is supposed to come from the meaning vector. An id would memorise the row. Domain is another Gemini label. Scaling would stretch a space that was built as unit-length, and the neighbour baseline would then be looking at a different geometry. |
| `LogisticRegression(solver="lbfgs", class_weight="balanced", max_iter=2000, random_state=0)`. No `multi_class` argument. | scikit-learn 1.9 removed `multi_class`. For three or more classes the lbfgs path minimises the multinomial (softmax) loss. liblinear is one-versus-rest, so it was not used. Balanced weights are what stop Out of context (62.3% of train) from being the only class the loss cares about. `random_state=0` keeps a rerun from moving solver tie-breaks. |
| C is chosen from {0.1, 1, 10} by validation macro-F1. A gap under 0.0001 keeps the smaller C. | Macro-F1 gives each trick the same vote. Accuracy would have preferred C=10 (validation accuracy 0.564 against 0.557) and would have rewarded Out of context. The tie rule prefers the stronger penalty when two C values are effectively the same. Here C=1 won outright (0.330 against 0.323 and 0.316). |
| Macro-F1 always averages all 10 kept classes, with `zero_division=0`. | A class with no rows in a slice scores 0 and still takes its seat. Year and form numbers stay comparable to the full test number. The cost shows up on Audio (14 rows) and Unknown (1 row): accuracy can be high while macro-F1 sits near 0.1 because empty classes contribute zeros. |
| Majority class is the mode of the train split only. A tie would follow Prompt A order. | The baseline does not see 2025–2026, and it is not refit on 2024. The train mode is Out of context (19,288 / 30,943 = 62.3%) with no tie. |
| Nearest neighbour uses train rows only, cosine as a dot, chunks of 256. The first maximum wins. | The task asks for the label of the most similar train claim, in chunks, and the memory rule forbids an N×N matrix. 256 × 30,943 float32 scores are about 32 MB and are discarded each chunk. Test never looks up 2024 or another test row. |
| C and the threshold are chosen from a model fit on train only. Test metrics use a second fit on train+2024 at the chosen C. | 2024 has to be unseen to pick C and the threshold. The task then asks for a refit that includes 2024. Test years stay out of both fits. |
| Threshold grid is 0.40 to 0.90 step 0.05. Keep the lowest cut whose shown validation rows are at least 80% correct. A millionth of a point under 0.80 still counts, so an exact 80% is not lost to rounding. | That is the stated rule. Lowest means the card speaks as often as the bar allows. Shown means the highest class probability is at least the cut. A probability equal to the cut is shown. |
| If no grid point had reached 80%, keep the point with the highest shown-set accuracy, and on a tie the higher cut. If every cut showed nobody, use 0.90. | The app still needs a number, and a higher cut shows fewer hints. This run did meet the bar, at 0.65, so the fallback was not used. |
| Hard labels in the confusion matrix use the same argmax as the hint. | The matrix and the card then describe one decision. On a tied probability the earlier column of `classes_` wins. |
| Image, Video, and Text are reported, and so are Audio and Unknown. | The task asks for the three forms. Leaving Audio (14) and Unknown (1) out would make the form rows add up to 12,739 instead of 12,754. |
| Red flags are a separate one-vs-rest model, same split, same C grid, `n_jobs=1`, decision at 0.5. Unknown flag strings would be counted and ignored. | The task makes this optional and says to skip it if it fails. `n_jobs=1` keeps the eleven fits inside this one process. 0.5 is logistic regression's own cut. No unknown flag string appeared. |
| The first red-flag run was rerun after a reporting bug. | The fit had finished. The crash was `int(None)` on sklearn's binary `support`. The trick-model files from the first run were overwritten by the rerun, which printed the same test accuracy and macro-F1. |

## Data and split

Source: `data/memory/emb.npy` (52,099 × 1024 float32, row-aligned with `data/memory/meta.parquet`). Columns read: `article_id`, `year`, `domain`, `manipulation_type`, `red_flags`, `form`. The article body and `primary_claim` were not loaded. The two files were not re-sorted.

Value counts before the drop:

| manipulation_type | rows |
|---|---:|
| Out of context | 32,303 |
| Fabricated | 6,263 |
| Edited or doctored | 5,444 |
| AI-generated | 3,065 |
| Impersonation or fake notice | 2,119 |
| Pseudo-science | 974 |
| Other | 937 |
| Misleading statistic | 527 |
| Satire taken as real | 327 |
| Misattributed quote | 140 |

Dropped empty or unknown labels: **0**. Excluded years: **0**. All ten classes stay in every split.

| manipulation_type | train ≤2023 | validation 2024 | test 2025–26 |
|---|---:|---:|---:|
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

AI-generated is 249 of 30,943 train rows (0.8%) and 2,340 of 12,754 test rows (18.3%). The neighbour baseline can only copy a pre-2024 label, so it almost never says AI-generated. That shift is the main reason a 2023 memory is a weak guide to a 2025 claim.

## Model selection

Validation scores of the train-only fits. All three converged.

| C | Validation macro-F1 | Validation accuracy | Seconds | Iterations |
|---:|---:|---:|---:|---:|
| 0.1 | 0.316 | 0.528 | 0.6 | 45 |
| **1** | **0.330** | **0.557** | 1.5 | 125 |
| 10 | 0.323 | 0.564 | 3.7 | 320 |

C=1 was refit on train+validation in 2.1 seconds, 138 iterations, converged, no warnings. Test numbers below are that refit.

## Test metrics

### Overall

| Model | n | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Logistic regression | 12,754 | 0.530 | 0.287 |
| Majority (Out of context) | 12,754 | 0.602 | 0.075 |
| Nearest train claim | 12,754 | 0.575 | 0.225 |

Per-class precision, recall, and F1. Support is the number of test claims with that label.

**Logistic regression**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Out of context | 0.848 | 0.669 | 0.748 | 7,673 |
| Edited or doctored | 0.260 | 0.470 | 0.335 | 844 |
| Fabricated | 0.300 | 0.297 | 0.298 | 1,034 |
| AI-generated | 0.467 | 0.203 | 0.283 | 2,340 |
| Misattributed quote | 0.018 | 0.500 | 0.036 | 14 |
| Impersonation or fake notice | 0.250 | 0.607 | 0.354 | 331 |
| Misleading statistic | 0.152 | 0.522 | 0.235 | 67 |
| Pseudo-science | 0.234 | 0.818 | 0.364 | 137 |
| Satire taken as real | 0.028 | 0.442 | 0.052 | 43 |
| Other | 0.122 | 0.247 | 0.163 | 271 |

**Majority.** Precision on Out of context is 0.602, recall is 1, F1 is 0.751. Every other class has precision, recall, and F1 of 0.

**Nearest train claim**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Out of context | 0.703 | 0.850 | 0.769 | 7,673 |
| Edited or doctored | 0.215 | 0.344 | 0.264 | 844 |
| Fabricated | 0.303 | 0.274 | 0.287 | 1,034 |
| AI-generated | 0.390 | 0.018 | 0.034 | 2,340 |
| Misattributed quote | 0.080 | 0.143 | 0.103 | 14 |
| Impersonation or fake notice | 0.204 | 0.257 | 0.227 | 331 |
| Misleading statistic | 0.124 | 0.179 | 0.146 | 67 |
| Pseudo-science | 0.212 | 0.540 | 0.305 | 137 |
| Satire taken as real | 0.015 | 0.023 | 0.018 | 43 |
| Other | 0.152 | 0.074 | 0.099 | 271 |

The logistic model is ahead of the neighbour on macro-F1 (0.287 against 0.225) and behind it on accuracy (0.530 against 0.575). The gain is mostly AI-generated recall: 0.203 against the neighbour's 0.018. Out of context F1 is slightly lower than the neighbour (0.748 against 0.769) because balanced weights give some of those claims to rarer classes.

Largest off-diagonal cells of the logistic model: AI-generated called Out of context (692), Out of context called Edited or doctored (597), AI-generated called Edited or doctored (463), Out of context called Fabricated (426), Out of context called AI-generated (411), Out of context called Satire (337).

### Confusion matrices

Rows are the true label, columns are the prediction, Prompt A order. Header abbreviations: OOC Out of context, Edit Edited or doctored, Fab Fabricated, AI AI-generated, Quote Misattributed quote, Imp Impersonation or fake notice, Stat Misleading statistic, Pseudo Pseudo-science, Satire Satire taken as real, Other Other.

**Logistic regression**

| true \ pred | OOC | Edit | Fab | AI | Quote | Imp | Stat | Pseudo | Satire | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OOC | 5133 | 597 | 426 | 411 | 121 | 157 | 73 | 191 | 337 | 227 |
| Edit | 98 | 397 | 57 | 79 | 69 | 67 | 12 | 2 | 35 | 28 |
| Fab | 100 | 43 | 307 | 30 | 30 | 181 | 54 | 43 | 147 | 99 |
| AI | 692 | 463 | 178 | 476 | 132 | 181 | 23 | 3 | 118 | 74 |
| Quote | 0 | 3 | 1 | 1 | 7 | 1 | 0 | 0 | 1 | 0 |
| Imp | 7 | 17 | 34 | 15 | 15 | 201 | 11 | 1 | 12 | 18 |
| Stat | 0 | 0 | 1 | 0 | 0 | 1 | 35 | 16 | 0 | 14 |
| Pseudo | 0 | 0 | 2 | 0 | 1 | 1 | 0 | 112 | 1 | 20 |
| Satire | 11 | 4 | 0 | 1 | 1 | 2 | 1 | 1 | 19 | 3 |
| Other | 13 | 4 | 19 | 6 | 4 | 11 | 22 | 109 | 16 | 67 |

**Majority.** Every claim is predicted Out of context, so the matrix is the support column under OOC and zeros elsewhere: 7673, 844, 1034, 2340, 14, 331, 67, 137, 43, 271.

**Nearest train claim**

| true \ pred | OOC | Edit | Fab | AI | Quote | Imp | Stat | Pseudo | Satire | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OOC | 6520 | 492 | 295 | 41 | 4 | 67 | 28 | 141 | 25 | 60 |
| Edit | 413 | 290 | 59 | 10 | 3 | 51 | 2 | 0 | 6 | 10 |
| Fab | 495 | 83 | 283 | 5 | 2 | 71 | 20 | 35 | 23 | 17 |
| AI | 1553 | 408 | 162 | 41 | 12 | 130 | 7 | 4 | 8 | 15 |
| Quote | 2 | 4 | 5 | 0 | 2 | 1 | 0 | 0 | 0 | 0 |
| Imp | 123 | 49 | 67 | 0 | 1 | 85 | 2 | 0 | 0 | 4 |
| Stat | 25 | 5 | 7 | 1 | 0 | 4 | 12 | 12 | 0 | 1 |
| Pseudo | 26 | 1 | 13 | 1 | 0 | 0 | 16 | 74 | 2 | 4 |
| Satire | 24 | 2 | 9 | 3 | 1 | 2 | 0 | 0 | 1 | 1 |
| Other | 96 | 15 | 35 | 3 | 0 | 6 | 10 | 83 | 3 | 20 |

Slice confusion matrices (by year and by form, for all three models) are in `data/patterns/trick_meta.json` under `test_metrics`, same label order. The tables below are the slice accuracy, macro-F1, and the logistic model's per-class scores.

### By year

| | 2025 n=8,455 acc | 2025 macro-F1 | 2026 n=4,299 acc | 2026 macro-F1 |
|---|---:|---:|---:|---:|
| Logistic regression | 0.533 | 0.301 | 0.524 | 0.263 |
| Majority | 0.603 | 0.075 | 0.600 | 0.075 |
| Nearest train claim | 0.586 | 0.246 | 0.551 | 0.176 |

Majority macro-F1 stays at 0.075 in both years because nine of the ten classes score 0. The neighbour's macro-F1 falls from 0.246 in 2025 to 0.176 in 2026. AI-generated recall for the neighbour is 0.021 in 2025 and 0.013 in 2026.

**Logistic regression, 2025**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Out of context | 0.854 | 0.653 | 0.740 | 5,095 |
| Edited or doctored | 0.291 | 0.477 | 0.361 | 616 |
| Fabricated | 0.305 | 0.316 | 0.310 | 728 |
| AI-generated | 0.465 | 0.239 | 0.316 | 1,411 |
| Misattributed quote | 0.030 | 0.636 | 0.058 | 11 |
| Impersonation or fake notice | 0.288 | 0.621 | 0.393 | 256 |
| Misleading statistic | 0.135 | 0.489 | 0.212 | 45 |
| Pseudo-science | 0.288 | 0.848 | 0.430 | 92 |
| Satire taken as real | 0.028 | 0.433 | 0.053 | 30 |
| Other | 0.096 | 0.222 | 0.134 | 171 |

**Logistic regression, 2026**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Out of context | 0.836 | 0.701 | 0.763 | 2,578 |
| Edited or doctored | 0.200 | 0.452 | 0.277 | 228 |
| Fabricated | 0.284 | 0.252 | 0.267 | 306 |
| AI-generated | 0.473 | 0.150 | 0.227 | 929 |
| Misattributed quote | 0.000 | 0.000 | 0.000 | 3 |
| Impersonation or fake notice | 0.168 | 0.560 | 0.258 | 75 |
| Misleading statistic | 0.191 | 0.591 | 0.289 | 22 |
| Pseudo-science | 0.164 | 0.756 | 0.270 | 45 |
| Satire taken as real | 0.026 | 0.462 | 0.050 | 13 |
| Other | 0.188 | 0.290 | 0.228 | 100 |

Neighbour F1 by year, same class order: 2025 is 0.775, 0.293, 0.315, 0.039, 0.129, 0.269, 0.167, 0.368, 0.000, 0.103. 2026 is 0.758, 0.203, 0.218, 0.025, 0.000, 0.105, 0.107, 0.198, 0.057, 0.093.

### By form

| Form | n | Model acc | Model macro-F1 | Majority acc | Majority macro-F1 | Neighbour acc | Neighbour macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Image | 2,442 | 0.391 | 0.249 | 0.389 | 0.056 | 0.402 | 0.178 |
| Video | 9,232 | 0.590 | 0.215 | 0.701 | 0.082 | 0.648 | 0.182 |
| Text | 1,065 | 0.325 | 0.226 | 0.238 | 0.038 | 0.338 | 0.193 |
| Audio | 14 | 0.214 | 0.094 | 0.214 | 0.035 | 0.357 | 0.161 |
| Unknown | 1 | 1.000 | 0.100 | 0.000 | 0.000 | 0.000 | 0.000 |

2,442 + 9,232 + 1,065 + 14 + 1 = 12,754. Unknown is one Other claim, predicted correctly, so accuracy is 1 and macro-F1 is 0.100 (nine empty classes score 0). Audio is too small to read.

Video looks accurate because 6,467 of 9,232 video claims are Out of context (70.0%) and the model is good at that class there (F1 0.795). Macro-F1 on video is lower than the overall macro-F1 because several tricks barely appear (misattributed quote has support 0 and scores 0). On images the model accuracy is 0.391, level with the majority (0.389). The neighbour is slightly higher on image accuracy (0.402). The model's image macro-F1 (0.249) is still ahead of both baselines.

**Logistic regression, Image**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Out of context | 0.679 | 0.397 | 0.501 | 950 |
| Edited or doctored | 0.263 | 0.515 | 0.348 | 272 |
| Fabricated | 0.312 | 0.335 | 0.323 | 272 |
| AI-generated | 0.449 | 0.270 | 0.337 | 629 |
| Misattributed quote | 0.051 | 0.444 | 0.092 | 9 |
| Impersonation or fake notice | 0.531 | 0.591 | 0.560 | 274 |
| Misleading statistic | 0.080 | 0.571 | 0.140 | 7 |
| Pseudo-science | 0.047 | 1.000 | 0.089 | 2 |
| Satire taken as real | 0.021 | 0.250 | 0.038 | 8 |
| Other | 0.036 | 0.211 | 0.062 | 19 |

**Logistic regression, Video**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Out of context | 0.868 | 0.733 | 0.795 | 6,467 |
| Edited or doctored | 0.264 | 0.451 | 0.333 | 568 |
| Fabricated | 0.085 | 0.145 | 0.107 | 262 |
| AI-generated | 0.488 | 0.179 | 0.262 | 1,698 |
| Misattributed quote | 0.000 | 0.000 | 0.000 | 0 |
| Impersonation or fake notice | 0.024 | 0.727 | 0.047 | 11 |
| Misleading statistic | 0.047 | 0.375 | 0.083 | 8 |
| Pseudo-science | 0.185 | 0.915 | 0.308 | 59 |
| Satire taken as real | 0.025 | 0.500 | 0.048 | 26 |
| Other | 0.125 | 0.248 | 0.166 | 133 |

**Logistic regression, Text**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Out of context | 0.421 | 0.063 | 0.110 | 253 |
| Edited or doctored | 0.045 | 0.333 | 0.080 | 3 |
| Fabricated | 0.625 | 0.357 | 0.455 | 498 |
| AI-generated | 0.000 | 0.000 | 0.000 | 6 |
| Misattributed quote | 0.107 | 0.600 | 0.182 | 5 |
| Impersonation or fake notice | 0.183 | 0.674 | 0.288 | 46 |
| Misleading statistic | 0.241 | 0.538 | 0.333 | 52 |
| Pseudo-science | 0.394 | 0.737 | 0.514 | 76 |
| Satire taken as real | 0.052 | 0.444 | 0.093 | 9 |
| Other | 0.168 | 0.248 | 0.200 | 117 |

On text, Out of context F1 falls to 0.110. Fabricated is the common text trick (498 / 1,065) and the model's F1 there is 0.455. Neighbour F1 on text, same class order: 0.343, 0.000, 0.448, 0.000, 0.200, 0.291, 0.173, 0.384, 0.000, 0.089. Neighbour text accuracy is 0.338, a little above the logistic model's 0.325.

## Confidence rule

The cut is chosen on the train-only model's 2024 probabilities, then applied to the refit model's 2025–2026 probabilities.

**Validation** (the search):

| Threshold | Shown | Coverage | Accuracy | Meets 80% |
|---:|---:|---:|---:|---|
| 0.40 | 6,284 | 74.8% | 0.637 | no |
| 0.45 | 5,395 | 64.2% | 0.673 | no |
| 0.50 | 4,586 | 54.6% | 0.711 | no |
| 0.55 | 3,896 | 46.4% | 0.744 | no |
| 0.60 | 3,208 | 38.2% | 0.777 | no |
| **0.65** | **2,710** | **32.3%** | **0.803** | **yes** |
| 0.70 | 2,165 | 25.8% | 0.823 | yes |
| 0.75 | 1,695 | 20.2% | 0.852 | yes |
| 0.80 | 1,236 | 14.7% | 0.879 | yes |
| 0.85 | 835 | 9.9% | 0.881 | yes |
| 0.90 | 407 | 4.8% | 0.904 | yes |

0.65 is the lowest yes. 0.60 on validation is 77.7%, under the bar.

**Test**, same grid, refit model:

| Threshold | Shown | Coverage | Accuracy |
|---:|---:|---:|---:|
| 0.40 | 9,522 | 74.7% | 0.616 |
| 0.45 | 8,235 | 64.6% | 0.650 |
| 0.50 | 7,029 | 55.1% | 0.685 |
| 0.55 | 5,987 | 46.9% | 0.717 |
| **0.60** | **5,061** | **39.7%** | **0.745** |
| **0.65** | **4,138** | **32.4%** | **0.769** |
| 0.70 | 3,310 | 26.0% | 0.789 |
| 0.75 | 2,500 | 19.6% | 0.804 |
| 0.80 | 1,728 | 13.5% | 0.820 |
| 0.85 | 1,053 | 8.3% | 0.817 |
| 0.90 | 459 | 3.6% | 0.791 |

The threshold stored in the joblib file stays 0.65. It was not moved to 0.75 after seeing the test year. 0.75 is the lowest test cut that clears 80%, and using it would be tuning on the test set.

What the 0.65 hints actually say, on the test set, from the saved model:

| Predicted hint | Shown | Accuracy among them |
|---|---:|---:|
| Out of context | 2,984 | 0.923 |
| Pseudo-science | 275 | 0.244 |
| AI-generated | 206 | 0.655 |
| Edited or doctored | 192 | 0.453 |
| Impersonation or fake notice | 167 | 0.491 |
| Satire taken as real | 113 | 0.053 |
| Misleading statistic | 82 | 0.256 |
| Misattributed quote | 58 | 0.034 |
| Fabricated | 34 | 0.471 |
| Other | 27 | 0.444 |

At 0.60 the same pattern holds: 3,525 of 5,061 hints are Out of context at 91.4% accuracy, and the other shown classes stay under 66%.

## Red flags

Same rows, same C grid, one logistic regression per flag (`OneVsRestClassifier`, `n_jobs=1`). A flag is predicted when its probability is at least 0.5. Unknown flag strings: 0. The positive counts below match the 11 names in `config.RED_FLAGS`.

Validation macro-F1: C=0.1 → 0.327 (0.8 s), C=1 → 0.353 (1.4 s), C=10 → 0.369 (2.0 s). Chosen C=10. Refit on train+validation in 2.6 s, no warnings.

Test macro-F1 **0.337**. Always predicting no flag scores **0.000** on every flag, because every flag has at least one test positive and the baseline's recall is then 0.

| Flag | Test positives | Precision | Recall | F1 | Always-no F1 | Train positives |
|---|---:|---:|---:|---:|---:|---:|
| Urgency | 168 | 0.070 | 0.637 | 0.126 | 0 | 652 |
| Fear or outrage | 4,370 | 0.624 | 0.724 | 0.670 | 0 | 10,215 |
| Fake or vague authority | 394 | 0.184 | 0.751 | 0.296 | 0 | 1,638 |
| Miracle or absolute claim | 98 | 0.217 | 0.857 | 0.346 | 0 | 627 |
| Free money or guaranteed returns | 138 | 0.513 | 0.877 | 0.647 | 0 | 312 |
| Request for personal data or payment | 23 | 0.184 | 0.609 | 0.283 | 0 | 112 |
| Suspicious link or contact | 113 | 0.309 | 0.841 | 0.452 | 0 | 347 |
| Call to forward | 190 | 0.037 | 0.526 | 0.069 | 0 | 1,840 |
| Sensational style | 5,414 | 0.532 | 0.715 | 0.610 | 0 | 10,456 |
| Emotional appeal | 441 | 0.117 | 0.671 | 0.199 | 0 | 1,411 |
| Unverifiable source | 25 | 0.004 | 0.080 | 0.007 | 0 | 85 |

Fear or outrage, free money, and sensational style are the flags the text of the claim can carry ("guaranteed", outrage wording, a sensational sentence). Call to forward has 1,840 train positives and a test precision of 0.037: the model fires it often and is almost always wrong. Unverifiable source has 85 train positives and 25 test positives, and the F1 is 0.007. Those two flags live in how a message was shared (a forward line, a missing source), and the vector is the claim sentence, so the linear model has little to hold onto. The same balanced-weight pattern as the trick model shows up: recall is high, precision is low, except on the three common lexical flags.

## Plain English

The model can point at **Out of context** when it is sure. That is the class with both a high precision (0.848 overall, 0.923 among hints that clear 0.65) and a large support. It is also the class a nearest neighbour already gets (F1 0.769). The logistic model did not discover a new way to see that trick. It learned the wording that fact-checkers use for a reused photo or clip, and video claims are full of that wording.

It does not reliably name the other tricks.

**Edited, fabricated, and AI-generated** get mixed up with each other and with Out of context. The vector is the claim sentence, not the pixels. "This photo shows the flood in the city yesterday" reads the same whether the picture is from another year, whether someone edited it, or whether a model generated it. Out-of-context photos look like genuine descriptions in text, and they also look like edited and AI-generated ones. The neighbour makes the same mistake, and it is worse on AI-generated because that label barely existed before 2024 (249 train rows, then 2,340 test rows). The logistic model catches about one AI-generated claim in five (recall 0.203). That is ahead of the neighbour (0.018) and still a miss on the other four.

**Impersonation or fake notice** is the one other trick with a real pocket of signal, and it is on images: F1 0.560, precision 0.531, 274 image claims. A fake government notice has phrasing a flood caption does not. On video there are only 11 such claims, and the F1 falls to 0.047. The overall F1 of 0.354 averages those together and overstates what a random hint would be worth.

**Pseudo-science** is second by F1 only because the balanced loss chases recall (0.818) and the class is small (137 test rows). Precision is 0.234. Among the 275 times the model is confident enough to show that hint, 24.4% are right. On text, where the claim is a sentence about a cure or a mechanism, precision rises to 0.394 and F1 to 0.514. On images there are two pseudo-science claims, so that slice says nothing.

**Misattributed quote, satire taken as real, and Other** are not usable hints. A misattributed quote is a sentence that would have been true with a different speaker, and there are 14 test rows. Satire taken as real is written to look like a real claim, which is the whole trick, so the embedding of the words looks like the genuine version. Other is the bucket Gemini used when no trick name fit, so it has no shared wording for a linear model to find. Confident satire and quote hints are wrong about 95% of the time. Showing them would be worse than staying quiet.

**By form.** On video, a hint that says Out of context is the honest use of this model. On images, accuracy ties the "always Out of context" baseline, with impersonation as the exception. On text, Out of context is a weak idea (F1 0.110) because there is no picture to be out of context, and Fabricated is the class the model has a chance at (F1 0.455, precision 0.625).

The threshold does not fix the rare classes. It filters to the guesses the model is sure about, and the model is sure about Out of context. A card that prints any class above 0.65 will, about 28% of the time, print something else, and those other strings are usually wrong. The saved rule is still the single threshold the task asked for. The practical reading is: show the hint when the probability clears 0.65 and the class is Out of context; treat any other class as a weak guess even when the probability is high.

Nothing here should be copied into the verdict. The archive is claims fact-checkers wrote about, it is mostly the tricks above, and the labels have not been hand-checked. Two independent sources still decide, and the system still says Unverifiable when it cannot find them.

## Labels

`manipulation_type`, `red_flags`, and `form` were produced by Gemini with Prompt A. They are not hand-checked. A wrong label counts as a model error in every table above, and it also teaches the fit. The ceiling on these numbers is the agreement between the embedding and that unreviewed label, not the agreement between the embedding and the trick a person would name. Treat the F1 scores as a property of this label set.
