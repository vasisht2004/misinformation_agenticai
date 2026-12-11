# Pattern statistics for the fact-check archive

**Labels are Gemini-made (Prompt A) and not yet human-validated.**

Fact-checks only (`is_fact_check` is true): 52,099 claims from `data/raw/classified_v2.parquet`. The article text (`content`) was not read. No model was called and no web search was run.

## 1. Share of claims

Each table is one label per claim. The share is the count divided by the 52,099 fact-checks. A label from Prompt A with no claims is listed at zero, and a value outside that list is listed too. Rows are ordered by count. A tie follows the Prompt A order.

`purpose` and `claim_source` are weak columns in the architecture. They are counted here because this report asks for them.

### Domain

| Domain | Claims | Share |
| --- | ---: | ---: |
| Politics & elections | 15,345 | 29.5% |
| Religion & communal | 7,399 | 14.2% |
| Defence & international | 6,073 | 11.7% |
| Crime & law | 4,402 | 8.4% |
| Society & other | 4,280 | 8.2% |
| Health | 3,583 | 6.9% |
| Disasters & accidents | 3,327 | 6.4% |
| Finance & scams | 2,335 | 4.5% |
| Entertainment & celebrities | 2,005 | 3.8% |
| Sports | 1,927 | 3.7% |
| Science & technology | 1,423 | 2.7% |

### Manipulation type

| Manipulation type | Claims | Share |
| --- | ---: | ---: |
| Out of context | 32,303 | 62.0% |
| Fabricated | 6,263 | 12.0% |
| Edited or doctored | 5,444 | 10.4% |
| AI-generated | 3,065 | 5.9% |
| Impersonation or fake notice | 2,119 | 4.1% |
| Pseudo-science | 974 | 1.9% |
| Other | 937 | 1.8% |
| Misleading statistic | 527 | 1.0% |
| Satire taken as real | 327 | 0.6% |
| Misattributed quote | 140 | 0.3% |

### Purpose

| Purpose | Claims | Share |
| --- | ---: | ---: |
| Political | 19,593 | 37.6% |
| Unclear or engagement | 17,530 | 33.6% |
| Communal or divisive | 10,508 | 20.2% |
| Health fear or false remedy | 2,887 | 5.5% |
| Scam or financial gain | 947 | 1.8% |
| Satire or entertainment | 393 | 0.8% |
| Commercial promotion | 241 | 0.5% |

### Claim source

| Claim source | Claims | Share |
| --- | ---: | ---: |
| Social media user | 46,433 | 89.1% |
| Politician or party | 2,115 | 4.1% |
| Anonymous forward | 1,555 | 3.0% |
| News outlet | 1,164 | 2.2% |
| Influencer or celebrity | 557 | 1.1% |
| Fake official notice | 262 | 0.5% |
| Unknown | 13 | 0.0% |

### Form

| Form | Claims | Share |
| --- | ---: | ---: |
| Video | 28,662 | 55.0% |
| Image | 16,019 | 30.7% |
| Text | 7,311 | 14.0% |
| Audio | 97 | 0.2% |
| Unknown | 10 | 0.0% |

## 2. Red flags

The share is the percent of fact-checks that include the flag. A claim can carry more than one flag, so the shares do not sum to 100. The same flag listed twice on one claim counts once. The average is the mean number of distinct flags, and a claim with none counts as zero.

Average flags per claim: 0.89.

Claims with no red flags: 21,712 (41.7%).

| Red flag | Claims | Share of fact-checks |
| --- | ---: | ---: |
| Sensational style | 18,932 | 36.3% |
| Fear or outrage | 17,466 | 33.5% |
| Fake or vague authority | 2,308 | 4.4% |
| Call to forward | 2,262 | 4.3% |
| Emotional appeal | 2,175 | 4.2% |
| Urgency | 936 | 1.8% |
| Miracle or absolute claim | 837 | 1.6% |
| Free money or guaranteed returns | 570 | 1.1% |
| Suspicious link or contact | 551 | 1.1% |
| Request for personal data or payment | 149 | 0.3% |
| Unverifiable source | 125 | 0.2% |

## 3. Trends by year, 2016–2026

Each percent is of that year's fact-checks. The Fact-checks row is the denominator. A year in the window with no fact-checks shows an em dash rather than 0%, because 0% would mean the label was absent in a year that has claims. Shares are rounded to one decimal place, so a year can add to 99.9 or 100.1.

Every fact-check falls in 2016–2026, so these tables use the same claims as the other sections.

Image, video, and text are the first three form rows. Audio and Unknown stay in the table so a year's form shares still cover every claim.

### Manipulation type

| Manipulation type | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fact-checks | 1 | 183 | 836 | 3,189 | 5,246 | 6,305 | 7,445 | 7,738 | 8,402 | 8,455 | 4,299 |
| Out of context | 0.0% | 45.9% | 51.0% | 60.4% | 63.2% | 59.2% | 63.7% | 65.4% | 63.6% | 60.3% | 60.0% |
| Edited or doctored | 0.0% | 9.8% | 11.2% | 11.7% | 7.7% | 12.4% | 13.8% | 12.0% | 11.6% | 7.3% | 5.3% |
| Fabricated | 0.0% | 23.5% | 19.3% | 15.1% | 16.4% | 14.9% | 12.6% | 11.2% | 11.1% | 8.6% | 7.1% |
| AI-generated | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% | 0.0% | 3.1% | 5.7% | 16.7% | 21.6% |
| Misattributed quote | 0.0% | 0.0% | 0.6% | 0.7% | 0.4% | 0.4% | 0.2% | 0.2% | 0.3% | 0.1% | 0.1% |
| Impersonation or fake notice | 0.0% | 6.0% | 7.1% | 4.3% | 5.6% | 6.0% | 4.2% | 3.3% | 4.0% | 3.0% | 1.7% |
| Misleading statistic | 100.0% | 6.0% | 3.3% | 1.8% | 1.5% | 1.3% | 1.2% | 0.5% | 0.8% | 0.5% | 0.5% |
| Pseudo-science | 0.0% | 0.0% | 0.7% | 2.2% | 3.1% | 2.7% | 1.7% | 2.6% | 1.1% | 1.1% | 1.0% |
| Satire taken as real | 0.0% | 0.5% | 1.0% | 1.0% | 0.6% | 0.6% | 1.1% | 0.6% | 0.5% | 0.4% | 0.3% |
| Other | 0.0% | 8.2% | 5.9% | 2.8% | 1.5% | 2.3% | 1.3% | 1.0% | 1.4% | 2.0% | 2.3% |

### Form

| Form | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fact-checks | 1 | 183 | 836 | 3,189 | 5,246 | 6,305 | 7,445 | 7,738 | 8,402 | 8,455 | 4,299 |
| Image | 0.0% | 41.0% | 39.6% | 40.0% | 41.0% | 44.2% | 35.4% | 27.3% | 26.4% | 20.9% | 15.6% |
| Video | 0.0% | 23.5% | 30.3% | 39.5% | 37.2% | 36.4% | 50.0% | 60.7% | 62.0% | 69.7% | 77.6% |
| Text | 100.0% | 35.0% | 29.2% | 20.2% | 21.4% | 19.2% | 14.6% | 11.9% | 11.4% | 9.2% | 6.7% |
| Audio | 0.0% | 0.5% | 0.5% | 0.2% | 0.5% | 0.2% | 0.0% | 0.1% | 0.3% | 0.1% | 0.1% |
| Unknown | 0.0% | 0.0% | 0.5% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## 4. Five most common red-flag combinations

A combination is the set of distinct red flags on one claim. The stored order is ignored, because the same flags were written both ways, and the display order is the Prompt A list. A single flag counts as a combination. Claims with no flags do not: there are 21,712 of those, counted in section 2. 164 distinct non-empty combinations appear in the fact-checks. The five largest are below, and a tie with the fifth count is kept. Each manipulation table uses only the claims that carry that combination.

### 1. Fear or outrage + Sensational style

8,425 claims (16.2% of fact-checks).

| Manipulation type | Claims | Share of this combination |
| --- | ---: | ---: |
| Out of context | 6,423 | 76.2% |
| Fabricated | 714 | 8.5% |
| Edited or doctored | 617 | 7.3% |
| AI-generated | 433 | 5.1% |
| Impersonation or fake notice | 110 | 1.3% |
| Misleading statistic | 42 | 0.5% |
| Other | 37 | 0.4% |
| Satire taken as real | 26 | 0.3% |
| Pseudo-science | 18 | 0.2% |
| Misattributed quote | 5 | 0.1% |

### 2. Sensational style

8,388 claims (16.1% of fact-checks).

| Manipulation type | Claims | Share of this combination |
| --- | ---: | ---: |
| Out of context | 4,959 | 59.1% |
| Edited or doctored | 1,182 | 14.1% |
| Fabricated | 1,026 | 12.2% |
| AI-generated | 724 | 8.6% |
| Impersonation or fake notice | 278 | 3.3% |
| Satire taken as real | 91 | 1.1% |
| Other | 60 | 0.7% |
| Misleading statistic | 50 | 0.6% |
| Misattributed quote | 11 | 0.1% |
| Pseudo-science | 7 | 0.1% |

### 3. Fear or outrage

5,916 claims (11.4% of fact-checks).

| Manipulation type | Claims | Share of this combination |
| --- | ---: | ---: |
| Out of context | 4,444 | 75.1% |
| Fabricated | 546 | 9.2% |
| Edited or doctored | 464 | 7.8% |
| AI-generated | 134 | 2.3% |
| Pseudo-science | 91 | 1.5% |
| Impersonation or fake notice | 87 | 1.5% |
| Other | 83 | 1.4% |
| Misleading statistic | 48 | 0.8% |
| Satire taken as real | 10 | 0.2% |
| Misattributed quote | 9 | 0.2% |

### 4. Fear or outrage + Emotional appeal

877 claims (1.7% of fact-checks).

| Manipulation type | Claims | Share of this combination |
| --- | ---: | ---: |
| Out of context | 766 | 87.3% |
| Fabricated | 67 | 7.6% |
| Edited or doctored | 19 | 2.2% |
| AI-generated | 17 | 1.9% |
| Impersonation or fake notice | 4 | 0.5% |
| Other | 2 | 0.2% |
| Misattributed quote | 1 | 0.1% |
| Satire taken as real | 1 | 0.1% |

### 5. Emotional appeal

646 claims (1.2% of fact-checks).

| Manipulation type | Claims | Share of this combination |
| --- | ---: | ---: |
| Out of context | 526 | 81.4% |
| Fabricated | 48 | 7.4% |
| Edited or doctored | 35 | 5.4% |
| AI-generated | 32 | 5.0% |
| Impersonation or fake notice | 2 | 0.3% |
| Misattributed quote | 1 | 0.2% |
| Misleading statistic | 1 | 0.2% |
| Satire taken as real | 1 | 0.2% |

## 5. Health and Finance & scams vs everything else

Health and Finance & scams are those domain labels, matched exactly. Every other fact-check, including a blank domain, is everything else. A claim is in one group. Top means the five largest counts in the group, and a tie with that fifth count is kept. Manipulation shares partition the group. A red-flag share is the percent of the group that carries the flag, so those shares do not sum to 100.

### Health

3,583 claims (6.9% of fact-checks).

Manipulation types (five largest):

| Manipulation type | Claims | Share of this group |
| --- | ---: | ---: |
| Out of context | 1,158 | 32.3% |
| Pseudo-science | 938 | 26.2% |
| Fabricated | 748 | 20.9% |
| Other | 332 | 9.3% |
| Impersonation or fake notice | 136 | 3.8% |

Red flags (five largest):

| Red flag | Claims | Share of this group |
| --- | ---: | ---: |
| Fear or outrage | 1,357 | 37.9% |
| Fake or vague authority | 953 | 26.6% |
| Miracle or absolute claim | 785 | 21.9% |
| Sensational style | 736 | 20.5% |
| Call to forward | 471 | 13.1% |

### Finance & scams

2,335 claims (4.5% of fact-checks).

Manipulation types (five largest):

| Manipulation type | Claims | Share of this group |
| --- | ---: | ---: |
| Fabricated | 771 | 33.0% |
| Impersonation or fake notice | 499 | 21.4% |
| Out of context | 480 | 20.6% |
| AI-generated | 224 | 9.6% |
| Misleading statistic | 124 | 5.3% |

Red flags (five largest):

| Red flag | Claims | Share of this group |
| --- | ---: | ---: |
| Free money or guaranteed returns | 533 | 22.8% |
| Suspicious link or contact | 497 | 21.3% |
| Sensational style | 494 | 21.2% |
| Fake or vague authority | 477 | 20.4% |
| Fear or outrage | 382 | 16.4% |

### Everything else

46,181 claims (88.6% of fact-checks).

Manipulation types (five largest):

| Manipulation type | Claims | Share of this group |
| --- | ---: | ---: |
| Out of context | 30,665 | 66.4% |
| Edited or doctored | 5,231 | 11.3% |
| Fabricated | 4,744 | 10.3% |
| AI-generated | 2,800 | 6.1% |
| Impersonation or fake notice | 1,484 | 3.2% |

Red flags (five largest):

| Red flag | Claims | Share of this group |
| --- | ---: | ---: |
| Sensational style | 17,702 | 38.3% |
| Fear or outrage | 15,727 | 34.1% |
| Emotional appeal | 2,121 | 4.6% |
| Call to forward | 1,432 | 3.1% |
| Fake or vague authority | 878 | 1.9% |
