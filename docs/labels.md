# Labels

The card shows one verdict. The model does not pick it. Assess writes a category for a refuted claim, and `assess._verdict` maps that category, together with the gate's status, to the verdict.

## Verdicts

**False.** The core claim is refuted, and the stored category is `entirely_false` or `single_fact_wrong`. Forwarding the claim forwards the false fact. `ASSESS_CORE_FACT_FALSE` is on: a refuted core stored as `wrong_detail` is also False when the rows contradict the core's own date, number, or named entity.

**Misleading.** The core is refuted and the category is `wrong_detail`, `outdated`, `partly_true`, or `out_of_context`. A real event with a side detail wrong, a fact that used to be true, a claim that is only partly true, or words taken from another event, place, or time. The photo rule writes `out_of_context` itself when it refutes a caption, and that is Misleading. A supported core with another checkable part refuted is also Misleading: the forward as written is not the whole truth.

**True.** The core is supported, and every other checkable part is supported. A supported core with an unconfirmed side claim stays True, and the card lists that part as a caveat.

**Unverifiable.** The core never reached two independent credible groups. Also a refuted core whose assess step stored no category: the reason is "Assessment category missing, verdict withheld", and the replay lists that thread as "needs assess" and leaves it out of the scores. A failed assess call is Unverifiable with reason `assess_api_error`. A conflicting table, or a gate error, does not pick False or True. On a finished non-blocking run the card is Unverifiable and the row waits for a person.

**Other.** The core is not checkable: a greeting, a joke, an opinion, or a prediction. Same label as a submission extract already called not checkable.

## Assess categories

The draft chooses one category, or none. The program maps it.

| Category | When the draft uses it | Verdict |
| --- | --- | --- |
| `entirely_false` | The rows say the event did not happen at all. | False |
| `single_fact_wrong` | The claim's main assertion is one date, number, or name, and the rows say that fact is wrong. | False |
| `wrong_detail` | A real event happened, and a secondary detail is wrong. If that detail is the core's own date, number, or name, the verdict is False. | Misleading, or False when the refuted element is the core fact |
| `outdated` | The claim was true earlier and is no longer true. | Misleading |
| `partly_true` | The rows support some of the claim and contradict some of it, and neither half is the whole claim. | Misleading |
| `out_of_context` | The words are real but were taken from a different event, place, or time. | Misleading |
| none | The core is refuted and no category was stored. | Unverifiable |

A category stored on a claim the gate did not refute is dropped before the rule reads it.

## Gold labels on the two sets

The 50-claim gold labels are the archive's `verdict_norm` from Prompt A (`misinfo_agent/prompts/prompt_v4a.txt`). That prompt says False means the claim is wrong or fabricated, and Misleading means real material with false framing, missing context, partly true, exaggerated, or old or unrelated media. They are not a second human coding of those fifty lines.

The 16-fact labels were assigned by hand. Each row in `data/eval/facts_testset.csv` has a label. The repo does not add a separate definition of False and Misleading for that set.
