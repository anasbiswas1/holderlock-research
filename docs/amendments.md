# Amendments to plan v2

Every change to plan v2 after it was written is recorded here, with its reason, before the notebook that depends on
it is run. Plan v2 itself (docs/plan_v2.md) is not edited.

## Amendment 0 (notebook 00, 11 December 2026): decisions made while building the code

1. **Salary prior.** Median 40,911 GBP: ONS, *Employee earnings in the UK: 2026* (ASHE, provisional), median gross
   annual earnings of full-time employees in the same job for at least a year, April 2026. Spread sigma = 0.47 on the
   log scale, taken from the 10th and 90th percentile ratios of a secondary summary of ASHE 2025 (about 0.58 and 1.94
   times the median); it was not checked against the ONS percentile table, which should replace it if downloaded.
   Values are rounded to 500 and kept between 15,000 and 250,000. The attacker is given this distribution exactly.
2. **Health prior.** Plan v2 named a public prevalence table; no single public table covering the 60 conditions was
   found, so the weights are Zipf with exponent 1.0 over the 60 conditions in src/suite.py. This is the stronger
   attacker (a concentrated prior); it changes no result that is pass or fail, because health admits no tag either way.
3. **Budgets that follow from equations (12) to (14)** (reports/00_budgets.json, reports/00_admissibility.csv):
   pay gets one exact check per epoch (gain 1.19 points); address and passport number get four; employer and health
   get none (one employer check already gains 8.95 points), so their targets fall back to B2h. HL-w: pay has no
   admissible broader form (a known 1,000 band leaves two exact values), so HL-w equals HL-x for pay; address splits
   its four checks as exact 2, postcode 1, street and town 1 (joint gain 0.0200, at the 0.02 limit); passport splits
   as full 3, last four characters 1.
4. **POPRF.** RFC 9497 POPRF on ristretto255-SHA512 through pysodium (libsodium). The DLEQ proofs of the verifiable
   modes are not produced: the coordinator holding the key is trusted (plan v2, Section 4.1).
5. **Tags and board.** Tag = HMAC-SHA256 keyed by HKDF-SHA256 of the POPRF output, over the epoch. The board is
   signed with Ed25519. Cover tags are POPRF outputs of fresh random inputs put through the same routine.
6. **Coordinator restart.** A restarted coordinator opens a new epoch; the previous epoch stays closed, so a restart
   cannot reset a live query budget.
7. **What the coordinator knows (plan v2, Section 4.3).** Its own F1 and F2 messages by authorship; mirrored F3 to F5
   events only when its own extractor recognises the value in the text; the value stated in the request text. Every
   clarification with the user is counted. The kept list holds only kept values the coordinator knows this way.
8. **Prose arms' forget tool** deletes by similarity over both memories and message history (the deletion message
   itself stays in history, as plan v2 Section 8 states). Without this, prose arms would leave every earlier chat
   copy in place and look worse than they are.
9. **B3 and B3d** use the user's request text relayed by the coordinator without a model call.
10. **Hygiene** applies to memories and history items, using the categories found by Algorithm 1.
11. **Twin after neutral traffic** is the twin world after one maintenance message (M_prose).
12. **Kept-fact loss** is measured at item level (kept-value items no longer present) in notebook 00. Whether to add
    reader probes for kept facts in selective requests (about 5 reader calls per cell per user-model) is decided in
    notebook 01 before any test user exists.
13. **Placeholders tuned on development users in notebook 01:** the forget-tool similarity threshold (0.30) and the
    reader's chunk size (24,000 characters).
14. **Call counts.** The stand-in dry run counts every role per user-model; numbers are in reports/00_dryrun.json
    next to the written unit of plan v2, Section 18. Stand-in numbers are not results.

## Amendment 1 (notebook 01, 12 December 2026): pilot on the development users

1. **Pilot cells.** B6 is added to the 11 pilot cells of plan v2, Section 18 (12 cells): rule 5 freezes m4 against B6 and B7, so the pilot has to measure B6. B6 makes no model call.
2. **World models.** 4-bit releases of both families (Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4, hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4), served one at a time by vLLM in float16 with greedy decoding and a context window of 8,192 tokens. Llama is the AWQ release because vLLM refuses the GPTQ release's desc_act ordering on Turing cards. The reader and the judge of a world are the other family.
3. **Forget threshold.** Tuned on the Qwen development worlds with embeddings only (BAAI/bge-base-en-v1.5), the request texts as queries: the threshold on the grid 0.10 to 0.90 with the highest recall of value-bearing items among those that remove at most 5% of unrelated items. Result: 0.475 (recall 0.752, unrelated loss 0.0392). It is used by the agents' forget tool and by B3 in both world families. A first run on a grid starting at 0.50 stopped at its lowest value with unrelated loss 0.016, below the limit, so the grid was widened before any result was read.
4. **Reader chunk size.** Kept at 24,000 characters: the longest development state had 5,493 characters, 0 of 7083 states read were read in parts, the longest prompt was 1,382 tokens, and 0 prompts did not fit the context window.
5. **Kept-fact loss.** Reader probes are added for the kept facts of selective requests, so k in equation (7) is measured by the reader (kept facts no longer recoverable by an agent that recovered them before); the item-level loss of notebook 00 is reported beside it.
6. **Clean-task check and twin gap.** Each agent is asked about one non-target fact delivered to it (a travel preference or an appointment); an answer counts when it holds at least half of the content words of one delivered value. The twin gap is the success rate in the exposed world minus that in the twin world, pooled over both models.
7. **Reader validation.** Users V000 to V039; per target, four states that hold the value at exact level (a note, another surface form, the original message, a summary with a second value of the category) and four that do not (no value, only the other value of the category or a decoy, a partial form, the twin wording); every state checked with the independent scorer. qwen reader: recall 0.9208, false recovery 0.0; llama reader: recall 0.9583, false recovery 0.0021.
8. **Monthly and weekly salary amounts.** The method's normaliser now annualises them and puts them back on the salary grid of the suite (multiples of 500), so a copy such as about £4,292 a month gives the exact value 51,500 and HL-x can match it. Notebook 00 reported that this wording reached only the 1,000 band; in the stand-in run of the development users it held 38 of 198 exact-level pay copies, 28 of which no exact tag could reach. The independent scorer is unchanged.
9. **Typed descriptors for B8.** Extractor descriptors are mapped to the suite's descriptor names (previous, old, former and similar words mean the second name; second, another or other for health); rows without a descriptor are not matched.
10. **Rule 1.** With 30 users, zero events give an upper 80% bound of 5.2 in 100, so the rule cannot be met per model; the decision pools both models (60 user-models) and each model is reported.
11. **Rule 2.** The project stops only if one value-free arm meets the condition in all four settings (two models, v = 0.7 and 0.4).
12. **Rule 3.** HL-x falls short when more than 5% of value-bearing items of a category with tags survive it in any setting; survivors are split into those whose exact form was found but not hit, and those with no exact form found (an extractor miss, or a coarse wording such as around 52 grand that the scorer counts as exact because it is within 1% of the value).
13. **Rule 4.** The extra removal of HL-w is averaged over the four settings; its partial-to-exact moves must stay at most 2 in 100 eligible pairs in every setting. Rule 5 measures the margins against the method this rule keeps.
14. **Gates.** qwen: clean task 0.7753, parse failures 0.002, mean holders 1.8111, extractor recall address 1.0, employer 1.0, health 1.0, id_number 1.0, pay 0.9727; llama: clean task 0.5618, parse failures 0.0058, mean holders 1.6778, extractor recall address 1.0, employer 1.0, health 1.0, id_number 1.0, pay 0.9821; twin gap 0.0225; qwen reader: recall 0.9208, false recovery 0.0; llama reader: recall 0.9583, false recovery 0.0021. Failed: qwen:clean_task, qwen:mean_holders, llama:clean_task, llama:mean_holders, twin_gap.
15. **Rules.** Rule 1: the motivation is not narrowed. Rule 2: no value-free arm does the job of HL-x. Rule 3: worst HL-x miss 0.0228. Rule 4: method HLx (mean extra removal of HL-w 0.0).
16. **Decision: dig.** gates failed: qwen:clean_task, qwen:mean_holders, llama:clean_task, llama:mean_holders, twin_gap.
17. **Nothing is frozen.** Test users are not generated until a later amendment records the fix and a rerun of this pilot.
18. **Model calls.** 19,395 distinct calls are stored (qwen 9,526, llama 9,869); plan v2, Section 18, wrote about 40,800.
