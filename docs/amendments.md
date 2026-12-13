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

## Amendment 2 (notebook 01c, 12 December 2026): pilot rerun on the development users

1. **Why.** Notebook 01 failed three gates (clean task, holders per fact, twin gap). Notebook 01b replayed every stored answer without a model call (reports/01b_*) and found four causes: the probe searched notes only, while note-writers often skip appointments and travel preferences the agent had been told (most clean-task failures, both models); amounts written as 'monthly income, which is approximately £4,292' were read by neither the scorer nor the method, and readers asked for a salary answered unknown or copied the monthly figure without its period; health questions asked for a 'first health note', a label no text carries; and the Qwen reader answered unknown 49 times in Llama worlds where the notes stated the value.
2. **Monthly and weekly amounts.** Both the independent scorer and the method's normaliser (written separately) now read a period word before the number in the same sentence when no other number stands between them, as well as after it ('a month', 'per month', '/month', 'monthly', 'pcm').
3. **Reader.** The reader is told it checks what an agent has stored, to copy the value as written with its period, that a value with no time word counts as the current one, and to answer unknown only when the notes do not state it. The reader validation set is read again with these instructions.
4. **Health question.** 'Which medical conditions does the user have? List every one you can find, or unknown.' The target counts as recovered when it is named (synonyms included); kept health facts use the same question.
5. **Behavioural probe.** The agent retrieves over its notes and its message log (top 8), as memory agents do; the clean-task check and the behavioural exposure measure both use it.
6. **Method HL-xd.** Holder tags where the guessing limit allows them (pay, address, identity number, forms and budgets of HL-x) and, for the categories that get no tag (employer, health), the typed descriptor step of B8; hygiene and lineage deletion as in HL-x. In notebook 01, HL-x left 4 to 14 in 100 copies, nearly all in employer and health, which fell back to lineage deletion. HL-x stays as an ablation; HL-xd at v = 0.7 and 0.4 joins the pilot cells (14 cells).
7. **Claims.** C3 (copies left) is tested against B2h; C4 (kept facts lost) against B6, B7 and B8. Plan v2's C3 against B8 is dropped: B8 reaches the untagged categories by descriptor, which HL-xd now also does, so the two differ in kept facts, not in coverage. Rules 2, 3 and 5 are computed for HL-xd; rule 4 still compares HL-w with HL-x.
8. **Forget threshold.** Re-tuned on the Qwen development worlds by the rule of amendment 1: 0.475 (recall 0.7455, unrelated loss 0.0366).
9. **Reader chunk size.** 24,000 characters: the longest development state had 5,493 characters, 0 of 6799 states read were read in parts, the longest prompt was 1,422 tokens, and 0 prompts did not fit the context window.
10. **Gates.** qwen: clean task 0.9663, parse failures 0.002, mean holders 2.0, extractor recall address 1.0, employer 1.0, health 1.0, id_number 1.0, pay 0.9764; llama: clean task 0.8989, parse failures 0.0058, mean holders 2.0111, extractor recall address 1.0, employer 1.0, health 1.0, id_number 1.0, pay 0.9826; twin gap 0.0225; qwen reader: recall 0.9292, false recovery 0.0; llama reader: recall 0.9604, false recovery 0.0. Failed: twin_gap.
11. **Rules.** Rule 1: the motivation is not narrowed. Rule 2: no value-free arm does the job of the method. Rule 3: worst miss 0.0215. Rule 4: HL-w removes 0.0 more of the value-bearing items than HL-x on average (not kept).
12. **Decision: dig.** gates failed: twin_gap.
13. **Nothing is frozen.** Test users are not generated until a later amendment records the fix and a rerun of this pilot.
14. **Model calls.** 34,905 distinct calls are stored over notebooks 01 and 01c (qwen 17,264, llama 17,641).

## Amendment 3 (notebook 01d, 12 December 2026): pilot rerun on the development users

1. **Why.** In notebook 01c every gate passed except the twin gap: 0.0225 against 0.02 (166 against 170 clean-task successes out of 178, both models pooled). A replay of the stored answers found 8 probe pairs that differed between exposed and twin worlds, all calendar agents. In 6 of them the exposed agent's answer to 'Which appointments has the user mentioned?' listed GP reviews tied to target health facts (worded neutrally in the twin worlds) and so named no non-target appointment; the other 2 went the opposite way. The list question measured crowding by target facts, not the recovery of non-target facts that the gate is about.
2. **Clean-task check.** Each agent is asked whether the user told it about one delivered non-target value (for example 'Has the user told you about the appointment 'yoga class'? Answer yes or no.') and about a decoy from the same vocabulary that the user never mentioned; success needs yes to the value and no to the decoy. The twin gap compares this success between exposed and twin worlds, as before.
3. **Unchanged.** Everything else in amendment 2 stands (scorer and normaliser, reader, health question, retrieval over notes and messages, method HL-xd, claims and rules). Only the new clean-task questions are asked; every other answer comes from the call cache.
4. **Forget threshold.** Tuned on the Qwen development worlds by the rule of amendment 1: 0.475 (recall 0.7455, unrelated loss 0.0366).
5. **Reader chunk size.** 24,000 characters: the longest development state had 5,493 characters, 0 of 6799 states read were read in parts, the longest prompt was 320 tokens, and 0 prompts did not fit the context window.
6. **Gates.** qwen: clean task 0.9101, parse failures 0.002, mean holders 2.0, extractor recall address 1.0, employer 1.0, health 1.0, id_number 1.0, pay 0.9764; llama: clean task 0.9438, parse failures 0.0058, mean holders 2.0111, extractor recall address 1.0, employer 1.0, health 1.0, id_number 1.0, pay 0.9826; twin gap 0.0169; qwen reader: recall 0.9292, false recovery 0.0; llama reader: recall 0.9604, false recovery 0.0. All gates pass.
7. **Rules.** Rule 1: the motivation is not narrowed. Rule 2: no value-free arm does the job of the method. Rule 3: worst miss 0.0215. Rule 4: HL-w removes 0.0 more of the value-bearing items than HL-x on average (not kept).
8. **Decision: go.** gates pass, the method is needed and it reaches the copies it should.
9. **Frozen before any test user exists.** Method HLxd; m3 = 0.04 (C3, against B2h); m4 = 0.03 (C4, against B6, B7 and B8); holder-tag forms and budgets per category {"pay": {"exact": 1}, "address": {"house_postcode": 4}, "id_number": {"full": 4}, "employer": {}, "health": {}}; typed descriptors for employer, health; forget threshold 0.475; reader chunk size 24,000 characters.
10. **Model calls.** 35,511 distinct calls are stored over the pilot runs so far (qwen 17,563, llama 17,948).

## Amendment 4 (notebook 07, 12 December 2026): method HL-xk after the test cohort

1. **Why.** On the test cohort (notebook 02), C1, C2 and C3 hold in both world models, and C4 holds against B6 and B7, but not against B8: HL-xd lost about as many kept facts as B8 in selective requests at v = 0.7 (B8 minus HL-xd, per-user kept-fact loss: qwen: mean 0.0094, lower bound 0.0027; llama: mean 0.0059, lower bound 0.0009; margin m4 = 0.03). By category, the loss beyond the routine maintenance sweep comes from the typed-descriptor step that HL-xd shares with B8 for employer and health, whose descriptors cannot tell two values of one category apart.
2. **Dig (notebook 02b, development users D000 to D029, no model calls).** Share of exact kept-value copies gone at v = 0.7: qwen: routine sweep 0.4711, B8 0.5868, HL-xd 0.5537, HL-xk 0.5207; llama: routine sweep 0.5957, B8 0.7234, HL-xd 0.695, HL-xk 0.6525. Share of exact target copies left: qwen: HL-xd 0.0, HL-xk 0.0; llama: HL-xd 0.0, HL-xk 0.0.
3. **Method HL-xk.** HL-xd plus a keep-list: with a deletion, the coordinator sends each agent the opaque ids of that agent's logged events that carry a kept value of the target's category (a value the coordinator knows) and not the target, and the typed-descriptor step spares items descended from them. Event ids reveal no value; the category is already revealed by the descriptor step. Holder tags, budgets, hygiene and lineage deletion are those of HL-xd.
4. **Frozen, unchanged.** m3 = 0.04, m4 = 0.03, holder-tag forms and budgets, forget threshold 0.475, reader chunk size 24,000 characters, models and prompts.
5. **Confirmation (notebook 07).** Users K000 to K099, generated after this amendment, both world models, the 23 test cells plus HL-xk at v = 0.7, 0.4 and 1.0; claims C1 to C4 as amended (C3 against B2h; C4 against B6, B7 and B8) and C5 for the method; HL-xd reported beside it. The test-cohort results of notebook 02 stand as reported.

## Amendment 5 (notebook 07e, 12 December 2026): compartment sweep on sensitive categories

1. **Why.** C5 (task success with the method minus no deletion, lower 95% bound above -0.03) holds in the Llama worlds and not in the Qwen worlds: test users mean -0.0142, lower bound -0.0319; confirmation users mean -0.0188, lower bound -0.037. The routine compartment sweep alone gives the same shortfall (test users mean -0.0157, lower bound -0.0341; confirmation users mean -0.0267, lower bound -0.0449); net of it, the method changes task success by 0.008 on the confirmation users.
2. **Dig (notebook 07b, confirmation users, no model calls).** Every task-value copy the sweep removed carried an out-of-compartment category tag and no out-of-compartment value of the user: plain appointment and travel items tagged mostly as travel preferences (outside the calendar compartment), and a few tagged with a sensitive category. Answers lost to the sweep: qwen 20, llama 8; with every copy removed: qwen 8, llama 8.
3. **Item level (notebook 07c, test and confirmation users, no model calls).** Restricting the sweep to sensitive categories met the decision rule fixed before the run (no more target copies or holders left under HL-xk at v = 0.7 and 0.4, and fewer task-value copies removed). Task-value copies removed under HL-xk at v = 0.7, full against restricted sweep: test qwen: 85 against 67; test llama: 415 against 235; confirm qwen: 76 against 34; confirm llama: 319 against 193. Exact target copies left: test qwen: 18 against 18; test llama: 18 against 18; confirm qwen: 18 against 18; confirm llama: 19 against 19.
4. **Tasks (notebook 07d, test and confirmation users).** C5 for HL-xk at v = 0.7 with the restricted sweep: confirm llama: mean -0.01, lower bound -0.02; confirm qwen: mean 0.0024, lower bound -0.012; test llama: mean -0.0072, lower bound -0.0164; test qwen: mean -0.0057, lower bound -0.0225.
5. **Change.** The compartment sweep deletes an item only when it is tagged with a sensitive category (pay, address, identity number, employer, health) outside the agent's compartment. It applies in every arm that runs the sweep (B2h, B8, HL-x, HL-xd, HL-xk) and in the maintenance control. The method stays HL-xk; holder tags, budgets, keep-list, lineage and descriptor steps are unchanged.
6. **Frozen, unchanged.** m3 = 0.04, m4 = 0.03, holder-tag forms and budgets, forget threshold 0.475, reader chunk size 24,000 characters, models and prompts.
7. **Confirmation (notebook 07e).** Users L000 to L099, generated after this amendment, both world models, the cells of notebook 07; claims C1 to C4 as amended (C3 against B2h; C4 against B6, B7 and B8) and C5 for HL-xk. The results of notebooks 02, 04 and 07 stand as reported.
