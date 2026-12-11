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
