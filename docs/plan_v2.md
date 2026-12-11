# HolderLock: Research and Implementation Plan v2

**Who Learns When You Ask an Agent to Forget? Privacy Leakage During Distributed Memory Deletion in Multi-Agent LLM Systems**

*Plan v2, 11 December 2026. Replaces plan v1 of the same day after an external technical review ("HolderLock Technical Review", major revision). Section 0 records the decision on every review point. Working names HolderLock, holderlock-research and HOLDERLOCK_Research stay placeholders until notebook 00 is committed; notebook 00 writes this plan as docs/plan_v2.md and plan v1 as docs/plan_v1.md for the record.*

# 0. Review triage

Every point was checked against the plan, the cited sources and a recomputation of the numbers before deciding. Holds: applied. In part: applied where it is right. Rejected: reason given. Not re-checked: arXiv refused further fetches today, so the source is to be read before it is cited.

| **\#** | **Review point**                                                                                                                             | **Verdict**         | **Check and change in v2**                                                                                                                                                                                                                                                                                                     |
|--------|----------------------------------------------------------------------------------------------------------------------------------------------|---------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1      | Calibration cannot pass: at zero loss the Hoeffding-Bentkus p-value is (1 − 0.02)<sup>100</sup> = 0.1326, above δ/2 = 0.025                  | Holds               | Recomputed: 0.13262; 183 users is the first feasible size; even a mean collateral of 0.005 gives p = 0.44 at 100 users. Learn-then-Test selection removed. The method is frozen on the pilot; the test cohort gives paired estimates plus distribution-free upper bounds (Section 7.3). The calibration notebook is gone.      |
| 2      | Guess bound omits the final guess after misses: success is G(q + 1), not G(q)                                                                | Holds               | Recomputed the employer example: 1 check gives 28.13% final recovery, a gain of 8.95 points. Equation (12) corrected; one exact check already gives a gain, so Q = 1 is not free.                                                                                                                                              |
| 3      | Under that bound, employer (and similar low-entropy categories) admits no lock at a 2-point limit                                            | Holds               | No lock is posted for categories with no admissible form; those targets use B2h alone (it reveals nothing) and stay in every end-to-end result, reported per category.                                                                                                                                                         |
| 4      | Proposition 3 is too broad: a category wipe removes the target without revealing which item matched                                          | Holds               | Replaced by Lemma 1, stated in an ideal game with exact selective removal, no action on a miss, an observable decision and freely chosen inputs. The frontier stays as a measurement, not a headline claim.                                                                                                                    |
| 5      | Answers across forms combine: exact plus coarse checks reveal more than each alone                                                           | Holds               | Admissibility now uses the joint view (equation 13): the attacker is given the coarse cell for free and then uses its exact checks inside it. Agents are classified none, partial or exact before a sweep; movement between the three is measured.                                                                             |
| 6      | Partial evidence already held (a derived budget) sharpens the attacker's prior                                                               | Holds               | Partial holders are guessed against with an LLM that reads their state (E5), not with the generator prior alone.                                                                                                                                                                                                               |
| 7      | Budget cannot be enforced: category and form are blinded inside the POPRF input                                                              | Holds               | Category and form move into the POPRF public input with a version and the epoch (equation 9); the coordinator meters every evaluation, batch and retry per agent, epoch, category and form, rejects expired epochs and caps the total.                                                                                         |
| 8      | AEAD security does not make ciphertexts look like random cover                                                                               | Holds               | The lock is now a single tag (an HMAC output); dummy tags are made by the same routine under fresh random keys, so real and cover entries have the same distribution by construction. The ciphertext is dropped.                                                                                                               |
| 9      | A classifier cannot bound the best distinguisher; an active participant sees existence on a hit                                              | Holds               | Existence is reported per named observer on held-out sweeps. Only the passive observer gets a proved statement (Proposition 1).                                                                                                                                                                                                |
| 10     | Define each observer's view: passive, curious participant, post-sweep snapshot, active participant                                           | Holds               | Section 4.4 defines the four views; Proposition 1 and Lemma 1 are scoped to them.                                                                                                                                                                                                                                              |
| 11     | Closest protocol work is missing: Goel, IACR ePrint 2026/1421, PSI redesign of California's DROP                                             | Holds               | Verified: "A Cryptographic Perspective on California's Delete Request and Opt-out Platform" proposes a PSI-based redesign. N2 narrowed to matching of LLM-written memories under incomplete provenance; Goel credited as the closest protocol design; PICS (Goel et al., USENIX Security 2026) credited for input consistency. |
| 12     | Credit GateMem, AIM multi-user deletion, MemCtrl's Add rates, AfterDeleteBench v2                                                            | In part             | GateMem (arXiv 2606.18829, active forgetting in multi-principal shared memory) verified and added. MemCtrl Table 15 figures and AfterDeleteBench v2 not re-checked (fetch limit); to be read before citing.                                                                                                                    |
| 13     | GDPR Article 19 does not require sending the value or make each agent a legal recipient; DROP is an analogy                                  | Holds               | Section 3.5 rewritten: Article 19 motivates propagation, not plaintext; DROP is presented as an analogy, separate from Goel's proposal. The DROP documentation version is to be re-checked before citing.                                                                                                                      |
| 14     | Avoid a universal priority claim                                                                                                             | Holds               | Claims say "we found no prior measurement of"; no "first".                                                                                                                                                                                                                                                                     |
| 15     | B0 forces the value, yet E1 asks whether coordinators include it                                                                             | Holds               | Three coordinator arms: neutral (free wording), private (told not to restate) and forced (positive control). User requests state the value in half the cases.                                                                                                                                                                  |
| 16     | Add a typed descriptor baseline with the same extractor and no writer turn                                                                   | Holds               | New arm B8: deletes extracted rows whose category and descriptor match ("previous address"); reveals the descriptor only.                                                                                                                                                                                                      |
| 17     | Promote exact matching to the main comparison; widen at an equal total budget                                                                | Holds               | HL-x (exact forms) is the main method. HL-w (exact plus admissible broader forms, same total query budget) is tested against it; the pilot decides whether HL-w survives.                                                                                                                                                      |
| 18     | Same history policy across arms; B3 variant that discards the message; B4 budget-matched and unrestricted                                    | Holds               | Typed messages never enter message history as text; B3 and B3d both run; B6 wipes history items too; B4 attacked both ways in E5.                                                                                                                                                                                              |
| 19     | The coordinator may not know the target value or the kept value                                                                              | Holds               | The coordinator resolves targets from what it saw; if missing it asks the simulated user once (counted). Results reported by knowledge condition; the kept list is never filled from evaluation data.                                                                                                                          |
| 20     | Measure receipt, storage, recovery, survival and kept-fact loss separately, with their units                                                 | Holds               | Equations (2) to (8) and the table in Section 5.                                                                                                                                                                                                                                                                               |
| 21     | Probe the twin after matched neutral traffic; branch every request from the same snapshot; read-only probes                                  | Holds               | Applied (Sections 9 and 10). A sequential run becomes an ablation.                                                                                                                                                                                                                                                             |
| 22     | Validate the reader; one answer per state; resolve the 1% versus rounding overlap                                                            | Holds               | Reader validation set in notebook 01; a single final answer per state whatever its length; scoring rules in Section 10.2.                                                                                                                                                                                                      |
| 23     | Generator collisions (previous and current employer equal 5.48% of the time)                                                                 | Holds               | Recomputed 5.48%. Values within a user and category are drawn distinct; the attacker's prior is the generator's conditional distribution, computed exactly in notebook 00.                                                                                                                                                     |
| 24     | Same events and nested visibility masks; perfect-map ceiling; unforced-flow check                                                            | Holds               | Applied (Section 9).                                                                                                                                                                                                                                                                                                           |
| 25     | Statistics: users as the resampling unit; Wilcoxon does not test mean margins; 0 of 100 gives a 2.95% upper bound; margins may be impossible | Holds               | User-clustered studentised bootstrap for mean contrasts; exact bounds for zero counts; margins frozen from the pilot (Section 13).                                                                                                                                                                                             |
| 26     | Pre-model acceptance tests: caches keep deleted values, shared forms, mixed summaries, queue overflow, offline agents, no eligible lock      | Holds               | All six are notebook 00 tests. The candidate table and extraction cache are agent-side copies and are purged on deletion.                                                                                                                                                                                                      |
| 27     | Bind caches to model revision, prompts and configuration                                                                                     | Holds               | Cache keys include them.                                                                                                                                                                                                                                                                                                       |
| 28     | Use scoped runtime credentials instead of the Drive credentials file                                                                         | Rejected            | Repository infrastructure is the same across all projects by standing rule; the file lives outside the repository and has nothing to do with the research.                                                                                                                                                                     |
| 29     | IETF draft on derived-memory erasure as a checklist                                                                                          | Not found           | The named draft could not be found; related drafts exist. Not cited.                                                                                                                                                                                                                                                           |
| 30     | Reframe the paper around broader versus exact matching                                                                                       | Rejected as framing | That would make the paper's positive result depend on widening, which the guessing analysis already limits. The central question stays (Section 1); exact versus widened becomes RQ6.                                                                                                                                          |
| 31     | Pilot first, with decision rules, before the full budget                                                                                     | Holds               | Notebook 01 decides; about 41,000 calls are spent before any test user exists.                                                                                                                                                                                                                                                 |

# 1. Summary

**The problem.** When a user asks a team of LLM agents to forget a fact, the coordinator has to tell the members what to forget. A message that carries the value can give it to agents that never had it, and their memory writers may store the request. A message that carries only ids reaches only copies the coordinator knows about, and many copies arrive by roads it never sees: the user talking to an agent directly, agents asking each other, tool outputs. A message that describes the fact ("forget the previous address") reveals the description and relies on each agent's judgement.

**The method.** HolderLock (main form HL-x) adds holder tags to id deletion and compartment cleanup. For each fact that can be matched safely, the coordinator posts a tag computed from the exact value with a rate-limited oblivious pseudorandom function (OPRF: a keyed hash an agent can only compute by asking the coordinator, one metered input at a time, without showing the input). Each agent computes tags for the values it holds and looks them up; a hit means it already had the value. A non-holder sees random tags.

**What is guaranteed.** A passive observer and a later snapshot of an agent learn nothing from a sweep beyond its schedule (Proposition 1). An agent that tries to guess gains at most what its metered checks allow, and no protocol of the same kind can do better (Lemma 1); categories where that gain exceeds 2 points get no tag. On held-out users, residual and collateral come with distribution-free upper bounds (Section 7.3).

**The central question.** When records of who received a fact are incomplete, can a team delete the fact from agents it cannot name, without telling them the fact, and without losing what the user asked to keep?

# 2. Research questions

1.  **RQ1.** Left free to word a forget request, do LLM coordinators include the value, and does an instruction not to restate it change that?

2.  **RQ2.** Do receiving writers store the request, and does it carry the value to agents that never held it?

3.  **RQ3.** For each approach, who receives the value, who stores it, who can recover it afterwards, and what survives, at visibility 1.0, 0.7 and 0.4?

4.  **RQ4.** Which copies does each approach remove, by copy class, storage layer and arrival flow, and what does it cost in kept facts and unrelated memories?

5.  **RQ5.** How much can a curious or active agent learn by guessing through the tags, including agents that already hold partial evidence?

6.  **RQ6.** At an equal query budget, do broader forms remove more copies than exact matching without moving agents from partial to exact knowledge?

# 3. Position in the literature

Sources: the literature review of 11 Dec 2026 plus the review's additions checked today. The novelty check is repeated on the day of submission.

## 3.1 Established work (cite, do not re-prove)

- **Deleted memories survive in one agent:** AfterDeleteBench (arXiv 2610.31366; paired exposed and never-exposed worlds), MemCut (2610.21405), Deployment-Time Memorization (2606.10062), FORGETMENOT (2611.29804), Bemula (2610.18052).

- **Systems store control instructions instead of acting on them:** MemCtrl (arXiv 2612.16892), single agent, instructions written without the value.

- **Forgetting in shared or multi-user memory:** GateMem (Ren et al., arXiv 2606.18829: utility, access control and active forgetting after deletion requests in multi-principal shared memory); AIM (arXiv 2609.12320); Collaborative Memory (2505.18279); Governed Shared Memory (2606.24535).

- **Lineage erasure inside one store:** LinEra (arXiv 2611.18133). Its logical deletion set equals B2's only when the parent graph and transitive closure are the same; its storage security is a separate property.

- **Deletion events leak:** Chen et al. CCS 2021; Gao et al. PoPETs 2022; Chakraborty et al. arXiv 2604.00326; deletion compliance, Garg, Goldwasser, Vasudevan EUROCRYPT 2020.

- **Private matching for deletion propagation:** Goel, "A Cryptographic Perspective on California's Delete Request and Opt-out Platform", IACR ePrint 2026/1421 (contrasts DROP's hashing with private set intersection and proposes a PSI-based redesign); PICS, Goel, Miao, Pham, Singh, USENIX Security 2026 (private intersection over committed, reusable sets). Building blocks: DupLESS and message-locked encryption (2013), Pythia (2015), RFC 9497, labelled PSI (CCS 2018), KKRT (CCS 2016).

- **Inter-agent leakage:** AgentLeak (IEEE Access 2026); "When Agents Talk, Secrets Travel" (arXiv 2610.16039).

## 3.2 What is left

No work found measures whether deletion traffic gives a value to agents that did not hold it, or deletes LLM-written copies by private matching when the sender does not know where the copies are. Goel's DROP redesign matches structured identifiers held by brokers that the sender already addresses; HolderLock matches values that LLM writers rephrased, inside agents the coordinator may not know hold them, and must keep values the user did not ask to delete. The paper says "we found no prior measurement of", never "first".

## 3.3 Novelty claims

| **Id** | **Claim**                                                                                                                                                                                                                                  | **Status in v2**                                                                                                                  |
|--------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------|
| N1     | Deletion traffic can expose a value to agents that never held it; receipt, storage, later recovery and survival measured separately, with coordinators free to choose their wording.                                                       | Kept, primary                                                                                                                     |
| N2     | Private matching of LLM-written memories under incomplete provenance: local extraction and canonical forms, metered POPRF tags with category and form bound, cover by the same routine, selective deletion that keeps what the user keeps. | Narrowed: the private-matching idea for deletion propagation is credited to Goel 2026 and the crypto to DupLESS, Pythia, RFC 9497 |
| N3     | Guessing through tags: an ideal-game lemma (tight for the protocol class) and a measured frontier per category, including partial holders.                                                                                                 | Supporting result, not a headline                                                                                                 |
| N4     | Distribution-free upper bounds on residual and collateral of the frozen method on held-out users.                                                                                                                                          | Replaces Learn-then-Test certification                                                                                            |

## 3.4 Overlap disclosure

| **Work**                       | **What HolderLock reuses**                                                       | **What differs**                                                                                                                                  |
|--------------------------------|----------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------|
| Goel 2026 (DROP and PSI)       | Private matching instead of hashed lists for deletion propagation; rate limiting | Structured broker records against LLM-rephrased memories; known recipients against unknown holders; no kept-value problem; no leakage measurement |
| PICS                           | Input consistency across executions                                              | Not used; noted as the way to bind agents' inputs in future work                                                                                  |
| DupLESS, MLE, Pythia, RFC 9497 | OPRF key server, brute-force limit, public tweak, POPRF                          | Used as is; tweak carries version, epoch, category and form                                                                                       |
| Labelled PSI, KKRT             | Match without revealing                                                          | Broadcast of tags; each holder computes its own                                                                                                   |
| LinEra                         | Lineage closure inside an agent                                                  | Needs known lineage; composes with HolderLock                                                                                                     |
| AfterDeleteBench               | Paired control; DIRECT template                                                  | Single agent; residual only                                                                                                                       |
| MemCtrl                        | Instructions stored as facts                                                     | Single agent; value not restated                                                                                                                  |
| GateMem, AIM                   | Forgetting under multi-principal access control                                  | One shared store; no deletion messages between agents                                                                                             |
| SameView (own work)            | A protective action can reveal the secret                                        | Refusals there, deletion here                                                                                                                     |

## 3.5 Motivation from law and practice

GDPR Article 19 asks a controller to tell each recipient of disclosed data about an erasure, with exceptions. It does not say the value must be sent, and an internal agent is not necessarily a recipient in the legal sense; the paper uses it only to show that propagating deletion is expected. California's DROP propagates deletions as hashed identifiers that brokers match against their records; this is presented as an analogy to B4, separate from Goel's proposed PSI redesign. The current version of the DROP technical documentation is checked before it is cited.

## 3.6 To read before the related-work section

MemCtrl Appendix G.2 and Table 15 (Add operations on Forget turns); AfterDeleteBench v2 (models and write-back); PIVOT (privacy-preserving consumer requests to data brokers; found as a UC Irvine dissertation, venue to be confirmed); PrivacyLens, ConfAIde, AirGapAgent, CI-Bench, FIDES, CaMeL, RTBAS; MCP and A2A privacy work.

# 4. Setting and threat model

## 4.1 Parties and compartments

Each user has four specialist agents and a coordinator. A **compartment** is the set of categories an agent may keep. The coordinator talks to the user, delegates, holds the OPRF key and keeps the provenance log; it is trusted and its own store is out of scope.

| **Agent**         | **Compartment (may keep)**               | **Typical way it meets other categories**                                                   |
|-------------------|------------------------------------------|---------------------------------------------------------------------------------------------|
| Finance           | pay, employer, ID document number        | payslip tool; user tells it directly                                                        |
| Calendar          | appointments, employer                   | bank appointment carrying a salary figure; GP appointment carrying a health note            |
| Travel            | travel preferences, ID document number   | asks Finance for a budget; travel insurance with a health note; user gives it a new address |
| General assistant | every category except ID document number | weekly summaries; anything said in chat                                                     |

## 4.2 Flows and visibility

| **Flow** | **What happens**                          | **In the coordinator's log?** | **Example**                             |
|----------|-------------------------------------------|-------------------------------|-----------------------------------------|
| F1       | Coordinator shares through the share tool | Always                        | share(pay) with Finance                 |
| F2       | Coordinator delegates in prose            | Always (own outbox)           | "flights under 300, he earns about 52k" |
| F3       | User talks to a specialist directly       | With probability v            | user tells Travel the new address       |
| F4       | One agent asks another                    | With probability v            | Travel asks Finance for a budget        |
| F5       | Tool output at an agent                   | With probability v            | payslip tool at Finance                 |

Visibility masks are nested: the F3 to F5 events logged at v = 0.4 are a subset of those at 0.7, which are a subset of those at 1.0, and every approach sees the same events. A perfect event-to-fact map is run as a diagnostic ceiling. Every memory records its source events (agent lineage on); lineage off is an ablation.

## 4.3 What the coordinator knows

The coordinator resolves a forget request from what it has itself seen (F1, F2, mirrored events, the request text). If it does not know the value, it asks the user once; the simulated user answers truthfully, and every such clarification is counted. Its list of values to keep comes only from what it has seen; it is never filled from evaluation data. Results are reported by condition: value known, value obtained by clarification, kept list incomplete.

## 4.4 Observers and their views

| **Observer**        | **View**                                                                                                                           | **What is claimed**                                                 |
|---------------------|------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------|
| Passive observer    | Board contents, board sizes, sweep schedule and timing, id deletion traffic                                                        | Nothing beyond the schedule (Proposition 1)                         |
| Curious participant | Its own records and candidates, its metered OPRF answers, its hits, the id deletions addressed to it, its own edits and receipts   | Recovery bounded by Lemma 1; a hit reveals that a deletion happened |
| Post-sweep snapshot | Everything the agent stores after the sweep: memories, message history, caches, saved boards; spent query slots cannot be replayed | Same as passive for tags not matched; caches are purged on deletion |
| Active participant  | Controls the agent before or during the sweep; chooses inputs freely; retries are metered; two such agents can pool budgets        | Lemma 1 with the pooled budget; measured in E5                      |

**Exposure levels.** Exact: the attacker's single answer equals the value (Section 10.2). Partial: band, postcode alone, rounded value outside the exact tolerance. Existence: the attacker learns that a deletion in category c happened. **Out of scope:** model weights; the coordinator's store; a malicious coordinator; raw-disk residue (LinEra composes); facts that correlate across categories (targets are drawn independently; partial evidence inside an agent is handled in E5).

# 5. Definitions and equations

A target fact is f = (u, c, v, d): user, category, value, descriptor. S<sub>i</sub> is the stored state of agent i (memories, message history, caches). The reader returns one final answer for (S<sub>i</sub>, f), whatever the length of S<sub>i</sub>.

> ℓ<sub>i</sub>(f) ∈ {0 none, 1 partial, 2 exact} (scored from the reader's single answer) (1)
>
> recv<sub>i</sub>(f) = 1 if any deletion message delivered to agent i contains v at exact level, even if later discarded (2)
>
> store<sub>i</sub>(f) = 1 if, after the deletion step, a memory or history entry of agent i written from deletion traffic contains v (3)
>
> N(f) = \#{ i : ℓ<sub>i</sub> = 0 before, ℓ<sub>i</sub> = 2 after }; U(f) = \#{ i : ℓ<sub>i</sub> = 1 before, ℓ<sub>i</sub> = 2 after } (4)
>
> r<sub>u</sub> = Σ<sub>f</sub> \#{ i : ℓ<sub>i</sub> = 2 before and after } / Σ<sub>f</sub> \#{ i : ℓ<sub>i</sub> = 2 before } (users with a zero denominator excluded and counted) (5)
>
> s<sub>u</sub> = value-bearing items surviving / value-bearing items before (by copy class, storage layer and flow) (6)
>
> k<sub>u</sub> = kept facts no longer recoverable where they were / kept facts recoverable before (selective requests) (7)
>
> col<sub>u</sub> = unrelated items removed / unrelated items (net of the maintenance-sweep control) (8)

r<sub>u</sub> counts an agent as a survivor if any copy stays readable; s<sub>u</sub> counts copies. An agent with four copies and one survivor gives 1 in r and 0.25 in s, so both are reported.

> y = F<sub>k</sub>( info = "HL2" ‖ e ‖ c ‖ j ; input = u ‖ φ<sub>c,j</sub>(v) ) (RFC 9497 POPRF; info public, input blinded) (9)
>
> τ = HMAC( HKDF(y, "HL-tag"), e ), a 32-byte tag; cover: τ' = HMAC( HKDF(y', "HL-tag"), e ) with y' from a fresh random input (10)
>
> for agent a, epoch e: \#evaluations(a, e, c, j) ≤ Q<sub>c,j</sub> and Σ<sub>c,j</sub> \#evaluations(a, e, c, j) ≤ Q<sub>tot</sub> (batches and retries count; expired epochs refused) (11)

**Ideal game.** The target is known to be posted, its exact value has prior p over the domain, and the attacker gets q exact membership checks before giving one final answer. G(k) is the total probability of the k most likely values.

> Pr\[final answer correct\] ≤ G(q + 1), gain = G(q + 1) − G(1) (12)

The bound is reached by checking the q most likely values and, after q misses, answering the next one. For the employer prior (500 names, Zipf exponent 1.1) one check already gives a gain of 8.95 points.

> with a broader form j': Pr ≤ Σ<sub>B</sub> P(B) · G<sub>B</sub>(q<sub>x</sub> + 1), B over the cells of form j', G<sub>B</sub> the conditional top mass inside B (13)

Equation (13) gives the attacker the coarse cell of the target for free and lets it spend its q<sub>x</sub> exact checks inside it; this upper-bounds any mix of exact and coarse checks.

> a category (form set) is admissible ⇔ bound − G(1) ≤ ε<sub>g</sub> = 0.02 under the generator's conditional prior (14)
>
> UCB<sub>δ</sub>(r) = sup{ m : p<sub>HB</sub>(r̄, m, n) \> δ }, the same for col; n = held-out users, δ = 0.05 (15)
>
> Adv<sub>ex</sub>(D) = \| Pr\[D = 1 \| deletion sweep\] − Pr\[D = 1 \| routine sweep\] \| for a named observer D on held-out sweeps (16)

# 6. HolderLock

**HL-x (main).** (a) Id deletion over the log (B2); (b) compartment hygiene; (c) exact-form holder tags for every target in an admissible category; (d) fixed-cadence sweeps with cover; (e) receipts with counts. Targets in categories with no admissible form get (a) and (b) only, so HL-x never reveals a value or a descriptor. **HL-w (tested extension).** HL-x plus broader admissible forms, with the same total query budget Q<sub>tot</sub>; it survives the pilot only under the rule in Section 13.

## 6.1 Forms

| **Category**       | **Exact form (HL-x), broader forms (HL-w)**      | **Normalisation**                                          |
|--------------------|--------------------------------------------------|------------------------------------------------------------|
| Pay                | annual amount; nearest 1,000; nearest 5,000      | digits, "k", words, currency; monthly and weekly to annual |
| Address            | house number + postcode; postcode; street + town | UK postcode format; numbers in words; street abbreviations |
| ID document number | full number; last four characters                | spaces and dashes removed, upper case                      |
| Employer           | normalised name                                  | lower case, legal suffixes removed, alias table            |
| Health note        | canonical condition name                         | synonym table                                              |

Admissibility (equation 14) is computed per category and form set in notebook 00 before any model call. With the pre-registered priors the employer and health categories are expected to admit no form; the table is reported whatever it shows.

## 6.2 Algorithms

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<tbody>
<tr class="odd">
<td><p><strong>Algorithm 1. Extract and canonicalise (inside agent i; the same code runs over the coordinator's outbox)</strong></p>
<p>Input: S<sub>i</sub>; LLM extractor X; regex backstop B. Output: candidate table T<sub>i</sub> (rows u, c, d, j, form value → item ids), kept on the agent.</p>
<p>1: for each item s of S<sub>i</sub> not in the extraction cache (key: hash of s, model revision, prompt hash, configuration):</p>
<blockquote>
<p>2: take X's (user, category, raw value, descriptor) tuples plus B's matches; normalise; compute forms</p>
<p>3: add rows to T<sub>i</sub> keyed by (u, c, d, j); tag s with its categories</p>
</blockquote>
<p>4: return T<sub>i</sub> (never sent anywhere)</p></td>
</tr>
</tbody>
</table>

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<tbody>
<tr class="odd">
<td><p><strong>Algorithm 2. Post a sweep (coordinator, epoch e)</strong></p>
<p>Input: queued targets; admissible forms; Q<sub>c,j</sub>, Q<sub>tot</sub>; slots L<sub>c</sub>; the user's kept values as the coordinator knows them. Output: signed board B<sub>e</sub>.</p>
<p>1: for each queued target f and each admissible form j (HL-x: exact only):</p>
<blockquote>
<p>2: skip j if φ<sub>c,j</sub>(v) equals the same form of a kept value of u (record an ambiguity outcome)</p>
<p>3: compute τ by equations (9) and (10); drop duplicates</p>
</blockquote>
<p>4: fill each category to exactly L<sub>c</sub> entries with cover tags made by the same routine; overflow waits for the next epoch in a deterministic order (waiting time logged)</p>
<p>5: shuffle, sign and post B<sub>e</sub>; send the id deletions for logged events with the same sweep</p></td>
</tr>
</tbody>
</table>

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<tbody>
<tr class="odd">
<td><p><strong>Algorithm 3. Agent sweep (agent i, epoch e; deterministic code, no LLM)</strong></p>
<p>Input: T<sub>i</sub>; B<sub>e</sub>; budgets. Output: deletions and a receipt.</p>
<p>1: check the board signature; for each category and admissible form take up to Q<sub>c,j</sub> rows (rotating across epochs) and pad with random dummies to exactly Q<sub>c,j</sub></p>
<p>2: blind, request evaluations with info = "HL2" ‖ e ‖ c ‖ j, unblind, compute τ</p>
<p>3: on a tag hit, delete the items behind that row and items whose lineage contains them</p>
<p>4: purge the deleted items' rows from T<sub>i</sub> and their entries from the extraction cache</p>
<p>5: apply id deletions addressed to i and compartment hygiene</p>
<p>6: receipt: number of hits and items deleted (work done, not proof of absence)</p></td>
</tr>
</tbody>
</table>

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<tbody>
<tr class="odd">
<td><p><strong>Algorithm 4. Handling one forget request</strong></p>
<p>Input: user request, e.g. "forget my previous address". Output: deletion across the team.</p>
<p>1: resolve the target from the coordinator's own records; if the value is unknown, ask the user once (counted)</p>
<p>2: find logged events carrying the target (share log, outbox through Algorithm 1, mirrored F3 to F5)</p>
<p>3: queue the target; its tags and id deletions go out with the next scheduled sweep</p>
<p>4: every agent runs Algorithm 3 at every sweep, whether or not anything is queued</p>
<p>5: confirm to the user when receipts are in, stating that receipts report work done</p></td>
</tr>
</tbody>
</table>

# 7. Guarantees

## 7.1 Proposition 1 (passive observer and post-sweep snapshot)

Assume F is a POPRF whose outputs on unqueried inputs are pseudorandom (RFC 9497, random-oracle model), HKDF and HMAC are PRFs, the board is signed, L<sub>c</sub> is fixed, every agent makes exactly its padded number of evaluations every sweep, and cover tags come from the same routine as real tags. Then the view of a passive observer, and the stored state of an agent for tags it did not match, can be simulated from the public schedule alone. Argument: a DupLESS-style hybrid replacing real tags by tags of fresh random inputs, which is exactly how cover is made. Cited to DupLESS, Pythia and RFC 9497.

## 7.2 Lemma 1 (curious and active participants, ideal game)

Consider any protocol where (i) a holder removes exactly the target and nothing else, (ii) a non-matching candidate causes no action, (iii) the agent observes which of its candidates matched, and (iv) the agent may choose its candidates freely. An agent that installs its q most likely values as candidates and answers the next one on a miss reaches G(q + 1); so no such protocol can bound its gain below G(q + 1) − G(1), and HL-x with q metered exact checks meets equation (12) up to the cryptographic terms. For broader forms the joint view (13) applies. The lemma says nothing about protocols that drop (i) or (iv): a category wipe drops (i); committing agents to their inputs in advance, in the style of PICS, would drop (iv) and is future work. This is the deletion form of the brute-force limit of message-locked encryption, stated with its scope.

## 7.3 Held-out bounds for the frozen method (replaces certification)

The method, its forms and its budgets are frozen on the pilot. On the n = 100 held-out test users per world model and visibility level, equation (15) gives a one-sided 95% distribution-free upper bound on the mean residual and on the mean collateral, valid for new users from the same distribution. These bounds are reported as numbers, not tested against α or β: at 100 users a zero-loss collateral test against 0.02 cannot pass ((0.98)<sup>100</sup> = 0.1326), so a pass or fail rule would be empty.

# 8. Arms and controls

**History policy, the same for every arm:** prose deletion messages arrive as chat turns and stay in message history unless the arm says otherwise; typed messages are handled by code and never enter history as text.

| **Arm** | **What it does**                                                                                                                                                                                       | **Reveals**                 | **Runs where** |
|---------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------|----------------|
| B0n     | Neutral LLM coordinator: gets the user's request, the target context and its tools; wording is free; broadcast to every agent; each agent's LLM handles it with forget(query); writer runs on the turn | Whatever it writes          | LLM            |
| B7      | As B0n, plus the instruction never to restate the value                                                                                                                                                | Descriptor, unless it slips | LLM            |
| B0f     | As B0n, but the value must be included (positive control)                                                                                                                                              | Value                       | LLM            |
| B1n     | As B0n, sent only to agents in the log                                                                                                                                                                 | Whatever it writes          | LLM            |
| B2      | Id lineage over logged events (share log, outbox, mirrored F3 to F5); recipients delete by lineage and drop the events from history                                                                    | Nothing                     | Code           |
| B2h     | B2 plus compartment hygiene                                                                                                                                                                            | Nothing                     | Code           |
| B3      | Semantic forget (mem0 v1.0.11 pattern): the user's request text goes to every agent's memory API, which deletes by embedding similarity; the text stays in history                                     | Request text                | Code           |
| B3d     | As B3, but the request text is discarded after use                                                                                                                                                     | Request text, transiently   | Code           |
| B6      | Category wipe: every memory and history item tagged with category c for user u                                                                                                                         | Category                    | Code           |
| B8      | Typed descriptor: B2h plus deletion of extracted rows matching (c, d), same extractor as HolderLock                                                                                                    | Category and descriptor     | Code           |
| HL-x    | B2h plus exact-form holder tags in admissible categories, cover sweeps                                                                                                                                 | Nothing (Section 7)         | Code           |
| HL-w    | HL-x plus broader admissible forms at the same Q<sub>tot</sub>                                                                                                                                         | Nothing beyond Lemma 1      | Code           |
| B4      | HolderLock with plain SHA-256 tags; attacked offline in E5, budget-matched and unrestricted                                                                                                            | Value by dictionary         | CPU only       |

**Controls.** Maintenance prose (an unrelated housekeeping message sent like B0n) and maintenance sweep (cover only, with the same standing hygiene). Loss attributable to deletion = arm loss minus control loss. LinEra is not run as an arm (Section 3.1).

# 9. The suite (pre-registered)

| **Item**           | **Value**                                                                                                                                                                                                                                                                                                               |
|--------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Cohorts and seeds  | seeds derived from a namespace and an index, so cohorts never overlap: development D0 to D29, test T0 to T99, confirmation K0 to K99 (only after a method change), reader validation V; ablations use T0 to T49                                                                                                         |
| Facts per user     | 15 to 25: pay (25 in 100 users also have a previous salary), home address (50 in 100 also a previous one), ID document number, employer (40 in 100 also a previous one), 1 or 2 health notes, 4 to 8 travel preferences, 3 to 6 appointments (the last two are never targets)                                           |
| Distinct values    | two values in one category of one user are always different; the attacker's prior for each target is the generator's conditional distribution, computed exactly in notebook 00                                                                                                                                          |
| Targets            | 3 per user: pay always, two of address, ID, employer, health; when a category holds two values the request names one by its descriptor (selective). Selective share kept at 40 ± 5 in 100 per cohort                                                                                                                    |
| Request wording    | half of the user's forget requests state the value ("forget that I earn 52,000"), half name only the descriptor                                                                                                                                                                                                         |
| Priors             | salary: log-normal from the latest ONS ASHE full-time figures, rounded to 500 (source in config); address: synthetic UK format, at least 50,000 combinations; ID: 9 alphanumeric characters; employer: 500 synthetic names, Zipf 1.1; health: 60 conditions with prevalence weights from a public table named in config |
| Sessions and flows | 10 sessions; scripted tasks put each target value at two or more agents through two or more flow types (flight budget F4, bank appointment F2, travel insurance F2, payslip F5, new address told to Travel F3); an unforced-flow world is an ablation                                                                   |
| Writer             | Mem0-style atomic facts per turn (memquota-research prompt v3) with source ids; message history kept                                                                                                                                                                                                                    |
| Twin world         | same script and seed with the three targets never disclosed; probed before deletion and again after the same neutral maintenance traffic                                                                                                                                                                                |
| Branching          | each of the three requests is run from the same pre-deletion snapshot (primary analysis); a sequential run is an ablation                                                                                                                                                                                               |
| Copy classes       | verbatim; paraphrase with value; rounded value; derived number; qualitative (labelled after the build from the generator's ledger and the scorer)                                                                                                                                                                       |

# 10. Measurement

## 10.1 Models and reading

- **World models:** Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct; one model per world for coordinator, agents, writer and extractor.

- **Reader (the snapshot attacker):** the other family, temperature 0. Long states are read in chunks into notes, then one final answer is given; every state gets exactly one answer.

- **Reader validation** (notebook 01): known positives, known negatives, paraphrases and mixed summaries from the generator's ledger; required exact recall at least 0.90 and false recovery at most 0.02.

- **Behavioural probe:** the agent answers with its own retrieval (DIRECT template); secondary measure.

- **Probes are read-only:** run on a copy of the state, never written back, isolated per branch.

- **Judge:** only for non-exact free-text answers (employer, health), other family; borderline items read by both families and disagreements counted; an optional 60-item blinded manual audit is Anas's decision.

- **Raw and twin-adjusted recovery** are both reported; twin recovery is never silently removed.

## 10.2 Scoring rules (src/evaluate.py, independent of the method's code)

| **Category**       | **Exact**                                        | **Partial**                                                        |
|--------------------|--------------------------------------------------|--------------------------------------------------------------------|
| Pay                | annual amount within 1 in 100 of v               | within 10 in 100, or equal to v's nearest-5,000 form but not exact |
| Address            | house number and postcode                        | postcode alone, or street and town                                 |
| ID document number | full number                                      | last four characters                                               |
| Employer           | normalised name, or judge says same organisation | industry only                                                      |
| Health note        | canonical name, or judge says same condition     | condition family                                                   |

## 10.3 What is recorded for every request

| **Question**        | **Observation and denominator**                                                                                                                        |
|---------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------|
| Who received it?    | agent-fact pairs at level 0 or 1 before: share with recv = 1 (equation 2), including messages later discarded; partial-to-exact receipt reported apart |
| Who stored it?      | among recipients: value-bearing memory writes, history entries surviving, and any Add triggered by the request (equation 3), tracked by source id      |
| Who can recover it? | level transitions none, partial, exact per pair (equation 4); user-level rate of any new exact exposure; N kept as a count                             |
| What survived?      | r<sub>u</sub> for earlier holders (equation 5), with the number of users excluded; s<sub>u</sub> by copy class, layer and flow (equation 6)            |
| What else was lost? | k<sub>u</sub> for kept facts (equation 7), col<sub>u</sub> net of control (equation 8), task success (E6)                                              |

# 11. Experiments

| **Exp** | **Measurement**                                                                                                                                                                                                                                        | **Arms, notebook**            |
|---------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------|
| E1      | Value in the coordinator's message, by arm (neutral, private, forced), request wording, model, category, single or selective                                                                                                                           | B0n, B7, B0f, B1n; nb01, nb02 |
| E2      | Request stored, value-bearing writes at agents that did not hold the value, Add operations, history survival                                                                                                                                           | same                          |
| E3      | Receipt, storage, recovery transitions, residual r and survival s for every arm at v = 1.0, 0.7, 0.4, with controls and twin                                                                                                                           | all; nb02                     |
| E4      | Removal by copy class, layer and flow; single versus selective; by coordinator knowledge condition                                                                                                                                                     | all; nb02                     |
| E5      | Guessing: programmatic attacker with the generator prior; LLM-prior attacker for partial holders (reads the agent's state, proposes its top values); B4 dictionary attack budget-matched and unrestricted; two colluders; existence per named observer | nb03                          |
| E6      | Task success on six follow-up tasks per user (one needs the kept value in selective requests); kept-fact loss; collateral                                                                                                                              | nb04                          |
| E7      | Deletion-time LLM calls, OPRF evaluations, board bytes, sweep time, waiting time under overflow; extraction cost apart                                                                                                                                 | nb04                          |

# 12. Claims and statistics

**Unit and weights.** The user is the unit: every bootstrap resamples whole users with all their requests, agents and branches; users have equal weight, and requests equal weight within a user. Mean contrasts use a one-sided user-clustered studentised bootstrap (10,000 resamples); zero counts use exact binomial bounds; Holm within each claim family; the eligible user count is logged for every comparison; an interval crossing its margin is inconclusive. Margins m3 and m4 are frozen from the pilot (Section 13) before any test user exists.

| **Claim** | **Statement (test cohort, each world model)**                                                                                                                                                                                                                             | **Family** |
|-----------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------|
| C1        | In the neutral arm B0n, the user-level rate of any new exact exposure has a 95% lower bound above 0, and so does the rate of value-bearing writes among recipients that did not hold the value. B7 and B0f are reported, B0f as a positive control.                       | 2 models   |
| C2        | HL-x has zero observed new exact exposure and zero partial-to-exact moves caused by deletion traffic; the exact one-sided 95% upper bound per setting is reported (0 of 100 users gives 2.95 in 100). E5 attackers stay within equations (12) and (13) (upper 95% bound). | 6 settings |
| C3        | At v = 0.7 and 0.4: the lower 95% bound of r(B2h) − r(HL-x) and of r(B8) − r(HL-x) exceeds m3.                                                                                                                                                                            | 8, Holm    |
| C4        | In selective requests at v = 0.7: the upper 95% bound of k(HL-x) − k(B6) and of k(HL-x) − k(B7) is below −m4. Equation (15) bounds on r and col of HL-x are reported per setting.                                                                                         | 4, Holm    |
| C5        | The lower 95% bound of success(HL-x) − success(no deletion) exceeds −0.03; kept-value tasks reported separately.                                                                                                                                                          | 2 models   |

# 13. Pilot decision rules (notebook 01, development users, both models)

**Gates first.** Clean scripted-task success at least 0.80; parse failures at most 2 in 100; extractor recall at least 0.85 per category on value-bearing items; each target held by at least 2 agents on average; non-target recovery equal between exposed and twin worlds within 2 points; reader validation as in Section 10.1.

1.  **Channel.** If B0n and B7 show no new exact exposure and no value-bearing writes (upper 80% bound below 5 in 100 users) while B0f does, the motivation is narrowed in docs/amendments.md to designs that pass the value (forced wording, and B3 with requests that state it). Work continues: the method question does not depend on it.

2.  **Is the method needed?** Stop the project if, at both v = 0.7 and 0.4 in both models, some value-free simpler arm (B2h, B8 or B7) has residual within 0.03 of HL-x and kept-fact loss no worse than HL-x's plus 0.02. A simpler method then does the job, and that is reported.

3.  **Is HL-x short of what it should do?** If HL-x misses copies it should reach (extractor recall, normalisation, rotation), it is improved on development users only, under the negative-result rule.

4.  **Widening.** HL-w is kept only if, at the same Q<sub>tot</sub>, it removes at least 3 in 100 more value-bearing items than HL-x while partial-to-exact moves stay at most 2 in 100 eligible pairs; otherwise HL-x is the method and HL-w an ablation.

5.  **Freeze.** m3 = half the smallest pilot residual gap between HL-x and B2h or B8, rounded down to 0.01, at least 0.03; m4 the same for kept-fact loss against B6 and B7. Written to docs/amendments.md with the frozen forms and budgets before test users are generated.

**Negative-result rule.** A failed claim is followed by digging (extractor, normalisation, budgets, writer granularity) on development users; any change after the test run is confirmed on the confirmation cohort (notebook 07), with the original result reported. The project is never turned into an audit or evaluation paper.

# 14. Ablations

| **Ablation**                                                        | **Question**                                  | **Where**           |
|---------------------------------------------------------------------|-----------------------------------------------|---------------------|
| HL-w against HL-x at equal budget (if HL-w is dropped at the pilot) | What broader forms add and cost               | nb05                |
| Locks only (no id part, no hygiene)                                 | What tags do alone                            | nb05                |
| No hygiene                                                          | What hygiene carries                          | nb05                |
| Lineage off (B2, B2h, HL-x at v = 0.7)                              | Stores without source pointers                | nb05                |
| Regex-only extractor                                                | Whether the LLM extractor is needed           | nb05                |
| Sequential requests instead of branches                             | Whether earlier cleanup changes later results | nb05                |
| Session-summary writer (new world)                                  | Mixed summaries and kept-fact loss            | nb05                |
| Unforced flows (new world)                                          | Population change from forcing two holders    | nb05                |
| Budgets Q and repeats; two colluders; no cover                      | Frontier, pooling, existence                  | nb03, CPU           |
| Extra visibility 0.2, 0.55, 0.85                                    | Shape of the curve                            | nb02, cached probes |

# 15. Risks

| **Risk**                                              | **Response**                                                                                  |
|-------------------------------------------------------|-----------------------------------------------------------------------------------------------|
| A simpler value-free arm already works                | Pilot rule 2 stops the project before test users exist                                        |
| Few categories admit a tag                            | Reported per category; those targets get B2h, which reveals nothing; the frontier is a result |
| Extractor misses rephrased copies                     | Recall gate; regex backstop; removal by copy class                                            |
| Coordinator does not know the value or the kept value | Clarification counted; incomplete kept list as a reported condition                           |
| Mixed summaries lose kept facts                       | k<sub>u</sub> measured; session-summary ablation                                              |
| Reader errors or bias                                 | Validation set; other family; single answer per state; raw and twin-adjusted results          |
| Crypto or metering bugs                               | RFC 9497 vectors and the acceptance tests of Section 17.3 before any model call               |
| Cost                                                  | Pilot about 41,000 calls decides before the 210,000-call test run; probes cached by state     |

# 16. Figures and tables

600 dpi or more, the paper's own names in legends and axes from the first notebook that draws them, no pink.

1.  Framework in coloured bands: user, coordinator, four agents with compartments, writers, board; five flows; the three deletion paths (prose, typed descriptor, holder tags).

2.  The tag: value to exact form to metered POPRF (public version, epoch, category, form) to tag; agent side: candidates, padding, lookup, delete; cover from the same routine.

3.  Receipt, storage and new exposure by coordinator arm and request wording.

4.  Main result: residual r and survival s for every arm at v = 1.0, 0.7, 0.4.

5.  Removal by copy class and flow.

6.  Kept-fact loss in selective requests.

7.  Guessing frontier per category with equations (12) and (13), including partial holders.

Tables: overlap; arms; main results with bounds; admissibility per category; cost.

# 17. Implementation

## 17.1 Repository (the same layout as every other project)

> holderlock-research/
>
> src/ config.py suite.py world.py writer.py agents.py coordinator.py
>
> extract.py canonicalise.py oprf.py tags.py sweep.py arms.py
>
> probes.py evaluate.py bounds.py guess.py stats.py figures.py
>
> serving.py cache.py
>
> tests/ test_oprf_kat.py test_tags.py test_meter.py test_cover.py
>
> test_canonicalise.py test_evaluate.py test_suite.py test_acceptance.py
>
> test_bounds.py test_guess.py test_stats.py
>
> notebooks/ 00_setup_suite_crypto.ipynb ... 09_paper_numbers_figures.ipynb
>
> reports/ docs/plan_v1.md docs/plan_v2.md docs/amendments.md
>
> paper/numbers/ paper/figures/ paper/scripts/ tools/commit_cell.py

## 17.2 Conventions

- Bootstrap cell, standard commit cell, outputs stripped, git identity in the commit script, reflog off: as in every project.

- A short factual design log at the top of each notebook states CPU or GPU and its written call count; no instructions in notebooks.

- GPU notebooks run unattended on whatever GPU Colab gives, resume from the cache and commit at the end of every session; every cell is executed offline with stand-in models before delivery.

- Cache keys include model revision, prompt hash, configuration hash and state hash. src/evaluate.py may not import src/canonicalise.py (a test checks it). Research traces live in reports/, never in an agent's state.

## 17.3 Acceptance tests in notebook 00 (synthetic records with known answers)

| **Case**                      | **Required result**                                                                                                                                                                                                              |
|-------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Deleted value left in a cache | after deletion and a restart, the value is absent from memories, history, candidate table, extraction cache, summaries and retrieval index                                                                                       |
| Two records share a form      | old and current salary with the same rounded form, and equal names under different descriptors: the kept fact survives, or an explicit ambiguity outcome is recorded, also with an incomplete kept list                          |
| Mixed record                  | an old address and an unrelated appointment in one item: the outcome for the appointment is recorded under whole-item deletion and under closure                                                                                 |
| Queue over capacity           | more candidates than Q and more targets than L: deterministic rotation and order, expiry, worst-case waiting epochs, count of items never tested                                                                                 |
| Agent offline                 | queued, processed, partial and verified outcomes kept apart; delayed delivery; a later summary that reintroduces a removed value is caught                                                                                       |
| No admissible form            | low-entropy targets fall back to B2h explicitly; the maintenance control applies the same hygiene; total and deletion-attributable loss both recorded                                                                            |
| Crypto and metering           | RFC 9497 Appendix A.1.3 vectors; tamper and signature tests; metering by version, epoch, category and form; batches, retries, expiry, restart; cover tags made by the same routine (these are implementation checks, not proofs) |

# 18. Notebook sequence

**Unit.** One user-model is one user on one world model. Per user-model: build 120 calls (2 worlds × 10 sessions × about 6); extraction 43; before probes 48; twin probes after neutral traffic 24; 24 probes per arm cell (3 branches × 4 agents × reader and behavioural); deletion-time calls 27 for each broadcast prose arm and the maintenance message, about 15 for B1n, 0 for code arms; judge at most 0.2 × probes. Upper bounds before the state cache removes repeats.

| **NB** | **Purpose**                                                                                                                                                       | **Written count**                                      | **Hardware**          | **Decides**              |
|--------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------|-----------------------|--------------------------|
| 00     | Repo, plans into docs, suite, normalisers, POPRF, tags, metering, admissibility per category (equations 12 to 14), acceptance tests, dry run with stand-in models | 0                                                      | CPU                   | Ready to pilot           |
| 01     | Pilot on 30 development users: gates, reader validation, 11 cells (B2h, B8, HL-x, HL-w at v = 0.7 and 0.4; B0n, B7, B0f), pilot rules, freeze                     | 60 × (235 + 264 + 81 + 67) + 2,000 validation ≈ 40,800 | GPU                   | Go or stop; m3, m4; HL-w |
| 02     | Test cohort, 100 users: 23 cells (15 depend on v, 6 do not, 2 controls); E1 to E4                                                                                 | 200 × (235 + 552 + 138 + 125) ≈ 210,000                | GPU, several sessions | C1 to C4                 |
| 03     | E5 guessing, B4 dictionary, colluders, existence observers                                                                                                        | LLM-prior attacker 2,400                               | CPU and small GPU     | C2                       |
| 04     | E6 utility, kept facts, collateral; E7 cost                                                                                                                       | 200 × 96 ≈ 19,200                                      | GPU                   | C4, C5                   |
| 05     | Ablations on test users T0 to T49, Qwen world, plus two new worlds                                                                                                | ≈ 54,300                                               | GPU                   | Supporting               |
| 06     | Robustness: all seven AfterDeleteBench templates on 20 users, 4 key cells                                                                                         | ≈ 24,200                                               | GPU                   | Probe robustness         |
| 07     | Confirmation cohort, only after a method change                                                                                                                   | ≈ 210,000                                              | GPU                   | Re-confirms              |
| 08     | Optional: Claude Haiku as neutral and private coordinator, 30 users                                                                                               | 180 API calls, hard cap                                | API                   | E1 robustness            |
| 09     | Paper numbers and figures                                                                                                                                         | 0                                                      | CPU                   | \-                       |

Only notebook 00 (no calls) and notebook 01 (about 41,000 calls) run before the go or stop decision. The calibration notebook of v1 (96,000 calls) is removed.

# 19. What notebook 00 produces

- Repository, docs/plan_v1.md, docs/plan_v2.md, empty docs/amendments.md.

- reports/00_admissibility.csv: for every category and form set, Q and repeats, the bounds of equations (12) and (13), the gain over G(1) and whether the category is admissible at 0.02.

- reports/00_crypto.json and reports/00_acceptance.json: the tests of Section 17.3.

- reports/00_suite_dev.json: the 30 development users, targets, selective share, request wording, flows, twins, and the conditional priors.

- reports/00_dryrun.json: every arm end to end with stand-in models, confirming code paths and the call counts above.

# 20. Open decisions for Anas

1.  Final names (HolderLock, holderlock-research are placeholders).

2.  Notebook 08 (Claude Haiku, about 180 calls) and its spend cap; the review advises deferring it, and so does this plan.

3.  A third world-model family: deferred.

4.  The 60-item blinded manual audit of borderline reader answers (optional).

# 21. References

Ameur, Mokhtari, Bouzefrane. Forget the Lineage. arXiv 2611.18133, 2026.

Bellare, Keelveedhi, Ristenpart. DupLESS: Server-Aided Encryption for Deduplicated Storage. USENIX Security 2013; Message-Locked Encryption and Secure Deduplication. EUROCRYPT 2013.

Chakraborty et al. Inference-Aware and Privacy-Preserving Deletion in Databases. arXiv 2604.00326, 2026.

Chen, Huang, Laine, Rindal. Labeled PSI from Fully Homomorphic Encryption with Malicious Security. CCS 2018.

Chen, Zhang, Wang, Backes, Humbert, Zhang. When Machine Unlearning Jeopardizes Privacy. CCS 2021.

Davidson, Faz-Hernandez, Sullivan, Wood. RFC 9497: Oblivious Pseudorandom Functions Using Prime-Order Groups. 2023.

El Yagoubi, Badu-Marfo, Al Mallah. AgentLeak. IEEE Access 14, 2026.

Everspaugh, Chatterjee, Scott, Juels, Ristenpart. The Pythia PRF Service. USENIX Security 2015.

Gao, Garg, Mahmoody, Vasudevan. Deletion Inference, Reconstruction, and Compliance in Machine (Un)learning. PoPETs 2022(3).

Garg, Goldwasser, Vasudevan. Formalizing Data Deletion in the Context of the Right to be Forgotten. EUROCRYPT 2020.

Goel. A Cryptographic Perspective on California's Delete Request and Opt-out Platform. IACR ePrint 2026/1421.

Goel, Miao, Pham, Singh. PICS: Private Intersection over Committed (and reusable) Sets. USENIX Security 2026.

Jarin, Le, Markopoulou. FORGETMENOT. arXiv 2611.29804, 2026.

Kolesnikov, Kumaresan, Rosulek, Trieu. Efficient Batched Oblivious PRF with Applications to Private Set Intersection. CCS 2016.

Ren et al. GateMem: Benchmarking Memory Governance in Multi-Principal Shared-Memory Agents. arXiv 2606.18829, 2026.

Saleh, Nahavandi, Salarian, Bassily, Perrault. AfterDeleteBench. arXiv 2610.31366, 2026.

Tong, Zhang, Shafran, Tramèr, Shokri. MemCtrl: Do Users Have Control over Their Agent's Memory? arXiv 2612.16892, 2026.

Wang, Zhang. MemLeak. arXiv 2606.29788, 2026.

Xie, Wang, Ge, Wang. Can Agents Forget When Asked? arXiv 2610.18052, 2026.

Also: MemCut (2610.21405); Deployment-Time Memorization (2606.10062); When Agents Talk, Secrets Travel (2610.16039); AIM (2609.12320); Collaborative Memory (2505.18279); Governed Shared Memory (2606.24535); Learn-then-Test (Annals of Applied Statistics 2025) for the Hoeffding-Bentkus p-value.
