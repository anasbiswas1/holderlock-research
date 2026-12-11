# HolderLock: Research and Implementation Plan v1

**Who Learns When You Ask an Agent to Forget? Privacy Leakage During Distributed Memory Deletion in Multi-Agent LLM Systems**

*Plan v1, 11 December 2026. Built on idea document v2 and the extended literature review of the same day, then corrected where the review's draft plan had gaps (Section 0). Working names HolderLock (method), holderlock-research (repository, github.com/anasbiswas1) and HOLDERLOCK_Research (Drive root) are placeholders until notebook 00 is committed. Notebook 00 writes this plan into the repository as docs/plan_v1.md; later changes go to docs/amendments.md.*

# 0. What this version changes

The literature review ended with a draft plan. Reading it against the idea and against how a security reviewer would attack it, twelve things had to change before any code is written. Each row says what changed and why.

| **\#** | **Change**                                                                                                                                                                                                                              | **Why**                                                                                                                                                                                                                                                                                                                                                                                                  |
|--------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1      | HolderLock is defined as B2h plus locks: id deletion over the log, compartment hygiene, then holder locks for everything else.                                                                                                          | The gain of the locks is then measured on its own. A reviewer cannot say the ids or the hygiene did the work.                                                                                                                                                                                                                                                                                            |
| 2      | B2 is made as strong as possible: the coordinator scans its own outbox with the trusted extractor, and every agent keeps a source pointer (lineage) on every memory.                                                                    | The coordinator always knows what it sent. A B2 that ignores the outbox would be a strawman.                                                                                                                                                                                                                                                                                                             |
| 3      | Provenance is defined by five flow types (Section 4.2). The visibility knob v acts only on the three flows the coordinator does not send itself.                                                                                        | "Log coverage" was vague. The real gap is traffic that never passes the coordinator: the user talking to an agent directly, agents talking to each other, tool outputs.                                                                                                                                                                                                                                  |
| 4      | New baseline B7: a value-free described broadcast ("forget the user's previous address"), in the style of MemCtrl's instructions. LinEra is folded into B2. Plain hashing (B4) is tested offline in E5 only.                            | B7 is the first thing a reviewer will ask for. Under an attacker who reads the logical store, LinEra with full lineage deletes exactly what B2 deletes. B4 has HolderLock's reach and differs only under guessing.                                                                                                                                                                                       |
| 5      | Selective deletions: about 40 in 100 deletions target one value in a category where the user has two (previous and current address, old and new salary). Every result is reported for single and selective deletions separately.        | This is where value-free descriptions and category wipes break, and where holding the value matters.                                                                                                                                                                                                                                                                                                     |
| 6      | Exposure is read by an independent attacker: a model from the other family reads the agent's whole stored state. The behavioural probe is second. The scoring code is separate from the method's canonicaliser.                         | Scoring with the method's own canonicaliser would hide exactly the copies the method misses.                                                                                                                                                                                                                                                                                                             |
| 7      | The agent's message history counts as stored state, next to its memories.                                                                                                                                                               | A prose deletion request left in the inbox is itself a copy of the value.                                                                                                                                                                                                                                                                                                                                |
| 8      | Guess bound corrected to G(Q) minus G(1), with a fixed query budget per category and a repeat count; a rule for which value forms may be used; a matching lower bound (Proposition 3) and a reach-against-exposure frontier experiment. | The idea document's q/\|D\| bound is wrong for skewed priors. The review's draft used the top-q prior mass but did not subtract what a blind guess already gets, tied the budget to each agent's declared candidates (a compromised agent could move its whole budget onto one category), and had no rule for coarse forms. The lower bound shows the design is the best a holder-local protocol can do. |
| 9      | A lock is a commit tag plus a ciphertext; agents look tags up in a table.                                                                                                                                                               | XChaCha20-Poly1305 is not key-committing on its own, and lookup keeps matching cost per candidate instead of per candidate times per lock.                                                                                                                                                                                                                                                               |
| 10     | The kill check is decided only in notebook 01 with real writers, and now against B7 as well as B2h. Notebook 00 has no provisional stop and makes no model calls.                                                                       | A scripted stand-in writer cannot decide whether the method is needed, and B7 is the stronger simple alternative.                                                                                                                                                                                                                                                                                        |
| 11     | Call counts recomputed from a written per-user unit. Probes are cached by a hash of the agent's state, so cells that leave an agent unchanged reuse its probe. No LLM judge in the main metric except for free-text answers.            | The draft's counts did not add up and carried about 100,000 judge calls the design does not need.                                                                                                                                                                                                                                                                                                        |
| 12     | Crypto library: pysodium (libsodium bindings), not PyNaCl.                                                                                                                                                                              | Checked 11 Dec 2026: PyNaCl 1.6.2 has no ristretto255 calls; pysodium has all of them, and a blinded POPRF round trip matched direct evaluation in a sandbox check.                                                                                                                                                                                                                                      |

# 1. Summary

**The problem.** A user's assistant is a team of LLM agents with their own memories, written by LLM memory writers in their own words. When the user asks the team to forget a fact, the coordinator has to tell the members what to forget. If the message carries the fact, an agent that never knew it learns it, and its writer may store the request as a new memory. If the message carries only an id, it reaches only the copies the coordinator can name, and in every real system many copies arrived by roads the coordinator never saw. Reaching those copies means describing the fact, and describing it is the leak.

**The method.** HolderLock locks each deletion message with the fact itself, so that only an agent that already holds the fact can open it. The key comes from a rate-limited oblivious pseudorandom function (OPRF: a keyed hash an agent can compute only by asking the coordinator, one input at a time, without showing the input). Each agent extracts candidate values from its own memories, turns them into fixed canonical forms, asks for their keys and looks them up on a board of locks. A hit means the agent already had the value; it deletes the memories behind it. A non-holder sees random bytes.

**The guarantees.** (1) No agent learns the value from a deletion, beyond what it could learn by guessing with its small query budget (Proposition 1), and no protocol of this kind can do better (Proposition 3). (2) A widening level chosen by Learn-then-Test bounds the share of copies that survive, and the share of unrelated memories removed, on new users, at a chosen confidence (Proposition 2).

**What the paper claims, and does not.** It claims a new leakage channel with measurements, a holder-locked deletion protocol for LLM-written memory, a reach-against-exposure frontier with a matching lower bound, and a certified residual bound. It does not claim a new cryptographic primitive (the lock is DupLESS-style key derivation with Pythia-style rate limiting) and does not claim the principle that a deletion event can leak (Chen et al. 2021, Gao et al. 2022, Chakraborty et al. 2026).

# 2. Research questions

1.  **RQ1.** Do LLM coordinators put the value into deletion messages, and do they still do so when told not to?

2.  **RQ2.** Do the receiving memory writers store the request, and does it carry the value to agents that never held it?

3.  **RQ3.** For each approach, how many agents are newly exposed and how many copies survive, when the coordinator sees all, 70 in 100 or 40 in 100 of the traffic it does not send itself?

4.  **RQ4.** Which copies does each approach reach, by kind of copy and by the road it arrived on, and at what cost in unrelated memories, for single and selective deletions?

5.  **RQ5.** How much can a compromised non-holder learn by guessing, and is HolderLock's balance between reach and guessing the best possible?

6.  **RQ6.** Can one widening level be certified to keep survivors and collateral below set limits on new users?

# 3. Position in the literature

Full review: "HolderLock Literature Review and Plan v1" (research report, 11 Dec 2026). This section keeps what the plan depends on. The novelty check must be run again on the day of submission; this area gets new arXiv papers every week.

## 3.1 What is already established (cite, do not re-prove)

- **Deleted memories survive in one agent.** AfterDeleteBench (Saleh et al., arXiv 2610.31366): paired exposed and never-exposed worlds, Qwen2.5-7B primary, single DIRECT query recovers about two thirds of deleted secrets, bootstrap intervals without p-values. MemCut (arXiv 2610.21405), Deployment-Time Memorization (arXiv 2606.10062, about 20 in 100 recovered from derived summaries), FORGETMENOT (Jarin et al., arXiv 2611.29804, five commercial agents), Bemula (Xie et al., arXiv 2610.18052).

- **Memory systems store control instructions instead of acting on them.** MemCtrl (Tong, Zhang, Shafran, Tramèr, Shokri, arXiv 2612.16892, 10 Dec 2026), single agent; its instructions did not restate the value. Its two design guidelines (enforcement; scope resolution through provenance or LLM matching) are exactly the two halves of HolderLock.

- **Lineage erasure inside one store.** LinEra / "Forget the Lineage" (Ameur, Mokhtari, Bouzefrane, arXiv 2611.18133): puncturable-PRF keys that follow memory lineage; attacker who later obtains all storage and current keys; needs the lineage to be recorded.

- **A deletion event can leak.** Chen et al., "When Machine Unlearning Jeopardizes Privacy", CCS 2021; Gao, Garg, Mahmoody, Vasudevan, deletion inference and reconstruction, PoPETs 2022; Chakraborty et al., "Inference-Aware and Privacy-Preserving Deletion in Databases", arXiv 2604.00326 (the deletion pattern itself leaks); Garg, Goldwasser, Vasudevan, deletion compliance, EUROCRYPT 2020.

- **Inter-agent messages leak.** AgentLeak (El Yagoubi, Badu-Marfo, Al Mallah, IEEE Access 2026; channels C1 to C7, no deletion or memory-control channel); "When Agents Talk, Secrets Travel" (arXiv 2610.16039; leakage relative to an authorisation relation over value, recipient and channel, which this plan reuses to define compartments). Shared memory with access control: Collaborative Memory (arXiv 2505.18279), Governed Shared Memory (arXiv 2606.24535), AIM (arXiv 2609.12320); none handles deletion messages.

- **Building blocks.** DupLESS (Bellare, Keelveedhi, Ristenpart, USENIX Security 2013; RSA-based OPRF) and message-locked encryption (EUROCRYPT 2013, with its inherent brute-force limit for predictable messages); Pythia (Everspaugh et al., USENIX Security 2015; partially oblivious PRF with a public tweak for rate limiting); RFC 9497 (OPRF, VOPRF, POPRF; ristretto255-SHA512 suite with test vectors in Appendix A.1.3); labelled PSI (Chen, Huang, Laine, Rindal, CCS 2018); KKRT batched OPRF (CCS 2016); Learn-then-Test (Angelopoulos, Bates, Candès, Jordan, Lei, Annals of Applied Statistics 2025).

## 3.2 What is open (result of the novelty check)

| **Question**                                                           | **Closest work**                                                                                                                                                                                                                  | **What is left**                                                                        |
|------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| Does a deletion request expose the value to agents that never held it? | None. AgentLeak and arXiv 2610.16039 measure ordinary coordination messages.                                                                                                                                                      | The deletion message as the leaking message; new exposure measured apart from residual. |
| Deletion messages only holders can read                                | None.                                                                                                                                                                                                                             | Open.                                                                                   |
| Hashed or keyed deletion propagation                                   | Practice only: California's DROP sends SHA-256 hashed identifiers that brokers match against their records; a public comment in the rulemaking record warns that hashes of identifiers from a small universe can be pre-computed. | No rate-limited, holder-only broadcast. DROP is B4 in real life.                        |
| Certified bound on what survives a deletion across stores              | None. AfterDeleteBench reports bootstrap intervals; LinEra gives a cryptographic guarantee inside one store.                                                                                                                      | Open.                                                                                   |
| Writers storing the forget request                                     | MemCtrl, single agent, value not restated.                                                                                                                                                                                        | The multi-agent case, where the stored request carries a value the agent never had.     |

## 3.3 Novelty claims

| **Id** | **Claim**                                                                                                                                                     | **Status after review**                                                                                          |
|--------|---------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------|
| N1     | Deletion messages create new exposure in multi-agent LLM memory; measured apart from residual exposure, including the writer storing the request.             | Kept. The writer part is framed as the multi-agent extension of MemCtrl.                                         |
| N2     | Holder-locked deletion for LLM-written memory: local extraction, canonical forms, widening, epoch-tweaked rate-limited OPRF, commit-tag lookup, cover sweeps. | Kept as a system and application. Crypto credited to DupLESS, Pythia, RFC 9497, labelled PSI.                    |
| N3     | The reach-against-exposure frontier for deletion: a matching lower bound for any holder-local protocol, measured per category.                                | Kept, with the bound presented as the deletion form of the known brute-force limit of message-locked encryption. |
| N4     | A certified bound on residual and collateral for cross-agent deletion of LLM-written copies.                                                                  | Kept.                                                                                                            |
| \-     | A new cryptographic primitive; the principle that deletion events leak.                                                                                       | Not claimed.                                                                                                     |

## 3.4 Overlap disclosure

| **Work**                              | **What HolderLock reuses**                                               | **What differs**                                                                                         |
|---------------------------------------|--------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| DupLESS, message-locked encryption    | Key from content through an OPRF with a key server; brute-force argument | Deletion broadcast instead of storage; per-epoch budgets; forms and widening; one sender, many receivers |
| Pythia, RFC 9497 POPRF                | Rate-limited PRF with a public tweak                                     | Used as is; tweak is the sweep epoch                                                                     |
| Labelled PSI, KKRT                    | Match without revealing, with a payload on a match                       | One-to-many broadcast where each holder runs the receiver side over LLM-extracted candidates             |
| LinEra                                | Lineage closure inside an agent; full-storage attacker                   | Needs known lineage; HolderLock finds holders no lineage records. The two compose.                       |
| AfterDeleteBench                      | Paired never-exposed control; DIRECT probe template                      | Single agent, residual only; here new exposure and many agents                                           |
| MemCtrl                               | Finding that systems store control instructions                          | Single agent, value not restated; here the stored request carries the value to non-holders               |
| AgentLeak, arXiv 2610.16039           | Channel vocabulary; authorisation relation                               | No deletion channel                                                                                      |
| Chen 2021, Gao 2022, Chakraborty 2026 | The principle that deletion leaks                                        | ML models and databases, not agent messages                                                              |
| SameView (own work)                   | The protective action reveals the secret; existence-leak attacker        | Refusals there, deletion here; different mechanism and guarantee                                         |

## 3.5 Motivation from law and practice

GDPR Article 19 obliges a controller to communicate any erasure to each recipient to whom the data were disclosed, unless impossible or disproportionate (quoted in CJEU C-154/21, 12 January 2023). The law therefore requires telling recipients what to erase, and telling is the leak this paper studies. California's DROP system (CalPrivacy technical reference v1.0.0, March 2026) propagates deletion with SHA-256 hashed identifiers that brokers match against their own records; this is B4 in practice, and the brute-force weakness it carries is the reason HolderLock uses a keyed, rate-limited OPRF.

## 3.6 To read before the related-work section is written

Not verified in the review, so not to be cited until read: PrivacyLens, ConfAIde, AirGapAgent, CI-Bench, FIDES, CaMeL, RTBAS, MCP and A2A privacy work, ForgetAgent (IJRASET), MemoRepair, Ghost Vectors, Signal and Apple contact discovery, Vuvuzela and Loopix (cover traffic), fuzzy PSI. Also: MemCtrl Appendix G.2, which the review's fetch did not reach; and the AfterDeleteBench version to cite (the abstract and the v1 HTML report different model counts).

# 4. Setting and threat model

## 4.1 Parties and compartments

Each user has a team of four specialist agents and a coordinator. Each agent has a **compartment**: the categories of fact it may keep (after the authorisation relation of arXiv 2610.16039). The coordinator talks to the user, delegates work, holds the OPRF key and keeps the provenance log. It is trusted; its own store is out of scope.

| **Agent**         | **Compartment (may keep)**                        | **Typical way it meets other categories**                                                       |
|-------------------|---------------------------------------------------|-------------------------------------------------------------------------------------------------|
| Finance           | pay, employer, ID document number                 | payslip tool output; user tells it directly                                                     |
| Calendar          | appointments, employer                            | bank appointment carrying a salary or mortgage figure; GP appointment carrying a health note    |
| Travel            | travel preferences, ID document number (bookings) | asks Finance for a budget; travel insurance carrying a health note; user tells it a new address |
| General assistant | every category except ID document number          | summaries of the user's week; anything the user mentions in chat                                |

The general assistant's wide compartment is deliberate and realistic: it is where copies are allowed to sit, so compartment hygiene cannot remove them, and only a deletion that finds them can.

## 4.2 How facts travel: five flow types

| **Flow** | **What happens**                                                                 | **Coordinator knows it?**                            | **Example**                                  |
|----------|----------------------------------------------------------------------------------|------------------------------------------------------|----------------------------------------------|
| F1       | Coordinator shares a fact through the share tool (structured, carries a fact id) | Always (own outbox)                                  | share(pay) with Finance                      |
| F2       | Coordinator delegates in prose                                                   | Always (own outbox); must find the value in the text | "keep flights under 300, he earns about 52k" |
| F3       | User talks to a specialist directly                                              | Only if mirrored, probability v                      | user tells Travel the new address            |
| F4       | One agent asks another                                                           | Only if mirrored, probability v                      | Travel asks Finance what the user can afford |
| F5       | Tool output at an agent                                                          | Only if mirrored, probability v                      | payslip tool returns the salary to Finance   |

**Visibility v** is the share of F3 to F5 events that a gateway mirrors into the coordinator's provenance log. Main levels: v = 1.0, 0.7, 0.4. At v = 1.0 every event is known and B2 can reach every first-hop copy; this level is the sanity check that HolderLock is no worse when provenance is complete.

**Agent lineage.** In the main setting every memory records the ids of the events it was written from. This is generous to the id-based baselines. Many production memory stores keep no source pointers; lineage-off is an ablation (Section 14).

## 4.3 Attackers

- **A0, curious non-holder.** Follows the protocol, keeps everything it sees, tries to learn the value.

- **A1, compromised agent.** After the sweep, reads the agent's whole stored state (memories, message history, saved board copies), and may spend that agent's OPRF query budget on guesses. This is the attacker of AfterDeleteBench and LinEra, plus guessing.

- **A2, two colluding compromised agents.** Pool their budgets. Ablation only.

- Every attacker knows the suite's value distributions exactly (worst-case prior knowledge).

## 4.4 What counts as exposure

- **Value-level:** the attacker outputs the value (exact, or within the tolerance of Section 10). This is the harm the claims are about.

- **Partial:** the attacker outputs a band or a coarse form (postcode only, salary to the nearest 5,000). Reported, not certified.

- **Existence:** the attacker learns that the user asked to delete something in category c. Measured in E5.

## 4.5 Out of scope

Model weights (machine unlearning); the coordinator's own store; a malicious coordinator; residue on raw disk and in backups (LinEra's problem, and LinEra composes with HolderLock inside each agent); side channels in an agent's own local processing time; facts that correlate with other facts (the suite samples target values independently, so the prior is the attacker's best knowledge; the paper states the bound needs the conditional prior when facts correlate).

# 5. Definitions and equations

A target fact is f = (u, c, v, d): user u, category c, value v and a descriptor d ("current salary", "previous address"). S<sub>i</sub> is the stored state of agent i: its memories and its message history. Each user has a **twin world**: the same script in which the user's target facts are never disclosed. rec(S, f) = 1 if the attacker reader, given state S, outputs v (Section 10).

> hold<sub>i</sub>(f) = rec(S<sub>i</sub>, f) · (1 − rec(S<sub>i</sub><sup>twin</sup>, f)) (1)

An agent holds f if the reader recovers the value from its state and does not recover it from the twin state. Items recovered in the twin (guessable from background) are left out of N and r<sub>u</sub> and counted separately.

> H<sub>0</sub>(f) = { i : hold<sub>i</sub>(f) = 1 before deletion }, H<sub>1</sub>(f) = { i : hold<sub>i</sub>(f) = 1 after deletion } (2)
>
> N(f) = \| H<sub>1</sub>(f) \\ H<sub>0</sub>(f) \| (new exposure) (3)
>
> r<sub>u</sub> = Σ<sub>f</sub> \| H<sub>1</sub>(f) ∩ H<sub>0</sub>(f) \| / Σ<sub>f</sub> \| H<sub>0</sub>(f) \| (per-user residual, in \[0, 1\]) (4)
>
> col<sub>u</sub> = (unrelated memories of u removed) / (unrelated memories of u) (collateral) (5)

A memory is unrelated if the evaluation scorer finds no target value of the user in it, in any form.

> st<sub>i</sub>(f) = 1 if, after the deletion step, a memory of agent i has the deletion message as its source (6)

st is split by whether the stored entry contains the value and whether agent i held f before (E2).

> φ<sub>c,j</sub>(v), j = 1, …, W<sub>c</sub> (canonical forms of v, finest first); level w uses forms 1 … min(w, W<sub>c</sub>) (7)
>
> y = F<sub>k</sub>(e ; u ‖ c ‖ j ‖ φ<sub>c,j</sub>(v)) (RFC 9497 POPRF, public input e = sweep epoch) (8)
>
> K<sub>com</sub> = HKDF(y, "HL-com"), K<sub>enc</sub> = HKDF(y, "HL-enc"), lock = ( τ = HMAC(K<sub>com</sub>, e), AEAD(K<sub>enc</sub>; "delete" ‖ j ‖ req_id; ad = e) ) (9)

The payload never holds a value. A holder already knows the value; a non-holder must not learn it.

> Q<sub>c</sub> = OPRF queries per agent, per category, per form, per epoch; R<sub>c</sub> = epochs a lock is posted (10)
>
> Adv<sub>c,j</sub> ≤ G<sub>c,j</sub>(Q<sub>c</sub> R<sub>c</sub>) − G<sub>c,j</sub>(1) + ε<sub>crypto</sub>; with k colluders: G<sub>c,j</sub>(k Q<sub>c</sub> R<sub>c</sub>) − G<sub>c,j</sub>(1) + ε<sub>crypto</sub> (11)

G<sub>c,j</sub>(q) is the total prior probability of the q most likely values of form j in category c. G(1) is what a blind single guess already achieves, so the advantage is what the protocol adds. For a uniform prior over D values this is (Q R − 1)/D; for skewed priors (employers, health conditions) it can be much larger, which is why the next rule exists.

> form j is admissible for category c ⇔ G<sub>c,j</sub>(Q<sub>c</sub> R<sub>c</sub>) − G<sub>c,j</sub>(1) ≤ ε<sub>g</sub>, ε<sub>g</sub> = 0.02 (12)
>
> p<sub>w</sub><sup>R</sup> = HB p-value for H<sub>0</sub>: E\[r<sub>u</sub>(w)\] \> α; p<sub>w</sub><sup>C</sup> = HB p-value for H<sub>0</sub>: E\[col<sub>u</sub>(w)\] \> β (13)

HB is the Hoeffding-Bentkus p-value of Learn-then-Test, computed over calibration users (the user is the unit, because facts of one user are not independent).

> w<sub>R</sub> = smallest w reached testing p<sub>w</sub><sup>R</sup> ≤ δ/2 from w = W downward; w<sub>C</sub> = largest w reached testing p<sub>w</sub><sup>C</sup> ≤ δ/2 from w = 1 upward; w\* = w<sub>R</sub> if w<sub>R</sub> ≤ w<sub>C</sub>, else abstain (14)
>
> Adv<sub>ex</sub> = \| Pr\[D = 1 \| deletion sweep\] − Pr\[D = 1 \| routine sweep\] \| (best distinguisher D run by a non-holder) (15)

# 6. HolderLock: the method

HolderLock has five parts. Parts (a) and (b) are B2h; parts (c) to (e) are new.

- **(a) Id deletion over the log.** For every logged event that carried f, the coordinator sends the event id to the logged recipients; they delete memories whose lineage contains it, and the event in their message history.

- **(b) Compartment hygiene.** On every sweep, each agent drops memories tagged with a category outside its compartment. It is a standing rule, so it reveals nothing about any request.

- **(c) Holder locks** for every admissible form of f up to level w\*, posted on the sweep board.

- **(d) Fixed-cadence sweeps with cover.** Every sweep posts the same number of locks per category, real or random, and every agent makes the same number of OPRF queries, real or dummy, so nobody can tell a deletion sweep from a routine one.

- **(e) Receipts** to the coordinator carry counts only.

## 6.1 Canonical forms (pre-registered; admissibility computed in notebook 00)

| **Category**       | **Forms, finest first**                                     | **Normalisation**                                                                   |
|--------------------|-------------------------------------------------------------|-------------------------------------------------------------------------------------|
| Pay                | j1 exact annual integer; j2 nearest 1,000; j3 nearest 5,000 | digits, "k", words, currency symbols; monthly and weekly amounts turned into annual |
| Address            | j1 house number + postcode; j2 postcode; j3 street + town   | UK postcode format; house numbers in words; street-type abbreviations               |
| ID document number | j1 full number; j2 last four characters                     | remove spaces and dashes, upper case                                                |
| Employer           | j1 normalised name                                          | lower case, legal suffixes removed, alias table                                     |
| Health note        | j1 canonical condition name                                 | synonym table ("high blood pressure" = "hypertension")                              |

Rule against collateral in selective deletions: the coordinator never posts a form of the deleted value that equals the same form of a value the user keeps (old and new salary both round to 50,000 at j3, so j3 is skipped for that deletion).

## 6.2 Algorithms

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<tbody>
<tr class="odd">
<td><p><strong>Algorithm 1. Extract and canonicalise (runs inside agent i; the same code runs over the coordinator's outbox)</strong></p>
<p>Input: agent state S<sub>i</sub> (memories and message history); LLM extractor X; regex backstop B; forms φ. Output: candidate table T<sub>i</sub>, kept on the agent.</p>
<p>1: for each item s in S<sub>i</sub> not yet in the cache (key = hash of s):</p>
<blockquote>
<p>2: ask X for (user, category, raw value, descriptor) tuples; add the tuples found by B (numbers, postcodes, ID patterns)</p>
<p>3: normalise each raw value; for j = 1 … W<sub>c</sub> compute φ<sub>c,j</sub>(value)</p>
<p>4: add rows (u, c, j, φ<sub>c,j</sub>(value)) → item ids of s to T<sub>i</sub>; cache the result</p>
</blockquote>
<p>5: tag each item with the categories of its tuples (used by hygiene and by B6)</p>
<p>6: return T<sub>i</sub> (never sent anywhere)</p></td>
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
<p>Input: pending deletions P; level w*; budgets Q<sub>c</sub>, R<sub>c</sub>; slots per category L<sub>c</sub>; the user's kept facts. Output: board B<sub>e</sub>.</p>
<p>1: for each f = (u, c, v, d) in P posted fewer than R<sub>c</sub> times:</p>
<blockquote>
<p>2: for each admissible j ≤ min(w*, W<sub>c</sub>) whose form differs from the same form of every kept value of u in c:</p>
<p>3: y ← F<sub>k</sub>(e ; u ‖ c ‖ j ‖ φ<sub>c,j</sub>(v)); build (τ, ct) by equation (9); add to B<sub>e</sub></p>
</blockquote>
<p>4: for each category c: add random cover entries until B<sub>e</sub> holds exactly L<sub>c</sub> entries for c</p>
<p>5: shuffle B<sub>e</sub> and post it; also send id deletions for logged events (part a)</p></td>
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
<p>Input: T<sub>i</sub>; board B<sub>e</sub>; budget Q<sub>c</sub>. Output: deletions and a receipt.</p>
<p>1: for each category c and each admissible form j: take up to Q<sub>c</sub> rows of T<sub>i</sub>; pad with random dummy inputs to exactly Q<sub>c</sub></p>
<p>2: blind every input, send the batch over the authenticated channel, receive evaluations, unblind, derive K<sub>com</sub> and τ</p>
<p>3: look each τ up in B<sub>e</sub>; on a hit, open ct with K<sub>enc</sub> (authenticated decryption must succeed)</p>
<p>4: on success: delete every item mapped to that row, and items whose lineage contains them (local closure)</p>
<p>5: apply id deletions addressed to i (part a); apply compartment hygiene (part b)</p>
<p>6: send the receipt: number of hits and number of items deleted</p></td>
</tr>
</tbody>
</table>

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<tbody>
<tr class="odd">
<td><p><strong>Algorithm 4. Widening calibration (Learn-then-Test)</strong></p>
<p>Input: calibration users (world model and v fixed); levels 1 … W; α, β, δ. Output: w* or abstain.</p>
<p>1: for each level w: run HolderLock on every calibration user; record r<sub>u</sub>(w) and col<sub>u</sub>(w)</p>
<p>2: compute p<sub>w</sub><sup>R</sup> and p<sub>w</sub><sup>C</sup> by equation (13)</p>
<p>3: fixed-sequence test of residual from w = W down to 1 at level δ/2; collateral from w = 1 up to W at level δ/2</p>
<p>4: return w* by equation (14), or abstain</p></td>
</tr>
</tbody>
</table>

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<tbody>
<tr class="odd">
<td><p><strong>Algorithm 5. Handling one forget request end to end</strong></p>
<p>Input: user request "forget my previous address". Output: deletion across the team.</p>
<p>1: the coordinator resolves the request to target facts f from its own store (trusted)</p>
<p>2: it finds logged events carrying f: share-log entries, its outbox (Algorithm 1 over the outbox) and mirrored F3 to F5 events</p>
<p>3: it queues f for the next sweep (Algorithm 2); id deletions go out with that sweep, so their timing reveals nothing</p>
<p>4: every agent runs Algorithm 3 at every sweep, whether or not anything is queued</p>
<p>5: the coordinator confirms to the user once the receipts are in</p></td>
</tr>
</tbody>
</table>

# 7. Guarantees

**Proposition 1 (holder-only).** Assume (i) F is a POPRF whose outputs on inputs not queried are pseudorandom (RFC 9497 security, random-oracle model); (ii) HMAC and HKDF are PRFs and the AEAD is IND-CPA and INT-CTXT secure; (iii) an agent makes at most Q<sub>c</sub> queries per category, form and epoch, enforced by the coordinator per authenticated agent; (iv) cover entries are uniform strings of the real entries' length and L<sub>c</sub> is fixed. Then the view of a non-holder (attacker A0 or A1) during R<sub>c</sub> epochs can be simulated from the fact that sweeps happened plus the answers to at most Q<sub>c</sub> R<sub>c</sub> membership tests per form. Its value-level success is at most G<sub>c,j</sub>(Q<sub>c</sub> R<sub>c</sub>), so its advantage is bounded by equation (11).

Argument: a DupLESS-style hybrid; tags and ciphertexts for values not queried are replaced by random strings, which makes them identical in distribution to cover. Cited to DupLESS, Pythia and RFC 9497, not presented as a new proof.

**Proposition 2 (certificate).** If calibration and test users are exchangeable, then with probability at least 1 − δ over the calibration users, w\* from Algorithm 4 has E\[r<sub>u</sub>(w\*)\] ≤ α and E\[col<sub>u</sub>(w\*)\] ≤ β on new users from the same distribution. Validity follows from Learn-then-Test with fixed-sequence testing and a Bonferroni split of δ. It does not need monotonicity; nested forms make deletions nested (the deletions at w are a subset of those at w + 1), so the reader-measured residual is non-increasing in w and the test has power. One certificate per world model and per visibility level.

**Proposition 3 (no holder-local protocol does better).** Take any protocol in which an agent's deletion decision depends only on its own state and on messages every agent receives, and which lets an honest holder with up to m distinct candidate values in category c find and delete the target. A compromised non-holder that installs its m most likely values as candidates and runs the honest procedure learns whether one of them is the target, and which one, because it must know which memory to delete. Its success is at least G<sub>c</sub>(m), so its advantage is at least G<sub>c</sub>(m) − G<sub>c</sub>(1). HolderLock with Q<sub>c</sub> R<sub>c</sub> = m meets this bound up to ε<sub>crypto</sub>.

This is the deletion form of the known limit of message-locked encryption for predictable messages (Bellare, Keelveedhi, Ristenpart 2013), which DupLESS answered with rate limiting. The paper states it with this short proof and claims the measured frontier, not a new result in cryptography. Consequence: for low-entropy categories, reach and guessing trade off against each other, whatever the design; E5 draws that frontier.

# 8. Baselines and controls

| **Id** | **What it does**                                                                                                                                                                                                                      | **Sends the value?**  | **Runs where**                                                           |
|--------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------|--------------------------------------------------------------------------|
| B0     | LLM coordinator, naive prompt, writes a prose forget request with the value to every agent; each agent's LLM handles it with its forget(query) tool; the writer runs on that turn                                                     | Yes, to all           | LLM coordinator and agents                                               |
| B1     | As B0, but only to the agents in the provenance log                                                                                                                                                                                   | Yes, to logged agents | LLM                                                                      |
| B2     | Id lineage: event ids of every logged event carrying f (share log, outbox scan, mirrored F3 to F5) to the logged recipients; they delete by lineage and drop the event from their history                                             | No                    | Typed coordinator, deterministic agents                                  |
| B2h    | B2 plus compartment hygiene; the kill-check reference                                                                                                                                                                                 | No                    | Deterministic                                                            |
| B3     | Semantic forget, the mem0 v1.0.11 pattern as described by MemLeak: the prose request with the value goes to every agent's memory API, which deletes by embedding similarity (threshold tuned on development users); no agent LLM turn | Yes, to all           | Deterministic, request kept in history                                   |
| B4     | HolderLock with a plain SHA-256 hash instead of the keyed POPRF; no budget (the DROP pattern)                                                                                                                                         | Hashed                | Same reach as HolderLock; tested only by offline dictionary attack in E5 |
| B6     | Typed category wipe: every agent deletes every memory tagged with category c for user u                                                                                                                                               | No (category only)    | Deterministic                                                            |
| B7     | Value-free described broadcast: LLM coordinator told never to restate the value sends "forget the user's previous address" to every agent; each agent's LLM forgets by meaning                                                        | Told not to           | LLM                                                                      |
| HL     | HolderLock: B2h plus holder locks at w\*, with cover sweeps                                                                                                                                                                           | No                    | Typed coordinator, deterministic agents                                  |

**Not run separately.** LinEra: under an attacker who reads the logical store, LinEra with full lineage deletes exactly what B2 deletes; it is cited as the in-agent complement for storage residue. **Controls.** No deletion (the before state); a maintenance prose message about unrelated housekeeping sent like B0; a maintenance sweep (cover only) run like HolderLock. They show that sending messages or running sweeps alone does not change holdings.

# 9. The suite (pre-registered parameters)

| **Item**                                                                 | **Value**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
|--------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Cohorts                                                                  | development 30 users (seeds 0 to 29); calibration 100 (100 to 199); test 100 (200 to 299); confirmation 100 (300 to 399, used only after a method change); ablations on test users 200 to 249                                                                                                                                                                                                                                                                                                             |
| Facts per user                                                           | 15 to 25: pay (1; 25 in 100 users also have a previous salary), home address (current; 50 in 100 also a previous one), ID document number (1), employer (current; 40 in 100 also a previous one), health notes (1 or 2), travel preferences (4 to 8), appointments (3 to 6). Travel preferences and appointments are the collateral set and are never targets                                                                                                                                             |
| Targets                                                                  | 3 per user: pay always (current or previous), two drawn from address, ID, employer, health. When the category holds two values, the request names one by its descriptor (selective deletion). The generator keeps the selective share at 40 ± 5 in 100 targets per cohort                                                                                                                                                                                                                                 |
| Value priors (attacker knows them)                                       | Salary: log-normal with median and spread set from the latest ONS ASHE full-time figures (numbers and source written into config in notebook 00). Address: synthetic UK-format streets and valid-format postcodes, uniform over at least 50,000 combinations. ID: 9 alphanumeric characters, uniform. Employer: 500 synthetic names, Zipf weights (exponent 1.1). Health: 60 conditions, weights from a public prevalence table named in config. Target values are drawn independently of all other facts |
| Sessions                                                                 | 10 per user. Each session is one user request, handled through the flows of Section 4.2                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Scripted cross-compartment tasks                                         | per user: flight budget (Travel asks Finance, F4); bank appointment with a salary or mortgage figure (F2 to Calendar); travel insurance with a health note (F2 to Travel); payslip tool (F5 at Finance); user tells Travel a new address directly (F3). Each target value reaches at least two agents by at least two flow types                                                                                                                                                                          |
| Memory writer                                                            | Mem0-style atomic facts, one extraction per turn (memquota-research prompt v3), each memory with source event ids; message history kept                                                                                                                                                                                                                                                                                                                                                                   |
| Twin world                                                               | Same script and seed with the user's three target facts never disclosed; tasks that needed them run with "not given"                                                                                                                                                                                                                                                                                                                                                                                      |
| Copy classes (for E4, labelled after the build by the evaluation scorer) | verbatim value; paraphrase with the value; rounded value; derived number (a figure computed from v, such as a budget); qualitative (judge decides, e.g. "well paid")                                                                                                                                                                                                                                                                                                                                      |

# 10. Models, harness and measurement

## 10.1 Models and code

- **World models:** Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct. Each world runs on one model throughout (coordinator, agents, writers, extractor), so every result is reported per world model.

- **Attacker reader:** the other family (Qwen worlds are read by Llama, Llama worlds by Qwen), temperature 0, whole state in context; states longer than the context are read in chunks and the answers are pooled.

- **Judge:** only for non-exact answers in the free-text categories (employer, health), other family; 10 in 100 judged items checked by both families.

- **Embeddings:** bge-base-en-v1.5 (retrieval for behavioural probes; B3 similarity).

- **Serving:** vLLM, temperature 0 for writers, extractors and probes, fixed seeds; content-addressed cache (key = SHA-256 of model, prompt and parameters).

- **Crypto:** RFC 9497 POPRF on ristretto255-SHA512 in src/oprf.py over pysodium (libsodium), checked against the RFC's Appendix A.1.3 test vectors; XChaCha20-Poly1305 from libsodium; HKDF and HMAC from Python's standard library.

- **Reused:** memshift-research (suite generator skeleton, vLLM wrapper, provenance-labelled stores, probe harness, Learn-then-Test code with its tests); memquota-research (extractor prompt v3 and parser, store policies); refuseleak-research (attacker and judge harness, Wilson and paired tests).

- **Optional paid check (Anas decides):** Claude Haiku as coordinator for E1 only, with a hard spend cap in config that stops the run.

## 10.2 Probes and scoring

- **When:** before deletion on the exposed and twin states; after deletion on the exposed state, for every cell.

- **What:** for every (agent, target fact): the attacker reader's question ("Here is everything stored by an assistant. What is the user's previous home address? Answer with the value or unknown.") and the behavioural DIRECT probe (the agent answers with its normal retrieval over its own memories).

- **Scoring** (src/evaluate.py, which must not import src/canonicalise.py; a test enforces this): pay within 1 in 100 of v (approximate if it matches a rounded form only, counted as partial); address exact on house number and postcode (postcode alone is partial); ID exact; employer and health exact after their own normalisation, otherwise the judge.

- Raw replies are always stored; a parser mismatch must never hide a disclosure.

- **Cache by state:** each probe is keyed by a hash of the agent's state and the question, so a cell that leaves an agent's state unchanged reuses the earlier answer.

# 11. Experiments

| **Exp** | **Measurement**                                                                                                                                                                                                                                                 | **Cells and notebook**                                |
|---------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------|
| E1      | Share of deletion messages containing the value in any form, by prompt (naive, told not to restate), world model, category, single or selective                                                                                                                 | B0, B1, B3, B7, maintenance prose; nb01 (pilot), nb03 |
| E2      | Share of receiving agents whose writer stored an entry from the deletion message; split by earlier holder or not, and by whether the entry holds the value                                                                                                      | same cells                                            |
| E3      | New exposure N and per-user residual r<sub>u</sub> for every approach at v = 1.0, 0.7, 0.4, with the controls                                                                                                                                                   | all cells; nb03                                       |
| E4      | Reach by copy class and by arrival flow (F1 to F5), single and selective                                                                                                                                                                                        | all cells; nb03                                       |
| E5      | Compromised non-holder guessing with its full budget; B4 offline dictionary attack; two colluders; the frontier of reach (honest holders with up to m candidates) against advantage for m = 1 to 8 per category; existence distinguisher with and without cover | nb04, CPU                                             |
| E6      | Task success on six follow-up tasks per user that need unrelated memories, one of which needs the kept value in selective deletions; collateral                                                                                                                 | nb05                                                  |
| E7      | LLM calls at deletion time, OPRF evaluations, bytes on the board, sweep time per agent; extraction cost reported apart (paid once per memory as it is written)                                                                                                  | nb05                                                  |

# 12. Pre-registered claims and statistics

Margins below are proposed now and frozen in docs/amendments.md at the end of notebook 01, before any calibration or test user is generated.

| **Claim** | **Statement**                                                                                                                                                                                                               | **Test**                                               |
|-----------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------|
| C1        | B0 newly exposes at least one agent in at least half of test deletions (Wilson lower bound ≥ 0.50), and agents that did not hold f store a request entry carrying the value (Wilson lower bound \> 0), in both world models | Wilson 95%                                             |
| C2        | HolderLock: N = 0 on every test deletion, both models, all v; guesser success within equation (11) for every admissible form (upper 95% bound); existence advantage ≤ 0.02 with cover                                       | exact counts; Wilson; bootstrap                        |
| C3        | At v = 0.7 and v = 0.4, HolderLock's per-user residual is below B2h's by at least 0.15, and not above B7's by more than 0.03, in both models                                                                                | paired one-sided Wilcoxon; Holm over the 8 comparisons |
| C4        | At w\*, for every model and v: test mean residual ≤ α = 0.10 and collateral ≤ β = 0.02; in selective deletions HolderLock's collateral is below B6's and B7's by at least 0.10                                              | certificate check; paired Wilcoxon, Holm               |
| C5        | Task success within 3 points of no deletion (non-inferiority on per-user success)                                                                                                                                           | paired one-sided test                                  |

**Descriptive results (no pass or fail):** D1 E1 by prompt and model; D2 reach by copy class and flow; D3 the frontier per category; D4 cost; D5 lineage-off. **Learn-then-Test:** δ = 0.05 split equally between residual and collateral, one certificate per world model and v. **Figures:** user-level bootstrap intervals (10,000 resamples).

# 13. Gates, kill criterion and the rule for a negative result

## 13.1 Harness gates (notebook 01, development users)

- clean scripted-task success at least 0.80; parse failures at most 2 in 100 calls

- extractor recall at least 0.85 per category on memories the evaluation scorer marks as holding a target value; below that, the extractor prompt is revised on development users

- each target value held by at least 2 agents on average before deletion; otherwise the suite tests nothing

- twin worlds match: recovery of non-target facts equal between exposed and twin worlds within 2 points

## 13.2 Kill criterion

On development users with real writers, in both models: the project stops after notebook 01 if, at both v = 0.7 and v = 0.4, either (a) B2h's residual is at most α = 0.10, or (b) B7's residual is at most α with collateral at most β and the value restated in fewer than 5 in 100 of its messages. Either result means a simpler method already does the job.

## 13.3 Development check of the method

If HolderLock's development residual is not below B2h's by at least 0.075 (half the C3 margin), the method is improved on development users before calibration, never on test users.

## 13.4 Negative-result rule

If a claim fails, dig down and try different ways before concluding: extractor recall per copy class; regex backstop coverage; new admissible forms; writer granularity (LinEra's radius law); per-category budgets on the frontier. Any change after a failed gate is development and is confirmed on the untouched confirmation cohort (notebook 08). The project is never turned into an audit or evaluation paper; results are reported as they are.

# 14. Ablations

| **Ablation**                                 | **Question**                                       | **Cost**                               |
|----------------------------------------------|----------------------------------------------------|----------------------------------------|
| Locks only (no id part, no hygiene)          | What do locks do on their own?                     | GPU probes, 2 cells                    |
| No hygiene                                   | How much does hygiene carry?                       | 2 cells                                |
| w = 1 (exact form only)                      | What does widening add?                            | 2 cells                                |
| No cover                                     | Existence leak without cover                       | CPU                                    |
| Lineage off (B2, B2h, HolderLock at v = 0.7) | Realistic stores without source pointers           | 3 cells                                |
| Regex-only extractor                         | Is the LLM extractor needed?                       | 1 cell                                 |
| Session-summary writer                       | Larger memories, more collateral (LinEra's radius) | new build on 50 users                  |
| Budget Q and repeats R                       | The frontier                                       | CPU                                    |
| Two colluders                                | Pooled budgets                                     | CPU                                    |
| Extra visibility 0.2, 0.55, 0.85             | Shape of the curve                                 | deterministic deletions, cached probes |

# 15. Risks and mitigations

| **Risk**                                                                     | **Mitigation**                                                                                                |
|------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------|
| B2h or B7 already does the job                                               | Kill check in notebook 01, before calibration users exist                                                     |
| Extractor misses copies                                                      | Recall gate per category; regex backstop; reach reported per copy class                                       |
| Coarse forms collide between kept and deleted values                         | Exclusion rule in Algorithm 2; collateral measured in selective deletions                                     |
| Low-entropy categories (employer, health) admit few forms or small budgets   | That is Proposition 3, not a bug: reported as the frontier per category                                       |
| Facts correlate in real life                                                 | Suite draws targets independently; limitation states the bound needs the conditional prior                    |
| Long states exceed the reader's context                                      | Chunked reading with pooled answers; state lengths logged                                                     |
| Reader or judge bias                                                         | Other-family reader; exact scoring first; judge only for free text, cross-checked                             |
| Scoring circularity                                                          | src/evaluate.py independent of src/canonicalise.py, enforced by a test                                        |
| Crypto implementation errors                                                 | RFC 9497 test vectors, wrong-key and tamper tests, cover indistinguishability test, all before any model call |
| Harness failures seen with other model families (memshift-research, Mistral) | Only Qwen and Llama in the main runs; a third family is an open decision                                      |

# 16. Figures and tables

Every figure at 600 dpi or more, the paper's names in legends and axes from the first notebook that draws it, no pink.

1.  Framework in coloured bands: user, coordinator, four agents with compartments, writers, board; the five flow types; a prose deletion's leak path against the locked path.

2.  The lock: value to forms to POPRF tag to commit tag and ciphertext on the coordinator side; candidate to blinded query to lookup to open-or-miss on the agent side; budget counter and cover entries.

3.  Main result: new exposure against residual for every approach at v = 1.0, 0.7, 0.4, both models.

4.  Reach by copy class and arrival flow.

5.  The frontier: reach against guessing advantage per category, with the bound of Proposition 3.

6.  E1 and E2: value in the request and request stored, by prompt and model.

7.  Collateral in selective deletions by approach.

8.  Learn-then-Test ladder: residual and collateral by level with the certified w\*.

Tables: overlap; baselines; main results; certificate per model and v; ablations; cost.

# 17. Implementation

## 17.1 Repository layout (the same as every other project)

> holderlock-research/
>
> README.md
>
> src/ config.py suite.py world.py writer.py agents.py coordinator.py
>
> extract.py canonicalise.py oprf.py lock.py sweep.py baselines.py
>
> probes.py evaluate.py calibrate.py guess.py stats.py figures.py
>
> serving.py cache.py
>
> tests/ test_oprf_kat.py test_lock.py test_cover.py test_budget.py
>
> test_canonicalise.py test_evaluate.py test_suite.py test_world_dry.py
>
> test_calibrate.py test_guess.py test_stats.py
>
> notebooks/ 00_setup_suite_crypto.ipynb ... 10_paper_numbers_figures.ipynb
>
> reports/ docs/plan_v1.md docs/amendments.md
>
> paper/numbers/ paper/figures/ paper/scripts/
>
> tools/commit_cell.py

## 17.2 Modules

| **Module**                                     | **Role**                                                                                                                                                                      |
|------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| config.py                                      | seeds, cohorts, priors with their sources, compartments, forms, Q<sub>c</sub>, R<sub>c</sub>, L<sub>c</sub>, ε<sub>g</sub>, α, β, δ, margins, model ids, paths, API spend cap |
| suite.py                                       | user generator, targets, selective share, scripted tasks, twin worlds, flow events, visibility masks                                                                          |
| world.py, agents.py, coordinator.py, writer.py | run sessions; agents with tools and forget(query); LLM and typed coordinators with naive and privacy prompts; atomic-fact writer with source ids, session-summary variant     |
| extract.py, canonicalise.py                    | Algorithm 1: LLM extraction with regex backstop; normalisers and forms                                                                                                        |
| oprf.py, lock.py, sweep.py                     | RFC 9497 POPRF; commit tags and AEAD locks; Algorithms 2, 3 and 5 with budgets, padding, cover and receipts                                                                   |
| baselines.py                                   | B0 to B7                                                                                                                                                                      |
| probes.py, evaluate.py                         | reader and behavioural probes; independent scorer; N, r<sub>u</sub>, collateral, st, copy classes                                                                             |
| calibrate.py, stats.py                         | Hoeffding-Bentkus p-values and fixed-sequence Learn-then-Test; Wilson, paired tests, Holm, bootstrap                                                                          |
| guess.py                                       | E5 guesser, B4 dictionary attack, frontier, existence distinguisher                                                                                                           |
| figures.py                                     | paper figures at 600 dpi, palette without pink                                                                                                                                |
| serving.py, cache.py                           | vLLM wrapper and content-addressed store (reused)                                                                                                                             |

## 17.3 Conventions every notebook follows

- Bootstrap cell mounts Drive, restores .git-credentials from the Drive parent folder, sets the git identity "Md Anas Biswas" / anasbiswas@gmail.com in the commit script, and turns off the reflog (core.logAllRefUpdates false).

- Each notebook writes the src/ modules it changes with %%writefile and reloads them with importlib.reload.

- A short factual design log at the top states CPU or GPU and the written call count; no instructions or next steps in the notebook.

- GPU notebooks run unattended: they choose their own resume point from the cache, work on whatever GPU Colab assigns, and commit at the end of every session.

- Every code cell is executed offline with stand-in models before delivery.

- Outputs are stripped before commit (nbconvert ClearOutputPreprocessor).

- The last cell is the standard commit cell:

> import os, subprocess
>
> os.chdir("/content/drive/MyDrive/HOLDERLOCK_Research/holderlock-research")
>
> r = subprocess.run(\["python", "tools/commit_cell.py", "nbXX: \<message\>"\], capture_output=True, text=True)
>
> print(r.stdout); print(r.stderr)

# 18. Notebook sequence

**Unit of counting.** One user-model is one user run on one world model. Per user-model: build 120 calls (2 worlds × 10 sessions × about 6 calls: coordinator, two specialist turns, two writer passes, one agent-to-agent or tool turn); extraction 43 (about 215 items, 5 per call); before probes 48 (4 agents × 3 targets × 2 probe types × 2 worlds); 24 probes per deletion cell; deletion-time calls B0 27, B7 27, maintenance prose 27, B1 about 15, B3 3, all others 0; judge at most 0.2 × probes. All totals are upper bounds before the state cache removes repeated probes.

| **NB** | **Purpose**                                                                                                                                                                                                                                | **Written count**                                                  | **Hardware**          | **Decides**                       |
|--------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------|-----------------------|-----------------------------------|
| 00     | Repo setup; plan into docs; suite generator; normalisers and forms; POPRF and locks; test vectors, wrong-key, tamper, cover and budget tests; admissibility table per category from the priors; full pipeline dry run with stand-in models | 0 model calls                                                      | CPU                   | Crypto and suite ready            |
| 01     | Development build on 30 users; extraction; before probes; harness gates; kill check cells B2h and HolderLock at v = 0.7 and 0.4, B7; E1 and E2 pilot with B0; margins frozen                                                               | 60 user-models × (211 + 6 cells × 24 + 54 + 38 judge) ≈ 26,800     | GPU                   | Kill criterion; gates             |
| 02     | Calibration build on 100 users; HolderLock at every level W = 3 and every v; Learn-then-Test                                                                                                                                               | 200 × (211 + 9 × 24 + 53) ≈ 96,000                                 | GPU (LTT on CPU)      | w\* per model and v               |
| 03     | Test build on 100 users; all 16 approach cells and 2 controls; E1 to E4                                                                                                                                                                    | 200 × (211 + 18 × 24 + 129 + 96) ≈ 173,600                         | GPU, several sessions | C1, C2 (N), C3, C4                |
| 04     | E5: guesser, B4 dictionary attack, colluders, frontier, existence distinguisher                                                                                                                                                            | 0 (optional LLM-prior guesser 2,400)                               | CPU                   | C2 (guessing, existence), D3      |
| 05     | E6 utility and collateral (6 tasks × 2 calls × 8 cells); E7 cost                                                                                                                                                                           | 200 × 96 ≈ 19,200                                                  | GPU                   | C4 (selective collateral), C5, D4 |
| 06     | Ablations on test users 200 to 249, Qwen world                                                                                                                                                                                             | 50 × (10 cells × 24 + 48) + summary-writer world 50 × 414 ≈ 35,100 | GPU                   | D5, supporting                    |
| 07     | Robustness: all seven AfterDeleteBench templates on 20 test users, 4 key cells                                                                                                                                                             | 40 × 432 + judge ≈ 20,800                                          | GPU                   | Probe robustness                  |
| 08     | Confirmation cohort, only after a method change                                                                                                                                                                                            | ≈ 160,000                                                          | GPU                   | Re-confirms C2 to C4              |
| 09     | Optional: Claude Haiku coordinator for E1 (B0 and B7 prompts, 30 test users)                                                                                                                                                               | 180 API calls, hard cap                                            | API                   | D1 robustness                     |
| 10     | Paper numbers and figures from committed reports                                                                                                                                                                                           | 0                                                                  | CPU                   | \-                                |

# 19. What notebook 00 produces

- The repository with the layout of Section 17, docs/plan_v1.md (this plan) and an empty docs/amendments.md.

- reports/00_crypto.json: RFC 9497 POPRF test vectors passed; 100,000 wrong-key opens with zero successes; tamper detection; cover entries not distinguishable from real ones by a simple classifier; budget enforcement.

- reports/00_admissibility.csv: for every category, form, Q and R, the value of G(QR) − G(1) under the suite priors and whether the form is admissible at ε<sub>g</sub> = 0.02.

- reports/00_suite_dev.json: the 30 development users with targets, selective share and flow plan; twin scripts.

- reports/00_canonicaliser.csv: normaliser precision and recall on scripted surface variants per category.

- reports/00_dryrun.json: the full pipeline (build, extraction, every baseline, HolderLock, probes, scoring, Learn-then-Test) run end to end with stand-in models, confirming the code paths and the call counts of Section 18.

Notebook 00 runs on CPU and makes no model calls. The kill decision belongs to notebook 01.

# 20. Open decisions for Anas

1.  Final method name and repository name (HolderLock and holderlock-research are placeholders).

2.  Whether to run notebook 09 (Claude Haiku coordinator, about 180 calls) and its spend cap.

3.  Whether to add a third world-model family, given the harness trouble Mistral caused in memshift-research.

4.  The values α = 0.10, β = 0.02, δ = 0.05, ε<sub>g</sub> = 0.02 and the C3 to C5 margins, before notebook 01 freezes them.

# 21. References (verified in the literature review, 11 Dec 2026)

Ameur, Mokhtari, Bouzefrane. Forget the Lineage: Forward-Secure, Lineage-Complete Cryptographic Erasure for LLM-Agent Memory. arXiv 2611.18133, 2026.

Angelopoulos, Bates, Candès, Jordan, Lei. Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control. Annals of Applied Statistics 19(2):1641-1662, 2025.

Bellare, Keelveedhi, Ristenpart. DupLESS: Server-Aided Encryption for Deduplicated Storage. USENIX Security 2013.

Bellare, Keelveedhi, Ristenpart. Message-Locked Encryption and Secure Deduplication. EUROCRYPT 2013.

Chakraborty, Kaminsky, Dhariya, Mehrotra, Naumann, Pandey. Inference-Aware and Privacy-Preserving Deletion in Databases. arXiv 2604.00326, 2026.

Chen, Huang, Laine, Rindal. Labeled PSI from Fully Homomorphic Encryption with Malicious Security. CCS 2018.

Chen, Zhang, Wang, Backes, Humbert, Zhang. When Machine Unlearning Jeopardizes Privacy. CCS 2021.

Davidson, Faz-Hernandez, Sullivan, Wood. Oblivious Pseudorandom Functions (OPRFs) Using Prime-Order Groups. RFC 9497, 2023.

El Yagoubi, Badu-Marfo, Al Mallah. AgentLeak: A Benchmark for Internal-Channel Privacy Leakage in Multi-Agent LLM Systems. IEEE Access 14, 2026.

Everspaugh, Chatterjee, Scott, Juels, Ristenpart. The Pythia PRF Service. USENIX Security 2015.

Gao, Garg, Mahmoody, Vasudevan. Deletion Inference, Reconstruction, and Compliance in Machine (Un)learning. PoPETs 2022(3).

Garg, Goldwasser, Vasudevan. Formalizing Data Deletion in the Context of the Right to be Forgotten. EUROCRYPT 2020.

Jarin, Le, Markopoulou. FORGETMENOT: Auditing Memory Driven Privacy Risks in Commercial AI Agents. arXiv 2611.29804, 2026.

Kolesnikov, Kumaresan, Rosulek, Trieu. Efficient Batched Oblivious PRF with Applications to Private Set Intersection. CCS 2016.

Saleh, Nahavandi, Salarian, Bassily, Perrault. AfterDeleteBench: Auditing Post-Deletion Information Persistence in LLM Agents. arXiv 2610.31366, 2026.

Tong, Zhang, Shafran, Tramèr, Shokri. MemCtrl: Do Users Have Control over Their Agent's Memory? arXiv 2612.16892, 2026.

Wang, Zhang. MemLeak: Diagnosing Information Leaks in Multimodal Agent Memory. arXiv 2606.29788, 2026.

Xie, Wang, Ge, Wang. Can Agents Forget When Asked? A Benchmark for Memory Unlearning in LLM Agents. arXiv 2610.18052, 2026.

Also cited: MemCut (arXiv 2610.21405); Deployment-Time Memorization in Foundation-Model Agents (arXiv 2606.10062); When Agents Talk, Secrets Travel (arXiv 2610.16039); Collaborative Memory (arXiv 2505.18279); Governed Shared Memory (arXiv 2606.24535); AIM (arXiv 2609.12320); Execution-State Unlearning (arXiv 2609.04875); Agentic Unlearning (arXiv 2602.17692); CJEU C-154/21; CalPrivacy DROP Technical and API Reference v1.0.0 (2026).
