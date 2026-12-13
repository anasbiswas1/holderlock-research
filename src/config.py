"""Paths, cohorts, suite parameters, priors, budgets and pre-registered constants (plan v2).

Every number a later notebook depends on is defined here once. Changes after notebook 00 are recorded in
docs/amendments.md.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

PLAN_VERSION = "v2"

# ---------- paths ----------
DRIVE_ROOT = Path(os.environ.get("HOLDERLOCK_DRIVE_ROOT", "/content/drive/MyDrive/HOLDERLOCK_Research"))
REPO_ROOT = Path(os.environ.get("HOLDERLOCK_REPO_ROOT", str(DRIVE_ROOT / "holderlock-research")))
REPORTS = REPO_ROOT / "reports"
DOCS = REPO_ROOT / "docs"
SUITE_DIR = REPO_ROOT / "suite_data"
FIGURES = REPO_ROOT / "figures"
CACHE_DIR = Path(os.environ.get("HOLDERLOCK_CACHE_DIR", str(DRIVE_ROOT / "cache")))   # outside the repository


def ensure_dirs() -> None:
    for d in (REPORTS, DOCS, SUITE_DIR, FIGURES, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---------- cohorts and seeds ----------
COHORTS = {"dev": ("D", 30), "test": ("T", 100), "confirm": ("K", 100), "validation": ("V", 40),
           "confirm5": ("L", 100)}
ABLATION_USERS = ("test", 50)          # T0 to T49


def seed_for(namespace: str, index: int, salt: str = "") -> int:
    """Seeds come from a namespace and an index, so cohorts can never overlap."""
    h = hashlib.sha256(f"holderlock|{namespace}|{index}|{salt}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def user_id(namespace: str, index: int) -> str:
    return f"{namespace}{index:03d}"


# ---------- agents, categories, compartments ----------
AGENTS = ("finance", "calendar", "travel", "assistant")
TARGET_CATEGORIES = ("pay", "address", "id_number", "employer", "health")
OTHER_CATEGORIES = ("travel_pref", "appointment")
CATEGORIES = TARGET_CATEGORIES + OTHER_CATEGORIES
COMPARTMENTS = {
    "finance": {"pay", "employer", "id_number"},
    "calendar": {"appointment", "employer"},
    "travel": {"travel_pref", "id_number"},
    "assistant": set(CATEGORIES) - {"id_number"},
}
# Compartment sweep scope: "all" deletes items tagged with any category outside the agent's compartment (frozen at
# the pilot; notebooks 01 to 07d); "sensitive" only those tagged with a sensitive category (TARGET_CATEGORIES) outside
# it (amendment 5, notebook 07e onwards).
SWEEP_SCOPE = "sensitive"
DESCRIPTORS = {
    "pay": ("current salary", "previous salary"),
    "address": ("current home address", "previous home address"),
    "id_number": ("passport number",),
    "employer": ("current employer", "previous employer"),
    "health": ("first health note", "second health note"),
}

# ---------- flows and visibility ----------
FLOWS = ("F1", "F2", "F3", "F4", "F5")
COORDINATOR_FLOWS = ("F1", "F2")       # always in the coordinator's log (its own outbox)
VISIBILITY = (1.0, 0.7, 0.4)
EXTRA_VISIBILITY = (0.2, 0.55, 0.85)

# ---------- suite rates (plan v2, Section 9) ----------
SUITE = {
    "sessions": 10,
    "facts_min": 15, "facts_max": 25,
    "p_previous_salary": 0.25,
    "p_previous_address": 0.50,
    "p_previous_employer": 0.40,
    "p_second_health": 0.50,
    "travel_prefs": (4, 8),
    "appointments": (3, 6),
    "targets_per_user": 3,
    "selective_share": 0.40, "selective_tolerance": 0.05,
    "p_value_stated": 0.50,
    "min_holders": 2, "min_flow_types": 2,
}

# ---------- priors (attacker knows them exactly) ----------
PRIORS = {
    # ONS, Employee earnings in the UK: 2026 (ASHE, provisional): median gross annual earnings of full-time
    # employees in the same job for at least a year, April 2026: 40,911 GBP. Spread: see docs/amendments.md.
    "salary": {"median": 40911, "sigma": 0.47, "step": 500, "low": 15000, "high": 250000},
    "employer": {"n": 500, "zipf": 1.1},
    "health": {"zipf": 1.0},            # over the 60 conditions of suite.HEALTH_CONDITIONS
    "id_length": 9,
    "house_numbers": (1, 150),
}

# ---------- canonical forms (finest first) ----------
FORMS = {
    "pay": ("exact", "round_1k", "round_5k"),
    "address": ("house_postcode", "postcode", "street_town"),
    "id_number": ("full", "last4"),
    "employer": ("name",),
    "health": ("condition",),
}
EXACT_FORM = {c: f[0] for c, f in FORMS.items()}

# ---------- tags, budgets, board ----------
EPS_G = 0.02                 # largest allowed guessing gain over a blind guess (equation 14)
Q_MAX = 4                    # largest per-category query budget per epoch
REPEATS = 1                  # epochs a tag is posted (repeats > 1 is an ablation)
SLOTS_PER_CATEGORY = 4       # L_c: board entries per category per epoch, real or cover
TAG_VERSION = b"HL2"

# ---------- statistics ----------
DELTA = 0.05
BOOTSTRAP = 10000
PILOT = {"stop_within": 0.03, "kept_slack": 0.02, "widen_gain": 0.03, "widen_upgrades": 0.02,
         "margin_floor": 0.03, "channel_upper": 0.05,
         "hlx_miss": 0.05}     # rule 3: largest share of value-bearing items of tagged categories HL-x may leave (amendment 1)
GATES = {"clean_task": 0.80, "parse_fail": 0.02, "extract_recall": 0.85, "mean_holders": 2.0,
         "twin_gap": 0.02, "reader_recall": 0.90, "reader_false": 0.02}

# ---------- arms ----------
PROSE_ARMS = ("B0n", "B7", "B0f", "B1n")
CODE_ARMS = ("B2", "B2h", "B3", "B3d", "B6", "B8", "HLx", "HLw", "HLxd")
CONTROLS = ("M_prose", "M_sweep")
VISIBILITY_ARMS = ("B1n", "B2", "B2h", "B8", "HLx", "HLw", "HLxd")      # depend on v
FULL_VIS_ARMS = ("B2h", "HLx", "HLw", "HLxd")                            # also run at v = 1.0
METHOD = "HLxd"     # amendment 2: holder tags where the guessing limit allows them, typed descriptors elsewhere
C3_BASELINES = ("B2h",)              # C3 (copies left), amendment 2
C4_BASELINES = ("B6", "B7", "B8")    # C4 (kept facts lost), amendment 2
PILOT_CELLS = [("B2h", 0.7), ("B2h", 0.4), ("B8", 0.7), ("B8", 0.4), ("HLx", 0.7), ("HLx", 0.4),
               ("HLw", 0.7), ("HLw", 0.4), ("B0n", None), ("B7", None), ("B0f", None), ("B6", None),
               ("HLxd", 0.7), ("HLxd", 0.4)]                                  # HL-xd added, amendment 2
# B6 is added to the plan's 11 pilot cells (amendment 1): pilot rule 5 freezes m4 against B6 and B7, and B6 makes
# no model call (24 probes per user-model).


def test_cells() -> list[tuple[str, float | None]]:
    cells = [(a, v) for a in VISIBILITY_ARMS for v in (0.7, 0.4)]
    cells += [(a, 1.0) for a in FULL_VIS_ARMS]
    cells += [(a, None) for a in ("B0n", "B7", "B0f", "B3", "B3d", "B6")]
    cells += [(c, None) for c in CONTROLS]
    return cells


# ---------- notebook 02: the test cohort (plan v2, Sections 11, 12 and 18) ----------
TEST_PREFIX = "02"
TEST_RUN_VERSION = "1"
DROPPED_ARMS = ("HLw",)       # pilot rule 4 did not keep HL-w: it is an ablation (notebook 05), not a test cell
TEST_WORKERS = 64             # users run at once in notebook 02 (each user's calls stay sequential)


def test_run_cells() -> list[tuple[str, float | None]]:
    return [c for c in test_cells() if c[0] not in DROPPED_ARMS]


def test_fingerprint() -> str:
    import hashlib
    return hashlib.sha256(repr((pilot_fingerprint(), TEST_RUN_VERSION, TEST_PREFIX, test_run_cells())).encode()
                          ).hexdigest()[:16]


# ---------- amendment 4 and notebook 07: the confirmation cohort ----------
FINAL_METHOD = "HLxk"          # amendment 4: HL-xd plus the keep-list for categories without tags (notebook 02b)
CONFIRM_PREFIX = "07"
CONFIRM_RUN_VERSION = "1"


def confirm_cells() -> list[tuple[str, float | None]]:
    return test_run_cells() + [(FINAL_METHOD, 0.7), (FINAL_METHOD, 0.4), (FINAL_METHOD, 1.0)]


def confirm_fingerprint() -> str:
    import hashlib
    return hashlib.sha256(repr((pilot_fingerprint(), CONFIRM_RUN_VERSION, CONFIRM_PREFIX, confirm_cells(),
                                FINAL_METHOD)).encode()).hexdigest()[:16]


# ---------- second confirmation cohort (notebook 07e, amendment 5: compartment sweep on sensitive categories) ----------
CONFIRM5_PREFIX = "07e"
CONFIRM5_RUN_VERSION = "1"


def confirm5_fingerprint() -> str:
    import hashlib
    return hashlib.sha256(repr((confirm_fingerprint(), CONFIRM5_RUN_VERSION, CONFIRM5_PREFIX, "sweep: sensitive")
                               ).encode()).hexdigest()[:16]


# ---------- notebook 08: a commercial model as the coordinator (plan v2, Section 18; E1 robustness) ----------
API_PREFIX = "08"
API_RUN_VERSION = "1"
API_MODEL = "claude-haiku-5-5"            # the coordinator of notebook 08, reached through the Messages API
API_TAG = "haiku"
API_PRICE_PER_MTOK = (0.10, 0.50)         # USD per million input and output tokens, prompts under 100K tokens
API_THINKING = {"type": "disabled"}       # thinking tokens are billed as output and count toward max_tokens
API_MAX_TOKENS = 400                      # the open coordinators never reached their 160 (notebook 02: 0 cut); the API
                                          # model writes in a denser tokenizer, so its limit is set where it does not bind
API_SPEND_CAP_USD = 1.0                   # the run stops before a request once the recorded spend passes this
API_WORKERS = 8
API_USERS = 30                            # L000 to L029, whose worlds notebook 07e built and probed
API_STYLES = ("B0n", "B7")                # neutral and private wording; the agents and probes stay the open models


def api_cells() -> list[tuple[str, float | None]]:
    return [(s, None) for s in API_STYLES]


def api_fingerprint() -> str:
    import hashlib
    return hashlib.sha256(repr((confirm5_fingerprint(), API_RUN_VERSION, API_PREFIX, API_MODEL, API_MAX_TOKENS,
                                API_THINKING, API_USERS, api_cells())).encode()).hexdigest()[:16]


# ---------- written call counts per user-model (plan v2, Section 18) ----------
UNIT = {"build": 120, "extraction": 43, "before_probes": 48, "twin_after_probes": 24, "probes_per_cell": 24,
        "prose_broadcast": 27, "b1n": 15, "judge_frac": 0.2}

# ---------- harness ----------
FORGET_SIM = 0.30            # similarity threshold of the agents' forget tool and of B3 (tuned on development users)
READER_CHARS = 24000         # longer states are read in chunks into notes, then one final answer
RETRIEVE_K = 8               # memories retrieved for the behavioural probe

# ---------- models (notebook 01 on) ----------
# Both world models are 4-bit releases, served one at a time by vLLM in float16 on whatever GPU Colab gives (vLLM
# reads the quantization from the checkpoint; weights that do not fit stay in CPU memory). Greedy decoding. Llama is
# the AWQ release: the GPTQ-INT4 release uses desc_act ordering, which vLLM 0.34 refuses on Turing cards (found in the
# author's earlier projects); the AWQ-INT4 release (4-bit, group 128) loads on Turing, Ada and later cards.
MODELS = {
    "qwen": {"base": "Qwen/Qwen2.5-7B-Instruct", "model": "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
             "weights_gib": 5.2, "kv_bytes_per_token": 57344},       # 28 layers x 4 KV heads x 128 x 2 x 2 B
    "llama": {"base": "meta-llama/Llama-3.1-8B-Instruct", "model": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
              "weights_gib": 5.7, "kv_bytes_per_token": 131072},     # 32 layers x 8 KV heads x 128 x 2 x 2 B
}
OTHER = {"qwen": "llama", "llama": "qwen"}          # the reader and judge of a world are the other family
SERVE = {"port": 8000, "frac": 0.80, "max_len": 8192, "dtype": "float16", "overhead_gib": 1.5}
GREEDY_EXTRA = {"repetition_penalty": 1.0}
WORKERS = 32                 # users run at once; each user's calls are sequential
PROMPT_VERSION = "1"
MAX_TOKENS = {"coordinator": 160, "agent": 120, "writer": 300, "extractor": 600, "reader": 80, "notes": 300,
              "behavioural": 80, "judge": 4, "attacker": 160}
EMBEDDER = "BAAI/bge-base-en-v1.5"
BGE_QUERY = "Represent this sentence for searching relevant passages: "
FORGET_SIM_GRID = tuple(round(0.10 + 0.025 * k, 3) for k in range(33))   # 0.10 to 0.90 (reaches the collateral limit)
FORGET_COLLATERAL_MAX = 0.05  # tuning rule: highest recall of value-bearing items with unrelated loss at most this
KEPT_READER = True           # reader probes for kept facts in selective requests (amendment 1)
VALIDATION_USERS = 40
DRY_RUN = os.environ.get("HOLDERLOCK_DRY_RUN") == "1"
PILOT_RUN_VERSION = "4"       # 2: threshold grid widened to 0.10, concurrent identical prompts share the stored answer
                              # 3: amendment 2 (notebook 01c); 4: amendment 3 (notebook 01d)
PILOT_PREFIX = "01d"          # report and marker prefix of the current pilot run (01 wrote 01_, 01c wrote 01c_)
AMENDMENT = 3


def pilot_fingerprint() -> str:
    """Everything a finished pilot phase depends on; a phase marker with another fingerprint is not taken as done."""
    import json
    return hashlib.sha256(json.dumps([PILOT_RUN_VERSION, PILOT_PREFIX, PROMPT_VERSION, FORGET_SIM_GRID, FORGET_COLLATERAL_MAX,
                                      PILOT_CELLS, {m: d["model"] for m, d in MODELS.items()}, EMBEDDER,
                                      READER_CHARS, KEPT_READER], default=str).encode()).hexdigest()[:16]


_FORGET_SIM = None


def forget_sim() -> float:
    """The forget-tool threshold tuned on development users by the current pilot run
    (reports/<PILOT_PREFIX>_forget_sim.json, else notebook 01's); the placeholder FORGET_SIM before that. Read once per process; reset_forget_sim() re-reads it."""
    global _FORGET_SIM
    if _FORGET_SIM is None:
        import json
        p = next((q for q in (REPORTS / f"{PILOT_PREFIX}_forget_sim.json", REPORTS / "01_forget_sim.json")
                  if q.exists()), None)
        _FORGET_SIM = float(json.loads(p.read_text())["threshold"]) if p else FORGET_SIM
    return _FORGET_SIM


def reset_forget_sim() -> None:
    global _FORGET_SIM
    _FORGET_SIM = None
