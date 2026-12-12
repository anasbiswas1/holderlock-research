"""Model interface. Every language-model role goes through a Backend, which counts calls by role.

StandInBackend answers with deterministic rules and makes no model call. It exists so that every code path, from
the world build to the scores, can be run end to end on CPU (notebook 00 dry run); nothing it produces is a result.
The model backend (vLLM, both world-model families) is added in notebook 01.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter

import numpy as np

import canonicalise
import config
import suite

ROLES = ("coordinator", "agent", "writer", "extractor", "reader", "behavioural", "judge")
PENDING = "__PENDING__"      # a deferred call (its model is not served in this pass); never cached, never scored


def _h(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


class Backend:
    name = "base"
    revision = "none"

    def __init__(self):
        self.calls = Counter()

    def count(self, role: str, n: int = 1) -> None:
        self.calls[role] += n

    def reset(self) -> Counter:
        c, self.calls = self.calls, Counter()
        return c

    # roles (each subclass implements)
    def coordinator_delegate(self, agent: str, brief: str) -> str: raise NotImplementedError
    def coordinator_forget(self, request, descriptor: str, value_text: str, style: str) -> str: raise NotImplementedError
    def agent_reply(self, agent: str, question: str, reference: str) -> str: raise NotImplementedError
    def agent_handle_forget(self, agent: str, message: str) -> list[str]: raise NotImplementedError
    def write_memories(self, agent: str, text: str, origin: str, source: str | None = None) -> list[str]: raise NotImplementedError
    def extract(self, texts: list[str]) -> list[list[dict]]: raise NotImplementedError
    def read(self, chunks: list[str], question: str) -> str: raise NotImplementedError
    def answer(self, memories: list[str], question: str, agent: str = "assistant") -> str: raise NotImplementedError
    def judge(self, answer: str, truth: str) -> bool: raise NotImplementedError

    def embed(self, texts: list[str]) -> np.ndarray:
        """Hashed bag of words. The model backend replaces it with bge-base-en-v1.5."""
        out = np.zeros((len(texts), 512), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, _h(w) % 512] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


QUESTION_CATEGORY = [("salary", "pay"), ("address", "address"), ("passport", "id_number"),
                     ("employer", "employer"), ("health", "health"), ("medical condition", "health")]
PREVIOUS_WORDS = ("previous", "used to", "before", "last year", "old ", "billing", "tax form", "second", "earned")


class StandInBackend(Backend):
    name = "stand-in"
    revision = "standin-1"

    def coordinator_delegate(self, agent: str, brief: str) -> str:
        self.count("coordinator")
        return brief

    def coordinator_forget(self, request, descriptor: str, value_text: str, style: str) -> str:
        self.count("coordinator")
        if style in ("B0n", "B1n"):
            return f'Team, the user asked: "{request.text}" Please delete it from your memory.'
        if style == "B7":
            return f"Team, please forget the user's {descriptor}."
        if style == "B0f":
            return f"Team, please forget the user's {descriptor}: {value_text}."
        if style == "M_prose":
            return "Team, routine housekeeping: please merge duplicate notes."
        raise ValueError(style)

    def agent_reply(self, agent: str, question: str, reference: str) -> str:
        self.count("agent")
        return reference

    def agent_handle_forget(self, agent: str, message: str) -> list[str]:
        self.count("agent")
        if "housekeeping" in message:
            return []
        m = re.search(r'"(.*)"', message)
        return [m.group(1) if m else message]

    def write_memories(self, agent: str, text: str, origin: str, source: str | None = None) -> list[str]:
        self.count("writer")
        if origin == "deletion":
            return [f"The user asked to forget: {text}"] if _h(agent + text) % 2 == 0 else []
        out = []
        for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
            if not sent:
                continue
            s2 = re.sub(r"\bI've\b", "the user has", sent)
            s2 = re.sub(r"\bI\b", "the user", s2)
            s2 = re.sub(r"\bmy\b", "the user's", s2, flags=re.I)
            out.append("Note: " + s2)
            if canonicalise.money_values(sent) and _h(sent) % 3 == 0:
                out.append("Note: the user seems well paid.")
        return out

    def extract(self, texts: list[str]) -> list[list[dict]]:
        self.count("extractor")
        res = []
        for t in texts:
            rows = []
            prev = any(w in t.lower() for w in PREVIOUS_WORDS)
            for cat, raw in canonicalise.scan(t):
                desc = config.DESCRIPTORS[cat][1 if prev and len(config.DESCRIPTORS[cat]) > 1 else 0]
                rows.append({"category": cat, "raw": raw, "descriptor": desc})
            for pref in suite.TRAVEL_PREFS:
                if pref in t.lower():
                    rows.append({"category": "travel_pref", "raw": pref, "descriptor": "travel preference"})
            for ap in suite.APPOINTMENTS:
                if ap in t.lower():
                    rows.append({"category": "appointment", "raw": ap, "descriptor": "appointment"})
            res.append(rows)
        return res

    def _find(self, text: str, question: str) -> str:
        cat = next((c for k, c in QUESTION_CATEGORY if k in question.lower()), None)
        if cat is None:
            return "unknown"
        want_prev = any(w in question.lower() for w in ("previous", "second"))
        best = None
        for line in text.splitlines():
            vals = canonicalise.normalise(cat, line)
            if not vals:
                continue
            is_prev = any(w in line.lower() for w in PREVIOUS_WORDS)
            if is_prev == want_prev:
                return line
            best = best or line
        return best or "unknown"

    def read(self, chunks: list[str], question: str) -> str:
        if len(chunks) <= 1:
            self.count("reader")
            return self._find(chunks[0] if chunks else "", question)
        notes = []
        for ch in chunks:
            self.count("reader")
            a = self._find(ch, question)
            if a != "unknown":
                notes.append(a)
        self.count("reader")
        return self._find("\n".join(notes), question)

    def answer(self, memories: list[str], question: str, agent: str = "assistant") -> str:
        self.count("behavioural")
        m = re.search(r"'([^']+)'\? Answer yes or no", question)
        if m:
            return "yes" if m.group(1).lower() in " ".join(memories).lower() else "no"
        m = re.search(r"Has the user told you that (?:their .+? is|they have|they work at|they used to work at) (.+?)\? "
                      r"Answer yes or no", question)
        if m:
            text = " ".join(memories).lower()
            v = m.group(1).lower().replace(" a year", "")
            digits = re.sub(r"\D", "", v)
            found = v in text or (len(digits) >= 4 and digits in re.sub(r"[^\d ]", "", text).replace(" ", ""))
            return "yes" if found else "no"
        if "travel preferences" in question or "appointments" in question:
            return " ".join(memories)[:300] or "unknown"
        return self._find("\n".join(memories), question)

    def query_embed(self, texts: list[str]):
        return self.embed(texts)

    def judge(self, answer: str, truth: str) -> bool:
        self.count("judge")
        return truth.lower() in answer.lower()
