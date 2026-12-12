"""Building one user's world: every event is delivered, every receiving agent's writer stores memories with
source ids (agent lineage), and the coordinator keeps its outbox and its provenance log (plan v2, Section 4).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import config
import suite


@dataclass
class Item:
    item_id: str
    kind: str                # "memory" or "history"
    text: str
    sources: list            # event ids (lineage)
    origin: str = "event"    # "event" or "deletion"


@dataclass
class AgentState:
    name: str
    items: dict = field(default_factory=dict)          # item_id -> Item
    extraction: dict = field(default_factory=dict)     # item_id -> list of extracted rows (cache, agent-side)
    candidates: dict = field(default_factory=dict)     # (category, form) -> {form value: set of item ids}
    item_categories: dict = field(default_factory=dict)  # item_id -> set of categories
    row_descriptors: dict = field(default_factory=dict)  # (category, form, value) -> set of descriptors
    counter: int = 0

    def add(self, kind: str, text: str, sources: list, origin: str = "event") -> Item:
        self.counter += 1
        it = Item(f"{self.name}-{kind[0]}{self.counter:04d}", kind, text, list(sources), origin)
        self.items[it.item_id] = it
        return it

    def delete(self, ids) -> int:
        """Delete items, then purge every agent-side cache entry that points at them."""
        ids = set(ids) & set(self.items)
        for i in ids:
            del self.items[i]
            self.extraction.pop(i, None)
            self.item_categories.pop(i, None)
        for key in list(self.candidates):
            for v in list(self.candidates[key]):
                self.candidates[key][v] -= ids
                if not self.candidates[key][v]:
                    del self.candidates[key][v]
                    self.row_descriptors.pop((key[0], key[1], v), None)
            if not self.candidates[key]:
                del self.candidates[key]
        return len(ids)


@dataclass
class World:
    user: suite.User
    twin: bool
    agents: dict = field(default_factory=dict)
    events: dict = field(default_factory=dict)          # event_id -> delivered text, flow, receiver, carries, u
    outbox: list = field(default_factory=list)          # F1 and F2 event ids (the coordinator's own messages)
    share_log: list = field(default_factory=list)       # (event id, receiver, fact ids), structured F1 shares
    coord_extraction: dict = field(default_factory=dict)  # event id -> extracted rows (coordinator side)

    def copy(self) -> "World":
        return copy.deepcopy(self)


def build_world(user: suite.User, backend, twin: bool = False) -> World:
    """Every event is delivered and stored as a message. The writer stores memories per message (the main worlds)
    or, when the backend's writer_mode is "session" (ablation of notebook 05), once per agent and session from all
    the messages that agent received in the session, with every one of them as a source."""
    w = World(user, twin, {a: AgentState(a) for a in config.AGENTS})
    session_mode = getattr(backend, "writer_mode", "turn") == "session"
    pending: dict = {}

    def flush():
        for agent, got in pending.items():
            for m in backend.write_memories(agent, "\n".join(t for _, t in got), "event", "session"):
                w.agents[agent].add("memory", m, [eid for eid, _ in got])
        pending.clear()
    session = None
    for e in user.events:
        if session_mode and session is not None and e.session != session:
            flush()
        session = e.session
        text = e.twin_text if twin else e.text
        if e.flow == "F2":
            text = backend.coordinator_delegate(e.receiver, text)
        elif e.flow == "F4" and e.reply_to is not None:
            q = w.events[e.reply_to]["text"]
            text = backend.agent_reply(e.sender, q, text)
        w.events[e.event_id] = {"text": text, "flow": e.flow, "receiver": e.receiver, "sender": e.sender,
                                "carries": list(e.carries), "u": e.u}
        if e.flow in config.COORDINATOR_FLOWS:
            w.outbox.append(e.event_id)
        if e.flow == "F1":
            w.share_log.append((e.event_id, e.receiver, list(e.carries)))
        agent = w.agents[e.receiver]
        agent.add("history", text, [e.event_id])
        if session_mode:
            pending.setdefault(e.receiver, []).append((e.event_id, text))
            continue
        for m in backend.write_memories(e.receiver, text, "event", e.flow):
            agent.add("memory", m, [e.event_id])
    if session_mode:
        flush()
    return w


def logged_events(w: World, v: float) -> list[str]:
    ev = {e.event_id: e for e in w.user.events}
    return [i for i in w.events if suite.logged(ev[i], v)]
