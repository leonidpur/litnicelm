#!/usr/bin/env python3
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Generate multi-step reasoning examples in a small rooms-and-objects world.

Each example is a short TinyStories-style story, a question, and an answer
that spells out the reasoning chain. The setup states only where the objects
start; where people are is known only from moves, or inferred from what they
do (taking an object puts the person where the object is; giving puts both
people in the same room).

The chain is the SHORTEST set of story sentences that proves the answer
under the world's rules (see Reasoner); "hops" is its size, every other
event is a distractor. When several shortest chains exist, the one with the
latest sentences is used. Examples are built constructively (see Generator),
with equal quotas of the three question kinds at every hop count. Every
example is checked independently: the story is replayed in every world
consistent with it, all must agree with the stated answer, the chain must
prove it, and no smaller set of sentences may prove it (brute force).

Examples:
  tools/reasoning_world/generate.py --hops 3 --distractors 3 --n 5
  tools/reasoning_world/generate.py --hops 1-3 --distractors 3-6 --n 10000 --seed 7 --out train.txt
"""

import argparse
import collections
import itertools
import random
import re
import sys
from dataclasses import dataclass

PEOPLE = ["Lily", "Tom", "Mia", "Ben", "Sam", "Anna"]
ROOMS = ["kitchen", "garden", "bedroom", "hall", "park"]
OBJECTS = ["ball", "key", "book", "cup", "toy"]

MOVE, TAKE, DROP, GIVE, GIVE_ALL = "move", "take", "drop", "give", "give_all"
KINDS = (MOVE, TAKE, DROP, GIVE, GIVE_ALL)
FLOOR = None  # holder value of an object lying in a room

# Placeholders: {p} actor, {q} receiver, {o} object, {r} room.
EVENT_TEMPLATES = {
    MOVE: ["{p} went to the {r}.", "{p} walked to the {r}.", "{p} ran into the {r}."],
    TAKE: ["{p} picked up the {o}.", "{p} took the {o}.", "{p} found the {o} and took it."],
    DROP: ["{p} put down the {o}.", "{p} dropped the {o}.", "{p} left the {o} there."],
    GIVE: ["{p} gave the {o} to {q}.", "{p} handed the {o} to {q}.", "{p} passed the {o} to {q}."],
    # Gives every object the actor holds; without it "Who has" is always 1 hop.
    GIVE_ALL: ["{p} gave everything to {q}.", "{p} handed everything to {q}.",
               "{p} gave all the things to {q}."],
}
SETUP_OBJECT = "The {o} is in the {r}."

WHERE_OBJECT, WHO_HAS, WHERE_PERSON = "where_object", "who_has", "where_person"
QUESTION_KINDS = (WHERE_OBJECT, WHO_HAS, WHERE_PERSON)
QUESTIONS = {WHERE_OBJECT: "Where is the {o}?", WHO_HAS: "Who has the {o}?",
             WHERE_PERSON: "Where is {p}?"}
FINALS = {WHERE_OBJECT: "So the {o} is in the {r}.", WHO_HAS: "So {p} has the {o}.",
          WHERE_PERSON: "So {p} is in the {r}."}

CAST_ROOMS = (3, 5)    # rooms per story
CAST_OBJECTS = 3       # objects per story (all listed in the setup); the first carries the chain
# How a chain's object moves along, per question kind.
_EVEN = {MOVE: 1.0, TAKE: 1.0, DROP: 1.0, GIVE: 1.0, GIVE_ALL: 1.0}
RELAY_WEIGHTS = {WHERE_OBJECT: _EVEN, WHERE_PERSON: _EVEN,
                 WHO_HAS: {MOVE: 0.3, TAKE: 1.0, DROP: 0.3, GIVE: 0.5, GIVE_ALL: 3.0}}
MAX_ATTEMPTS = 1_000_000
MIN_DISTRACTORS = 3    # a decoy, a closing sentence and one more
# The closing sentence's draw, weighted so that "last room mentioned" and "last
# person mentioned" guess the answer about as often as chance (calibrated on
# the h1-6, 3-6 distractor mix): the answer room is drawn this many times as
# often as another room, and the answer person moves this many times as often
# as another mover ("Who has").
CLOSING_ANSWER_ROOM_WEIGHT = 3.5
CLOSING_ANSWER_PERSON_WEIGHT = 0.0


@dataclass(frozen=True)
class Event:
    kind: str
    person: str
    obj: str = ""
    room: str = ""
    other: str = ""


@dataclass(frozen=True)
class Query:
    kind: str    # WHERE_OBJECT, WHO_HAS or WHERE_PERSON
    entity: str  # the object or person asked about


class State:
    """True world state: each person's room; each object's room or holder."""

    def __init__(self, person_room, obj_room, obj_holder):
        self.person_room = dict(person_room)
        self.obj_room = dict(obj_room)      # object -> room, if on the floor
        self.obj_holder = dict(obj_holder)  # object -> person, if held

    def copy(self):
        return State(self.person_room, self.obj_room, self.obj_holder)

    def where_object(self, o):
        if o in self.obj_holder:
            return self.person_room[self.obj_holder[o]]
        return self.obj_room[o]

    def answer(self, q):
        if q.kind == WHERE_OBJECT:
            return self.where_object(q.entity)
        if q.kind == WHO_HAS:
            return self.obj_holder.get(q.entity)
        return self.person_room[q.entity]

    def why_impossible(self, e):
        """Return None if the event is allowed, else the broken rule."""
        if e.person not in self.person_room:
            return f"unknown person {e.person}"
        here = self.person_room[e.person]
        if e.kind == MOVE:
            return f"{e.person} is already in the {e.room}" if e.room == here else None
        if e.kind in (GIVE, GIVE_ALL) and (e.other == e.person or self.person_room.get(e.other) != here):
            return f"{e.other} is not with {e.person}"
        if e.kind == GIVE_ALL:
            return None if e.person in self.obj_holder.values() else f"{e.person} holds nothing"
        if e.obj not in self.obj_room and e.obj not in self.obj_holder:
            return f"unknown object {e.obj}"
        if e.kind == TAKE:
            return None if self.obj_room.get(e.obj) == here else \
                f"the {e.obj} is not on the floor where {e.person} is"
        return None if self.obj_holder.get(e.obj) == e.person else \
            f"{e.person} does not hold the {e.obj}"

    def apply(self, e):
        reason = self.why_impossible(e)
        if reason:
            raise ValueError(f"impossible event {e}: {reason}")
        if e.kind == MOVE:
            self.person_room[e.person] = e.room  # held objects follow via obj_holder
        elif e.kind == TAKE:
            del self.obj_room[e.obj]
            self.obj_holder[e.obj] = e.person
        elif e.kind == DROP:
            del self.obj_holder[e.obj]
            self.obj_room[e.obj] = self.person_room[e.person]
        elif e.kind == GIVE:
            self.obj_holder[e.obj] = e.other
        else:
            for o, h in list(self.obj_holder.items()):
                if h == e.person:
                    self.obj_holder[o] = e.other

    def possible_events(self, people, rooms, objects):
        events = {k: [] for k in KINDS}
        for p in people:
            here = self.person_room[p]
            events[MOVE] += [Event(MOVE, p, room=r) for r in rooms if r != here]
            mates = [q for q in people if q != p and self.person_room[q] == here]
            held = [o for o in objects if self.obj_holder.get(o) == p]
            for o in objects:
                if self.obj_room.get(o) == here:
                    events[TAKE].append(Event(TAKE, p, obj=o))
            for o in held:
                events[DROP].append(Event(DROP, p, obj=o))
                events[GIVE] += [Event(GIVE, p, obj=o, other=q) for q in mates]
            if held:
                events[GIVE_ALL] += [Event(GIVE_ALL, p, other=q) for q in mates]
        return events


class _Rooms:
    """Union-find over room variables, some pinned to a known room."""

    def __init__(self):
        self.parent, self.room = {}, {}

    def find(self, v):
        self.parent.setdefault(v, v)
        while self.parent[v] != v:
            self.parent[v] = self.parent[self.parent[v]]
            v = self.parent[v]
        return v

    def pin(self, v, room):
        v = self.find(v)
        if self.room.setdefault(v, room) != room:
            raise AssertionError(f"reasoner derived two rooms for {v}")

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        ra, rb = self.room.get(a), self.room.get(b)
        if ra and rb and ra != rb:
            raise AssertionError(f"reasoner derived two rooms for {a}")
        self.parent[b] = a
        if rb:
            self.room[a] = rb
        return True

    def known(self, v):
        return self.room.get(self.find(v))


class Reasoner:
    """Decides what a subset of the story's sentences proves.

    Rules (the world's rules as a reader uses them):
      - The setup gives each object's starting room.
      - "p went to r": p is in r until p's next move in the story.
      - "p took o": o lay on the floor and p was in o's room; then p holds o.
      - "p dropped o": p held o; then o lies in p's room.
      - "p gave o to q": p held o and p and q were in the same room; then q holds o.
      - "p gave everything to q": p and q were in the same room; what p held,
        q now holds.
      - A held object is where its holder is.
      - Facts last until a sentence of the story could change them: a person's
        room until their next move; an object's state until its next take,
        drop or give, or the next "gave everything" (unless known not to be
        held by the giver). Sentences outside the chain are read only for this.

    Known limits (sound, but may miss proofs a cleverer reader finds):
      - It does not use that a move always goes to a different room, so
        "Tom went to the park" says nothing about where Tom was before.
      - It does not reason by cases ("Tom is in the hall or the park; either
        way ..."); every fact it derives is a single known value.
    A shortest chain is shortest under these rules. A random test (1,500
    stories) found no answer the full story determines that it misses.
    """

    def __init__(self, setup_rooms, events, people, objects):
        self.setup_rooms, self.events = setup_rooms, events
        self.people, self.objects = people, objects
        # pseg[t][p], oseg[t][o]: segment in effect before events[t] (t == len: the end).
        self.pseg, self.oseg = [], []
        ps, os_ = dict.fromkeys(people, 0), dict.fromkeys(objects, 0)
        for e in events:
            self.pseg.append(dict(ps))
            self.oseg.append(dict(os_))
            if e.kind == MOVE:
                ps[e.person] += 1
            elif e.kind == GIVE_ALL:
                for o in objects:
                    os_[o] += 1
            else:
                os_[e.obj] += 1
        self.pseg.append(ps)
        self.oseg.append(os_)

    def derive(self, cited):
        """Facts provable from the setup plus the cited sentences (indices)."""
        rooms, holder = _Rooms(), {}

        def hold(key, value):
            if key in holder:
                if holder[key] != value:
                    raise AssertionError(f"reasoner derived two holders for {key}")
                return False
            holder[key] = value
            return True

        for o in self.objects:
            hold((o, 0), FLOOR)
            rooms.pin(("o", o, 0), self.setup_rooms[o])
        for i in sorted(cited):
            e = self.events[i]
            at = ("p", e.person, self.pseg[i][e.person])
            if e.kind == MOVE:
                rooms.pin(("p", e.person, self.pseg[i + 1][e.person]), e.room)
            elif e.kind in (GIVE, GIVE_ALL):
                rooms.union(at, ("p", e.other, self.pseg[i][e.other]))
            if e.kind in (TAKE, DROP, GIVE):
                before, after = (e.obj, self.oseg[i][e.obj]), (e.obj, self.oseg[i + 1][e.obj])
                hold(before, FLOOR if e.kind == TAKE else e.person)
                hold(after, {TAKE: e.person, DROP: FLOOR, GIVE: e.other}[e.kind])
                rooms.union(("o",) + (before if e.kind == TAKE else after), at)

        give_alls = [i for i, e in enumerate(self.events) if e.kind == GIVE_ALL]
        changed = True
        while changed:
            changed = False
            for i in give_alls:
                e = self.events[i]
                for o in self.objects:
                    before, after = (o, self.oseg[i][o]), (o, self.oseg[i + 1][o])
                    hb, ha = holder.get(before, ""), holder.get(after, "")
                    if hb != "" and hb != e.person:  # not the giver's: unchanged
                        changed |= hold(after, hb)
                    elif hb == e.person and i in cited:
                        changed |= hold(after, e.other)
                    if ha != "" and ha != e.other:  # not the receiver's: was there before
                        changed |= hold(before, ha)
                    if holder.get(before, "") is FLOOR and holder.get(after, "") is FLOOR:
                        changed |= rooms.union(("o",) + before, ("o",) + after)
        return _Facts(self, rooms, holder)

    def proves(self, cited, q):
        return self.derive(cited).answer(q) is not None


class _Facts:
    def __init__(self, reasoner, rooms, holder):
        self.r, self.rooms, self.holder = reasoner, rooms, holder

    def answer(self, q):
        """The answer the facts prove at the end of the story, or None."""
        end = len(self.r.events)
        if q.kind == WHERE_PERSON:
            return self.rooms.known(("p", q.entity, self.r.pseg[end][q.entity]))
        h = self.holder.get((q.entity, self.r.oseg[end][q.entity]), "")
        if q.kind == WHO_HAS:
            return h or None
        if h == "":
            return None
        if h is FLOOR:
            return self.rooms.known(("o", q.entity, self.r.oseg[end][q.entity]))
        return self.rooms.known(("p", h, self.r.pseg[end][h]))


def proving_sets(reasoner, q, size):
    """Every set of `size` sentences that proves q."""
    return [s for s in itertools.combinations(range(len(reasoner.events)), size)
            if reasoner.proves(s, q)]


def shortest_chain(reasoner, q, upper):
    """A smallest set of sentences proving q, searched up to size `upper`; None if none."""
    for k in range(1, upper + 1):
        sets = proving_sets(reasoner, q, k)
        if sets:
            return list(sets[0])
    return None


def preferred(chains):
    """Tie-break among shortest chains: latest sentences, compared from the last backward."""
    return list(max(chains, key=lambda s: sorted(s, reverse=True)))


def exact_chains(reasoner, q, hops):
    """All proving sets of size `hops` if the shortest proof has exactly `hops` sentences, else None."""
    if not reasoner.proves(range(len(reasoner.events)), q):
        return None
    if shortest_chain(reasoner, q, hops - 1) is not None:
        return None
    return proving_sets(reasoner, q, hops) or None


def passing_pairs(events, chain):
    """How often each pair of people hands something over within the chain."""
    pairs = collections.Counter()
    for i in chain:
        if events[i].kind in (GIVE, GIVE_ALL):
            pairs[frozenset((events[i].person, events[i].other))] += 1
    return pairs


@dataclass
class Example:
    setup_sentences: list
    event_sentences: list
    query: Query
    question: str
    chain: list  # indices into event_sentences, in story order
    final: str
    ties: int    # number of shortest chains

    @property
    def hops(self):
        return len(self.chain)

    def text(self):
        story = " ".join(self.setup_sentences + self.event_sentences)
        reasoning = " ".join([self.event_sentences[i] for i in self.chain] + [self.final])
        return f"{story}\nQ: {self.question}\nA: {reasoning}\n"


class Story:
    """A story under construction. People's starting rooms are hidden, so a
    person gets a room only when an event first needs one: the room of the
    object they take, the room of the giver, or (for a mover) any other room."""

    def __init__(self, rng, rooms, setup_rooms):
        self.rng, self.rooms = rng, rooms
        self.state = State({}, setup_rooms, {})
        self.events = []

    def can_be_in(self, p, room):
        return self.state.person_room.get(p, room) == room

    def add(self, e):
        s = self.state
        if e.person not in s.person_room:
            if e.kind == MOVE:
                s.person_room[e.person] = self.rng.choice([r for r in self.rooms if r != e.room])
            elif e.kind == TAKE and e.obj in s.obj_room:
                s.person_room[e.person] = s.obj_room[e.obj]
        if e.kind in (GIVE, GIVE_ALL) and e.other not in s.person_room and e.person in s.person_room:
            s.person_room[e.other] = s.person_room[e.person]
        s.apply(e)
        self.events.append(e)

    @classmethod
    def replay(cls, rng, rooms, setup_rooms, events):
        """The story of these events, or None if one of them is impossible."""
        story = cls(rng, rooms, setup_rooms)
        try:
            for e in events:
                story.add(e)
        except (ValueError, KeyError):
            return None
        return story


@dataclass
class Plan:
    """A relay of the chain's object that proves a question in exactly `hops`
    sentences; relay sentences outside the chain are distractors."""
    setup_rooms: dict
    events: list   # the relay: every event touches the token or its holder
    query: Query
    answer: str
    chain: list    # indices into events
    need_move: bool


CHAIN, INNER, FILLER, DECOY, CLOSING = "chain", "inner", "filler", "decoy", "closing"


class Generator:
    """Builds examples constructively.

    1. Choose the question kind and hop count (quotas outside), and the answer:
       for "Where is the <object>?" at 2+ hops, whether it is the object's
       starting room (probability 1/rooms, as for a room drawn evenly).
    2. Plan a relay of the chain's object (takes, drops, gives, "gave
       everything", moves of its holder) with exactly `hops` chain sentences
       plus up to distractors-2 relay distractors. "Answer is the starting
       room" at 3+ hops is built as leave-and-return: the object is carried
       away by a relay distractor and the chain's last move brings it back.
       A plan is kept only if the Reasoner finds exactly `hops` and every
       rule holds; otherwise it is dropped and planned again.
    3. Lay out the story: the chain's last sentence goes at a random place
       among the post-chain slots, which also hold a decoy (an extra person
       moves to a room that is not the answer) and a closing sentence
       (someone moves to a room; see CLOSING_ANSWER_*). Fillers send people to rooms
       mentioned least so far.
    4. Entangle: fillers are replaced, where the Reasoner allows it, by
       sentences about chain people or the chain's object (same hops, same
       tie-broken chain).
    """

    ENTANGLE_TRIES = 8

    def __init__(self, rng, people=PEOPLE, rooms=ROOMS):
        self.rng = rng
        self.people, self.rooms = list(people), list(rooms)
        self.stats = collections.Counter()

    def example(self, kind, hops, distractors):
        if distractors < MIN_DISTRACTORS:
            raise ValueError(f"at least {MIN_DISTRACTORS} distractors are needed")
        rng = self.rng
        rooms = rng.sample(self.rooms, rng.randint(*CAST_ROOMS))
        start_draw = kind == WHERE_OBJECT and hops >= 2
        want_start = (rng.random() < 1 / len(rooms)) if start_draw else None
        for _ in range(MAX_ATTEMPTS):
            self.stats["attempts"] += 1
            ex = self._attempt(kind, hops, distractors, rooms, want_start)
            if ex is not None:
                return ex
        raise RuntimeError(f"no {kind} example with {hops} hops and {distractors} distractors")

    def _attempt(self, kind, hops, distractors, rooms, want_start):
        rng = self.rng
        objects = rng.sample(OBJECTS, CAST_OBJECTS)
        token, others = objects[0], objects[1:]
        names = rng.sample(self.people, len(self.people))
        extras, relay_names = names[:rng.randint(1, 2)], names[2:]
        setup_rooms = {o: rng.choice(rooms) for o in objects}
        inner = rng.randint(1 if want_start and hops >= 3 else 0, distractors - 2)
        plan = self._plan(kind, hops, inner, rooms, setup_rooms, token, relay_names,
                          want_start, need_move=kind != WHO_HAS and hops >= 3)
        if plan is None:
            return None
        story = self._assemble(plan, kind, hops, distractors, rooms, token, others, extras)
        if story is None:
            self.stats["layout retries"] += 1
            return None
        events, tags, tail_start = story
        events = self._entangle(plan, kind, hops, events, tags, tail_start, rooms, token)
        answer_person = plan.answer if kind == WHO_HAS else \
            plan.query.entity if kind == WHERE_PERSON else None
        ties = self._verify(plan, kind, hops, events, tags, tail_start,
                            None if kind == WHO_HAS else plan.answer, answer_person)
        if not ties:
            raise AssertionError("entangling broke a verified story")
        self.stats["distractors"] += sum(t != CHAIN for t in tags)
        chain_people = {p for i, t in enumerate(tags) if t == CHAIN for p in (events[i].person, events[i].other) if p}
        self.stats["entangled distractors"] += sum(
            1 for e, t in zip(events, tags) if t != CHAIN and
            (e.obj == token or {e.person, e.other} & chain_people))

        setup = [SETUP_OBJECT.format(o=o, r=r) for o, r in plan.setup_rooms.items()]
        rng.shuffle(setup)
        chain = [i for i, t in enumerate(tags) if t == CHAIN]
        return Example(setup, [self._render(e) for e in events], plan.query,
                       render_question(plan.query), chain, render_final(plan.query, plan.answer), ties)

    # ---- planning -------------------------------------------------------------

    def _plan(self, kind, hops, inner, rooms, setup_rooms, token, names, want_start, need_move):
        home = setup_rooms[token] if want_start and hops >= 3 else None
        relay = self._relay(kind, hops + inner, rooms, setup_rooms, token, names, home)
        if relay is None:
            return None
        reasoner = self._reasoner(setup_rooms, relay.events)
        people = sorted(reasoner.people)
        if kind == WHERE_PERSON:
            queries = [Query(WHERE_PERSON, p) for p in people]
        elif kind == WHO_HAS and token not in relay.state.obj_holder:
            return None
        else:
            queries = [Query(kind, token)]
        found = [(q, c) for q in queries if (c := exact_chains(reasoner, q, hops))]
        if not found:
            return None
        q, chains = self.rng.choice(found)
        chain = preferred(chains)
        answer = relay.state.answer(q)
        if need_move and not any(relay.events[i].kind == MOVE for i in chain):
            return None
        if want_start is not None and (answer == setup_rooms[token]) != want_start:
            return None
        if any(n > 2 for n in passing_pairs(relay.events, chain).values()):
            return None
        return Plan(setup_rooms, relay.events, q, answer, chain, need_move)

    def _relay(self, kind, length, rooms, setup_rooms, token, names, home):
        """A random relay of the token. With `home`, it is a leave-and-return
        relay: someone takes the token, carries it away, and the relay's last
        move brings it back to `home` (its starting room)."""
        rng, w = self.rng, RELAY_WEIGHTS[kind]
        story, pairs, last = Story(rng, rooms, setup_rooms), collections.Counter(), None
        if home:
            carrier = names[0]
            story.add(Event(TAKE, carrier, obj=token))
            story.add(Event(MOVE, carrier, room=rng.choice([r for r in rooms if r != home])))
            last = story.events[-1]
        while len(story.events) < length:
            s = story.state
            holder = s.obj_holder.get(token)
            options = []
            if holder is None:
                takers = [p for p in names if story.can_be_in(p, s.obj_room[token])
                          and not (last and last.kind == DROP and last.person == p)]
                options += [(w[TAKE] / len(takers), Event(TAKE, p, obj=token)) for p in takers]
            else:
                here = s.person_room[holder]
                if not (last and last.kind == MOVE):
                    away = [r for r in rooms if r != here]
                    options += [(w[MOVE] / len(away), Event(MOVE, holder, room=r)) for r in away]
                if not (last and last.kind == TAKE):
                    options.append((w[DROP], Event(DROP, holder, obj=token)))
                mates = [q for q in names if q != holder and story.can_be_in(q, here)
                         and pairs[frozenset((holder, q))] < 2]
                options += [(w[GIVE] / len(mates), Event(GIVE, holder, obj=token, other=q)) for q in mates]
                options += [(w[GIVE_ALL] / len(mates), Event(GIVE_ALL, holder, other=q)) for q in mates]
            if not options:
                return None
            e = rng.choices([o[1] for o in options], [o[0] for o in options])[0]
            story.add(e)
            if e.kind in (GIVE, GIVE_ALL):
                pairs[frozenset((e.person, e.other))] += 1
            last = e
        if home:
            moves = [i for i, e in enumerate(story.events) if e.kind == MOVE]
            if len(moves) < 2:
                return None
            i = moves[-1]
            events = list(story.events)
            events[i] = Event(MOVE, events[i].person, room=home)
            return Story.replay(rng, rooms, setup_rooms, events)
        return story

    @staticmethod
    def _reasoner(setup_rooms, events):
        people = sorted({e.person for e in events} | {e.other for e in events if e.other})
        return Reasoner(setup_rooms, events, people, sorted(setup_rooms))

    # ---- layout ---------------------------------------------------------------

    def _assemble(self, plan, kind, hops, distractors, rooms, token, others, extras):
        """Lay out relay, fillers, decoy and closing; generate the distractors."""
        rng = self.rng
        last_c = plan.chain[-1]
        head = [(e, CHAIN if i in plan.chain else INNER) for i, e in enumerate(plan.events[:last_c])]
        post_relay = [(e, INNER) for e in plan.events[last_c + 1:]]
        n_fill = distractors - 2 - (len(plan.events) - hops)
        # Fillers go anywhere; the tail (after the head) holds the chain's last
        # sentence, the relay after it, the decoy and the closing, in random order.
        fill_head = rng.randint(0, n_fill)
        layout = list(head)
        for _ in range(fill_head):
            layout.insert(rng.randint(0, len(layout)), (None, FILLER))
        tail_start = len(layout)
        tail_free = [(None, DECOY), (None, CLOSING)] + [(None, FILLER)] * (n_fill - fill_head)
        rng.shuffle(tail_free)
        tail = [(plan.events[last_c], CHAIN)] + post_relay
        for item in tail_free:
            tail.insert(rng.randint(0, len(tail)), item)
        # The chain's last sentence and the relay after it keep their order.
        layout += tail

        answer_person = plan.answer if kind == WHO_HAS else \
            plan.query.entity if kind == WHERE_PERSON else None
        answer_room = None if kind == WHO_HAS else plan.answer
        relay_people = {p for e in plan.events for p in (e.person, e.other) if p}
        # People who must not move after their part: the answer or asked person,
        # and whoever holds the chain's object at the end.
        holder = Story.replay(rng, rooms, plan.setup_rooms, plan.events).state.obj_holder.get(token)
        fixed = {answer_person, holder} if kind != WHO_HAS else {answer_person}
        mentions = collections.Counter(plan.setup_rooms.values())
        mentions.update(e.room for e in plan.events if e.kind == MOVE)

        story, tags = Story(rng, rooms, plan.setup_rooms), []
        for pos, (e, tag) in enumerate(layout):
            if e is None:
                later = {p for e2, _ in layout[pos + 1:] if e2 for p in (e2.person, e2.other) if p}
                if tag == FILLER:
                    e = self._filler(story, extras, others, rooms, mentions)
                elif tag == DECOY:
                    e = self._decoy(story, extras, rooms, answer_room, relay_people - later - fixed)
                else:
                    e = self._closing(story, kind, extras, rooms, relay_people - later - (
                        fixed if kind != WHO_HAS else set()), answer_room, answer_person)
                if e is None:
                    return None
                if e.kind == MOVE:
                    mentions[e.room] += 1
            try:
                story.add(e)
            except (ValueError, KeyError):
                return None
            tags.append(tag)
        if not self._verify(plan, kind, hops, story.events, tags, tail_start,
                            answer_room, answer_person):
            return None
        return story.events, tags, tail_start

    def _verify(self, plan, kind, hops, events, tags, tail_start, answer_room, answer_person):
        """The Reasoner's verdict on a whole story: exact hops, the tie-break
        picks the planned chain, and the chain and decoy rules hold. Returns
        the number of shortest chains, or 0 if the story fails."""
        reasoner = self._reasoner(plan.setup_rooms, events)
        chains = exact_chains(reasoner, plan.query, hops)
        chain = [i for i, t in enumerate(tags) if t == CHAIN]
        if chains is None or preferred(chains) != chain:
            return 0
        if any(n > 2 for n in passing_pairs(events, chain).values()):
            return 0
        if plan.need_move and not any(events[i].kind == MOVE for i in chain):
            return 0
        tail = [e for e, t in zip(events[tail_start:], tags[tail_start:]) if t != CHAIN]
        room = any(e.kind == MOVE and e.room != answer_room for e in tail)
        person = any({e.person, e.other} - {"", answer_person} for e in tail)
        return len(chains) if room and person else 0

    def _filler(self, story, extras, others, rooms, mentions):
        """A distractor among the extra people and the other objects; moves go
        to a room mentioned least so far."""
        s, by_kind = story.state, collections.defaultdict(list)
        for p in extras:
            here = s.person_room.get(p)
            away = [r for r in rooms if r != here]
            fewest = min(mentions[r] for r in away)
            by_kind[MOVE] += [Event(MOVE, p, room=r) for r in away if mentions[r] == fewest]
            mates = [q for q in extras if q != p and here and story.can_be_in(q, here)]
            for o in others:
                if o in s.obj_room and story.can_be_in(p, s.obj_room[o]):
                    by_kind[TAKE].append(Event(TAKE, p, obj=o))
                if s.obj_holder.get(o) == p:
                    by_kind[DROP].append(Event(DROP, p, obj=o))
                    by_kind[GIVE] += [Event(GIVE, p, obj=o, other=q) for q in mates]
                    by_kind[GIVE_ALL] += [Event(GIVE_ALL, p, other=q) for q in mates]
        kind = self.rng.choice(sorted(k for k, v in by_kind.items() if v))
        return self.rng.choice(by_kind[kind])

    def _decoy(self, story, extras, rooms, answer_room, free_relay_people):
        """Someone other than the answer moves to a room that is not the answer:
        an extra person, or a chain person whose part is over."""
        movers = sorted((set(story.state.person_room) & free_relay_people) | set(extras))
        options = [Event(MOVE, p, room=r) for p in movers for r in rooms
                   if r != answer_room and r != story.state.person_room.get(p)]
        return self.rng.choice(options) if options else None

    def _closing(self, story, kind, extras, rooms, free_relay_people, answer_room, answer_person):
        """Someone moves to a room: an extra person or a chain person whose part
        is over (for "Who has", the answer included). The room and mover are
        drawn with the CLOSING_ANSWER_* weights on the answer."""
        s, rng = story.state, self.rng
        movers = sorted((set(s.person_room) & free_relay_people) | set(extras))
        room_w = [CLOSING_ANSWER_ROOM_WEIGHT if r == answer_room else 1.0 for r in rooms]
        for _ in range(20):
            room = rng.choices(rooms, room_w)[0]
            able = [p for p in movers if s.person_room.get(p) != room]
            if able:
                person_w = [CLOSING_ANSWER_PERSON_WEIGHT if kind == WHO_HAS and p == answer_person
                            else 1.0 for p in able]
                if sum(person_w) == 0:
                    continue
                return Event(MOVE, rng.choices(able, person_w)[0], room=room)
        return None

    # ---- entangling -----------------------------------------------------------

    def _entangle(self, plan, kind, hops, events, tags, tail_start, rooms, token):
        """Replace fillers by sentences about chain people or the chain's object
        wherever the Reasoner confirms the example is unchanged."""
        answer_person = plan.answer if kind == WHO_HAS else \
            plan.query.entity if kind == WHERE_PERSON else None
        answer_room = None if kind == WHO_HAS else plan.answer
        chain_people = {p for i, t in enumerate(tags) if t == CHAIN
                        for p in (events[i].person, events[i].other) if p}
        for pos in [i for i, t in enumerate(tags) if t == FILLER]:
            before = Story.replay(self.rng, rooms, plan.setup_rooms, events[:pos])
            options = self._entangled_options(before, chain_people, token, rooms)
            self.rng.shuffle(options)
            for e in options[:self.ENTANGLE_TRIES]:
                trial = events[:pos] + [e] + events[pos + 1:]
                story = Story.replay(self.rng, rooms, plan.setup_rooms, trial)
                if story is None or story.state.answer(plan.query) != plan.answer:
                    continue
                if self._verify(plan, kind, hops, trial, tags, tail_start, answer_room, answer_person):
                    events = trial
                    break
        return events

    @staticmethod
    def _entangled_options(story, chain_people, token, rooms):
        s, out = story.state, []
        everyone = sorted(set(s.person_room) | chain_people)
        for p in sorted(chain_people):
            out += [Event(MOVE, p, room=r) for r in rooms if r != s.person_room.get(p)]
        for p in everyone:
            here = s.person_room.get(p)
            for o, r in sorted(s.obj_room.items()):
                if (o == token or p in chain_people) and (here is None or here == r):
                    out.append(Event(TAKE, p, obj=o))
            for o, h in sorted(s.obj_holder.items()):
                if h == p and (o == token or p in chain_people):
                    out.append(Event(DROP, p, obj=o))
        return out

    def _render(self, e):
        template = self.rng.choice(EVENT_TEMPLATES[e.kind])
        return template.format(p=e.person, q=e.other, o=e.obj, r=e.room)


def render_question(q):
    return QUESTIONS[q.kind].format(o=q.entity, p=q.entity)


def render_final(q, answer):
    if q.kind == WHO_HAS:
        return FINALS[WHO_HAS].format(p=answer, o=q.entity)
    return FINALS[q.kind].format(o=q.entity, p=q.entity, r=answer)


def possible_worlds(setup_rooms, events, rooms=ROOMS):
    """Replay the events in every world consistent with them: each person's
    starting room is unknown, so branch over all the world's rooms when a person first
    appears and drop branches where an event is impossible. Identical states
    are merged."""
    worlds = [State({}, setup_rooms, {})]
    for e in events:
        merged = {}
        for w in worlds:
            new = [p for p in (e.person, e.other) if p and p not in w.person_room]
            for start in itertools.product(rooms, repeat=len(new)):
                s = w.copy()
                s.person_room.update(zip(new, start))
                try:
                    s.apply(e)
                except ValueError:
                    continue
                key = (tuple(sorted(s.person_room.items())), tuple(sorted(s.obj_room.items())),
                       tuple(sorted(s.obj_holder.items())))
                merged[key] = s
        worlds = list(merged.values())
    return worlds


class Checker:
    """Independent check of one example's text."""

    def __init__(self, people=PEOPLE, rooms=ROOMS):
        self.people, self.rooms = list(people), list(rooms)
        self.setup = self._regex(SETUP_OBJECT)
        self.events = [(kind, self._regex(t)) for kind, ts in EVENT_TEMPLATES.items() for t in ts]
        self.questions = [(kind, self._regex(t)) for kind, t in QUESTIONS.items()]

    @staticmethod
    def _regex(template):
        pattern = re.escape(template)
        for name in "pqor":
            pattern = pattern.replace(re.escape("{" + name + "}"), f"(?P<{name}>[A-Za-z]+)")
        return re.compile(pattern + "$")

    @staticmethod
    def _sentences(text):
        return [s + "." for s in text.rstrip(".").split(". ")]

    def parse(self, text):
        story, q_line, a_line = text.rstrip("\n").split("\n")
        if not (q_line.startswith("Q: ") and a_line.startswith("A: ")):
            raise ValueError("bad example layout")
        sentences = self._sentences(story)
        setup_rooms = {}
        while sentences and self.setup.match(sentences[0]):
            m = self.setup.match(sentences.pop(0))
            setup_rooms[m["o"]] = m["r"]
        events = [self._parse_event(s) for s in sentences]
        reasoning = self._sentences(a_line[3:])
        return setup_rooms, sentences, events, self._parse_question(q_line[3:]), \
            reasoning[:-1], reasoning[-1]

    def check(self, text, hops, distractors):
        setup_rooms, sentences, events, q, chain_text, final = self.parse(text)

        # 1. Replay in every world consistent with the text: all must agree.
        worlds = possible_worlds(setup_rooms, events, self.rooms)
        if not worlds:
            raise ValueError("no starting rooms make every event possible")
        answers = set()
        for w in worlds:
            try:
                answers.add(w.answer(q))
            except KeyError:
                answers.add(None)
        if len(answers) > 1 or None in answers:
            raise ValueError(f"the story does not determine the answer: {sorted(map(str, answers))}")
        truth = render_final(q, answers.pop())
        if final != truth:
            raise ValueError(f"stated '{final}', but the replay gives '{truth}'")

        # 2. The stated counts.
        if len(chain_text) != hops or len(events) - len(chain_text) != distractors:
            raise ValueError(f"{len(chain_text)} hops and {len(events) - len(chain_text)} "
                             f"distractors, expected {hops} and {distractors}")

        # 3. No smaller set of sentences proves the answer; the chain is a
        # shortest proof, and the one the tie-break picks.
        people = sorted({e.person for e in events} | {e.other for e in events if e.other})
        reasoner = Reasoner(setup_rooms, events, people, sorted(setup_rooms))
        smaller = shortest_chain(reasoner, q, hops - 1)
        if smaller is not None:
            raise ValueError(f"a shorter chain proves the answer: {[sentences[i] for i in smaller]}")
        chains = proving_sets(reasoner, q, hops)
        placements = [c for c in chains if [sentences[i] for i in c] == chain_text]
        if not placements:
            raise ValueError("the chain is not a set of story sentences that proves the answer")
        if [sentences[i] for i in preferred(chains)] != chain_text:
            raise ValueError("the chain is not the one the tie-break picks (latest sentences)")

    def _parse_event(self, s):
        for kind, rx in self.events:
            m = rx.match(s)
            if m:
                g = m.groupdict()
                if g["p"] not in self.people or g.get("q", g["p"]) not in self.people:
                    break
                return Event(kind, g["p"], obj=g.get("o", ""), room=g.get("r", ""),
                             other=g.get("q", ""))
        raise ValueError(f"unparseable sentence: {s!r}")

    def _parse_question(self, s):
        for kind, rx in self.questions:
            m = rx.match(s)
            if m:
                return Query(kind, m.groupdict().get("o") or m["p"])
        raise ValueError(f"unparseable question: {s!r}")


def hop_range(text):
    lo, _, hi = text.partition("-")
    lo, hi = int(lo), int(hi or lo)
    if not 1 <= lo <= hi:
        raise argparse.ArgumentTypeError("expected N or LO-HI with 1 <= LO <= HI")
    return lo, hi


def name_list(text):
    names = [t.strip() for t in text.split(",")]
    if len(set(names)) != len(names) or not all(re.fullmatch(r"[A-Za-z]+", t) for t in names):
        raise argparse.ArgumentTypeError("expected distinct comma-separated words")
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hops", type=hop_range, default=(1, 3), help="N or LO-HI (default 1-3)")
    ap.add_argument("--distractors", type=hop_range, default=(3, 3),
                    help=f"events not in the answer chain: N or LO-HI, drawn evenly per "
                         f"example (at least {MIN_DISTRACTORS}; default 3)")
    ap.add_argument("--people", type=name_list, default=PEOPLE,
                    help=f"comma-separated names (default {','.join(PEOPLE)})")
    ap.add_argument("--rooms", type=name_list, default=ROOMS,
                    help=f"comma-separated rooms (default {','.join(ROOMS)})")
    ap.add_argument("--n", type=int, default=10, help="examples to write")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="output file (default stdout)")
    args = ap.parse_args()
    if args.distractors[0] < MIN_DISTRACTORS:
        ap.error(f"--distractors must be at least {MIN_DISTRACTORS} "
                 "(a decoy, a closing sentence and one more)")

    rng = random.Random(args.seed)
    generator, checker = Generator(rng, args.people, args.rooms), Checker(args.people, args.rooms)
    quota = collections.Counter()  # (hops, kind) -> examples so far
    out = open(args.out, "w") if args.out else sys.stdout
    for k in range(args.n):
        hops = rng.randint(*args.hops)
        kind = min(QUESTION_KINDS, key=lambda kd: quota[(hops, kd)])  # equal quotas per hop count
        quota[(hops, kind)] += 1
        distractors = rng.randint(*args.distractors)
        ex = generator.example(kind, hops, distractors)
        generator.stats["ties"] += ex.ties > 1
        text = ex.text()
        checker.check(text, hops, distractors)
        out.write(text + ("\n" if k + 1 < args.n else ""))
    if args.out:
        out.close()
    stats = ", ".join(f"{k} {v}" for k, v in sorted(generator.stats.items()))
    print(f"examples {args.n}, {stats}", file=sys.stderr)


if __name__ == "__main__":
    main()
