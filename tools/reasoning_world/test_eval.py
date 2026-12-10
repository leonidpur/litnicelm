#!/usr/bin/env python3
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Unit tests of eval.py's scoring on synthetic predictions.

  python3 -m unittest tools/reasoning_world/test_eval.py
"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval as ev  # noqa: E402
import generate as g  # noqa: E402
import make_datasets as md  # noqa: E402


def make_items(n, seed, hops=(1, 3), crosstalk=False, people=g.PEOPLE, rooms=g.ROOMS):
    raw = md.gen_shard(("unit", seed, n, hops, (3, 6), people, rooms, crosstalk))
    return [ev.Item(md.test_record("unit", i, it), people, rooms) for i, it in enumerate(raw)]


def answer_text(chain, final):
    return " " + " ".join(chain + [final])


def reasoner_of(item):
    people = sorted({e.person for e in item.events} | {e.other for e in item.events if e.other})
    return g.Reasoner(item.setup, item.events, people, sorted(item.setup))


class ScoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = make_items(150, 1)

    def test_gold_outputs_score_100(self):
        rows = []
        for it in self.items:
            s = ev.score(it, answer_text(it.rec["gold_chain"], it.rec["gold_final"]))
            rows.append(s | {"kind": it.rec["kind"], "hops": it.rec["hops"]})
        summary = ev.summarize(rows)
        for k in ev.METRICS:
            self.assertEqual(summary[k], 1.0, k)
        self.assertEqual(summary["categories"]["correct_valid"], 1.0)

    def test_valid_non_gold_shortest_chain(self):
        found = 0
        for it in make_items(300, 2, hops=(2, 3)):
            reasoner = reasoner_of(it)
            gold = [it.sentences.index(s) for s in it.rec["gold_chain"]]
            others = [c for c in g.proving_sets(reasoner, it.query, it.rec["hops"])
                      if [it.sentences[i] for i in c] != it.rec["gold_chain"]]
            if not others:
                continue
            chain = [it.sentences[i] for i in others[0]]
            s = ev.score(it, answer_text(chain, it.rec["gold_final"]))
            self.assertTrue(s["answer_correct"] and s["chain_valid"] and s["chain_shortest"], s)
            self.assertFalse(s["chain_exact"])
            self.assertEqual(s["category"], "correct_valid")
            self.assertNotEqual(sorted(others[0]), sorted(gold))
            found += 1
        self.assertGreater(found, 0, "no item with a second shortest chain")

    def test_valid_but_longer_chain_is_not_shortest(self):
        it = next(i for i in self.items if len(i.sentences) > i.rec["hops"])
        reasoner = reasoner_of(it)
        gold = [it.sentences.index(s) for s in it.rec["gold_chain"]]
        extra = next(i for i in range(len(it.sentences)) if i not in gold)
        cited = sorted(gold + [extra])
        if reasoner.derive(cited).answer(it.query) != it.rec["gold_answer"]:
            self.skipTest("adding a sentence changed the proof")
        s = ev.score(it, answer_text([it.sentences[i] for i in cited], it.rec["gold_final"]))
        self.assertTrue(s["chain_valid"])
        self.assertFalse(s["chain_shortest"])

    def test_correct_answer_with_invalid_chain_is_lucky(self):
        checked = 0
        for it in self.items:
            reasoner = reasoner_of(it)
            bad = [i for i in range(len(it.sentences))
                   if reasoner.derive([i]).answer(it.query) != it.rec["gold_answer"]]
            if not bad:
                continue
            s = ev.score(it, answer_text([it.sentences[bad[0]]], it.rec["gold_final"]))
            self.assertTrue(s["answer_correct"])
            self.assertFalse(s["chain_valid"])
            self.assertEqual(s["category"], "lucky")
            checked += 1
        self.assertGreater(checked, 0)

    def test_sentence_not_in_story_is_invalid(self):
        it = self.items[0]
        s = ev.score(it, answer_text(["Lily went to the moon."], it.rec["gold_final"]))
        self.assertFalse(s["chain_valid"])
        self.assertFalse(s["format_ok"])
        self.assertEqual(s["category"], "lucky")

    def test_out_of_order_chain_is_invalid(self):
        it = next(i for i in self.items if i.rec["hops"] >= 2)
        s = ev.score(it, answer_text(list(reversed(it.rec["gold_chain"])), it.rec["gold_final"]))
        self.assertFalse(s["chain_valid"])

    def test_wrong_answer(self):
        it = next(i for i in self.items if i.rec["kind"] == g.WHERE_OBJECT)
        other = next(r for r in g.ROOMS if r != it.rec["gold_answer"])
        final = g.FINALS[g.WHERE_OBJECT].format(o=it.query.entity, r=other)
        s = ev.score(it, answer_text(it.rec["gold_chain"], final))
        self.assertFalse(s["answer_correct"])
        self.assertFalse(s["chain_valid"])  # the gold chain proves the gold room
        self.assertEqual(s["category"], "wrong")
        self.assertTrue(s["format_ok"])

    def test_final_about_another_entity_is_unparseable(self):
        it = next(i for i in self.items if i.rec["kind"] == g.WHERE_OBJECT)
        other = next(o for o in g.OBJECTS if o != it.query.entity)
        final = g.FINALS[g.WHERE_OBJECT].format(o=other, r=it.rec["gold_answer"])
        s = ev.score(it, answer_text(it.rec["gold_chain"], final))
        self.assertIsNone(s["answer"])
        self.assertEqual(s["category"], "unparseable")

    def test_garbage(self):
        for text in ("", " blah blah", " So", " Lily went to the", " éé the the."):
            s = ev.score(self.items[0], text)
            self.assertEqual(s["category"], "unparseable", text)
            self.assertFalse(s["format_ok"] or s["answer_correct"] or s["chain_valid"], text)

    def test_mixed_summary(self):
        it = self.items[0]
        rows = [ev.score(it, answer_text(it.rec["gold_chain"], it.rec["gold_final"])) | {"kind": "k", "hops": 1},
                ev.score(it, " garbage") | {"kind": "k", "hops": 1}]
        s = ev.summarize(rows)
        self.assertEqual(s["answer_correct"], 0.5)
        self.assertEqual(s["categories"], {"correct_valid": 0.5, "lucky": 0.0, "wrong": 0.0,
                                           "unparseable": 0.5})


class CrosstalkTest(unittest.TestCase):
    def test_context_answer_used(self):
        items = make_items(40, 3, crosstalk=True)
        it = next(i for i in items if i.rec["context_answer"] != i.rec["gold_answer"]
                  and (i.rec["context_kind"] == g.WHO_HAS) == (i.rec["kind"] == g.WHO_HAS))
        q = it.query
        final = g.FINALS[q.kind].format(o=q.entity, p=it.rec["context_answer"] if q.kind == g.WHO_HAS
                                        else q.entity, r=it.rec["context_answer"])
        s = ev.score(it, answer_text(it.rec["gold_chain"], final))
        self.assertTrue(s["context_answer_used"])
        self.assertEqual(s["category"], "wrong")
        gold = ev.score(it, answer_text(it.rec["gold_chain"], it.rec["gold_final"]))
        self.assertFalse(gold["context_answer_used"])
        self.assertIsNotNone(it.context["entity"])


class NamesWorldTest(unittest.TestCase):
    def test_gold_in_another_world(self):
        for it in make_items(30, 4, people=md.NEW_PEOPLE, rooms=md.NEW_ROOMS):
            s = ev.score(it, answer_text(it.rec["gold_chain"], it.rec["gold_final"]))
            self.assertEqual(s["category"], "correct_valid")
            self.assertTrue(s["chain_exact"] and s["format_ok"])


def hand_item(story, question, chain, final, answer, kind, hops):
    rec = {"id": "hand", "category": "hand", "hops": hops, "distractors": 3, "kind": kind,
           "prompt": f"{md.SEP}{story}\nQ: {question}\nA:", "gold_chain": chain,
           "gold_final": final, "gold_answer": answer}
    return ev.Item(rec, g.PEOPLE, g.ROOMS)


class AnswerSourceTest(unittest.TestCase):
    """Two hand-made room questions: one answer room named only in the setup,
    one named in the gold chain."""
    SETUP = "The ball is in the park. The key is in the hall. The cup is in the kitchen."

    def setUp(self):
        self.setup_only = hand_item(
            f"{self.SETUP} Tom took the ball. Mia went to the garden. Ben went to the hall. Mia took the cup.",
            "Where is the ball?", ["Tom took the ball."], "So the ball is in the park.", "park",
            g.WHERE_OBJECT, 1)
        self.in_chain = hand_item(
            f"{self.SETUP} Tom took the ball. Tom went to the garden. Ben went to the hall. Mia went to the park.",
            "Where is the ball?", ["Tom took the ball.", "Tom went to the garden."],
            "So the ball is in the garden.", "garden", g.WHERE_OBJECT, 2)

    def test_sources(self):
        self.assertEqual(ev.answer_source(self.setup_only.rec), "setup_only")
        self.assertEqual(ev.answer_source(self.in_chain.rec), "in_chain")

    def test_breakdown(self):
        rows = []
        for it, final in ((self.setup_only, "So the ball is in the park."),   # right
                          (self.in_chain, "So the ball is in the hall.")):     # wrong
            s = ev.score(it, answer_text(it.rec["gold_chain"], final))
            rows.append(s | {"kind": it.rec["kind"], "hops": it.rec["hops"]})
        src = ev.summarize_set(rows)["room_by_answer_source"]
        self.assertEqual(src["setup_only"]["all"]["answer_correct"], 1.0)
        self.assertEqual(src["setup_only"]["1"]["n"], 1)
        self.assertEqual(src["in_chain"]["all"]["answer_correct"], 0.0)
        self.assertEqual(src["in_chain"]["2"]["n"], 1)
        self.assertNotIn("1", src["in_chain"])

    def test_who_has_has_no_source(self):
        it = hand_item(f"{self.SETUP} Tom took the ball. Tom gave the ball to Mia. Ben went to the hall.",
                       "Who has the ball?", ["Tom took the ball.", "Tom gave the ball to Mia."],
                       "So Mia has the ball.", "Mia", g.WHO_HAS, 2)
        self.assertNotIn("answer_source", ev.score(it, answer_text(it.rec["gold_chain"], it.rec["gold_final"])))


class EscapeTest(unittest.TestCase):
    def test_roundtrip(self):
        rnd = random.Random(0)
        for _ in range(200):
            s = "".join(rnd.choice("ab\\\n\t\rn ") for _ in range(rnd.randint(0, 20)))
            self.assertEqual(ev.unescape(ev.escape(s)), s)
            self.assertNotIn("\n", ev.escape(s))


if __name__ == "__main__":
    unittest.main()


class EventChainTest(unittest.TestCase):
    """Event-level chain validity and the lucky split on a hand-made item."""
    SETUP = "The ball is in the park. The key is in the hall. The cup is in the kitchen."

    def setUp(self):
        self.item = hand_item(
            f"{self.SETUP} Tom took the ball. Tom went to the garden. Ben went to the hall. Mia went to the park.",
            "Where is the ball?", ["Tom took the ball.", "Tom went to the garden."],
            "So the ball is in the garden.", "garden", g.WHERE_OBJECT, 2)

    def test_template_paraphrase(self):
        s = ev.score(self.item, answer_text(["Tom found the ball and took it.", "Tom walked to the garden."],
                                            "So the ball is in the garden."))
        self.assertFalse(s["chain_valid"])
        self.assertTrue(s["chain_valid_events"])
        self.assertTrue(s["chain_shortest_events"])
        self.assertEqual((s["category"], s["lucky_kind"]), ("lucky", "paraphrased"))

    def test_gold_is_valid_both_ways(self):
        s = ev.score(self.item, answer_text(self.item.rec["gold_chain"], self.item.rec["gold_final"]))
        self.assertTrue(s["chain_valid"] and s["chain_valid_events"])
        self.assertNotIn("lucky_kind", s)

    def test_invented_event(self):
        s = ev.score(self.item, answer_text(["Mia took the ball.", "Mia went to the garden."],
                                            "So the ball is in the garden."))
        self.assertFalse(s["chain_valid_events"])
        self.assertEqual((s["category"], s["lucky_kind"]), ("lucky", "invented"))

    def test_unsupported(self):
        s = ev.score(self.item, answer_text(["Tom went to the garden."], "So the ball is in the garden."))
        self.assertEqual((s["category"], s["lucky_kind"]), ("lucky", "unsupported"))


class PrefillTest(unittest.TestCase):
    SETUP = EventChainTest.SETUP

    def setUp(self):
        EventChainTest.setUp(self)

    def test_prompts(self):
        self.assertEqual(self.item.rec["prompt"] + ev.prefill_text(self.item, "so"),
                         self.item.rec["prompt"][:-2] + "A: So")
        self.assertTrue((self.item.rec["prompt"] + ev.prefill_text(self.item, "gold_chain")).endswith(
            "A: Tom took the ball. Tom went to the garden. So"))

    def test_score_final(self):
        self.assertTrue(ev.score_final(self.item, " the ball is in the garden. Tom")["answer_correct"])
        self.assertEqual(ev.score_final(self.item, " the ball is in the park.")["category"], "wrong")
        self.assertEqual(ev.score_final(self.item, " Tom went home.")["category"], "unparseable")
        rows = [ev.score_final(self.item, " the ball is in the garden.") | {"kind": "where_object", "hops": 2}]
        self.assertEqual(ev.summarize(rows)["categories"]["correct"], 1.0)


class TemplatePrefillTest(unittest.TestCase):
    SETUP = EventChainTest.SETUP
    STORY = f"{SETUP} Tom took the ball. Tom went to the garden. Ben went to the hall. Mia took the cup."

    def items(self):
        obj = hand_item(self.STORY, "Where is the ball?", ["Tom took the ball.", "Tom went to the garden."],
                        "So the ball is in the garden.", "garden", g.WHERE_OBJECT, 2)
        person = hand_item(self.STORY, "Where is Ben?", ["Ben went to the hall."],
                           "So Ben is in the hall.", "hall", g.WHERE_PERSON, 1)
        who = hand_item(self.STORY, "Who has the cup?", ["Mia took the cup."],
                        "So Mia has the cup.", "Mia", g.WHO_HAS, 1)
        return obj, person, who

    def test_prompts(self):
        obj, person, who = self.items()
        ends = [(it.rec["prompt"] + ev.prefill_text(it, "template")).rsplit("\n", 1)[1] for it in (obj, person, who)]
        self.assertEqual(ends, ["A: So the ball is in the", "A: So Ben is in the", "A: So"])

    def test_first_word(self):
        obj, person, who = self.items()
        self.assertTrue(ev.score_template(obj, " garden. Tom")["answer_correct"])
        self.assertEqual(ev.score_template(obj, " park.")["category"], "wrong")
        self.assertEqual(ev.score_template(obj, " moon.")["category"], "unparseable")
        self.assertTrue(ev.score_template(person, " hall.")["answer_correct"])
        self.assertTrue(ev.score_template(who, " Mia has the cup.")["answer_correct"])
        self.assertEqual(ev.score_template(who, " Tom has")["category"], "wrong")
        self.assertEqual(ev.score_template(who, " the cup")["category"], "unparseable")

    def test_chance(self):
        obj, _, who = self.items()
        # rooms named: park, hall, kitchen, garden; people named: Tom, Ben, Mia
        self.assertAlmostEqual(ev.score_template(obj, " park")["chance"], 1 / 4)
        self.assertAlmostEqual(ev.score_template(who, " Tom")["chance"], 1 / 3)
        rows = [ev.score_template(obj, " garden") | {"kind": "where_object", "hops": 2}]
        self.assertEqual(ev.summarize(rows)["chance"], 0.25)
