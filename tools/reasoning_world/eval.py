#!/usr/bin/env python3
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Evaluate a litnicelm checkpoint on reasoning-world test sets.

Runs every prompt through `litnicelm infer_batch` (one model load, greedy,
stop at the first newline) and scores each output:

  answer_correct  the final sentence answers the question with gold_answer
  chain_exact     the quoted sentences equal gold_chain
  chain_valid     the quoted sentences all occur in the story, in order, and
                  prove the model's answer under the Reasoner's rules
  chain_shortest  chain_valid with as many sentences as the shortest proof
  format_ok       "<story sentences> So <final>." with every part parseable
  chain_valid_events, chain_shortest_events
                  the same, matching the parsed events of the quoted
                  sentences to the story's events (a template paraphrase of
                  a story sentence counts as that sentence)

Each item falls in one category: correct_valid, lucky (correct answer,
invalid chain), wrong, unparseable (no final answer to the question). A lucky
item's lucky_kind is paraphrased (valid by events), invented (a quoted
sentence is not an event of the story) or unsupported (all are story events,
but they do not prove the answer).

--prefill so (alias --no_chain) ends each prompt with "A: So", so the model
answers without a chain; --prefill gold_chain ends it with "A: <gold chain>
So". Both score the final answer only. --prefill template ends it with the
final sentence up to the answer ("A: So the <object> is in the", "A: So <person>
is in the", or "A: So" for who_has) and scores only the first generated word. --rescore DIR scores the prompts.txt and
outputs.txt of an earlier normal run with the current scorer, without running
the model. results.json records the mode and the scorer's git commit.
results.json holds the summary per test set (overall, per hop count, per
kind; crosstalk: answers equal to the context's) next to the shortcut
baselines on the same items; predictions.jsonl holds every item.

  tools/reasoning_world/eval.py --config conf/local/reasoning/<run>.yaml \\
      --tests /mnt/ext_ssd/litnicelm/reasoning/data/test_in.jsonl --out <dir>
"""

import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate as g  # noqa: E402
import make_datasets as md  # noqa: E402

REPO = md.REPO
CATEGORIES = ("correct_valid", "lucky", "wrong", "unparseable")
LUCKY_KINDS = ("paraphrased", "invented", "unsupported")
PREFILL_CATEGORIES = ("correct", "wrong", "unparseable")
PREFILLS = {"so": "So", "gold_chain": None, "template": None}  # see prefill_text
PREFILL_MAX_NEW = {"so": 24, "gold_chain": 24, "template": 4}
SHOWN_BASELINES = {  # printed next to the model; all are in results.json
    "room": ["chance: random room in story", "last room mentioned", "first room mentioned",
             "most frequent room", "room in sentence 4 from the end",
             "object's starting room (where_object)"],
    "person": ["chance: random person in story", "last person mentioned (who_has)"],
}


# ---- one item ---------------------------------------------------------------

class Item:
    """A test record, with its story parsed in its world."""

    def __init__(self, rec, people, rooms):
        self.rec, self.people, self.rooms = rec, people, rooms
        body = rec["prompt"].rsplit(md.SEP, 1)[1]
        self.story, q_line, _ = body.split("\n")
        self.question = q_line[3:]
        self.checker = g.Checker(people, rooms)
        text = f"{self.story}\nQ: {self.question}\nA: " + " ".join(rec["gold_chain"] + [rec["gold_final"]])
        self.setup, self.sentences, self.events, self.query, _, _ = self.checker.parse(text)
        self.context = None
        if "context_kind" in rec:  # crosstalk: the example before this one
            ctx_q = rec["prompt"].split(md.SEP)[1].split("\n")[1][3:]
            self.context = {"kind": rec["context_kind"], "gold_answer": rec["context_answer"],
                            "entity": self.checker._parse_question(ctx_q).entity}

    def gold_text(self):
        """The full example, as make_datasets' baselines expect it."""
        extra = {"context": self.context} if self.context else {}
        return extra | {"text": f"{self.story}\nQ: {self.question}\nA: "
                        + " ".join(self.rec["gold_chain"] + [self.rec["gold_final"]]),
                "story": self.story, "hops": self.rec["hops"], "gold_answer": self.rec["gold_answer"],
                "kind": self.rec["kind"], "entity": self.query.entity}


def final_regex(kind):
    return g.Checker._regex(g.FINALS[kind])


def split_sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def placements(chain, sentences):
    """Every way to match the chain to story sentences in order (index lists)."""
    out = []

    def walk(k, start, acc):
        if len(out) > 64:
            return
        if k == len(chain):
            out.append(list(acc))
            return
        for i in range(start, len(sentences)):
            if sentences[i] == chain[k]:
                walk(k + 1, i + 1, acc + [i])

    walk(0, 0, [])
    return out


def answer_source(rec):
    """For a room question: "in_chain" if the answer room is named in a gold
    chain sentence (the model can copy it from what it quotes), else
    "setup_only" (it is named only in the setup)."""
    room = re.compile(r"\bthe " + re.escape(rec["gold_answer"]) + r"\b")
    return "in_chain" if any(room.search(s) for s in rec["gold_chain"]) else "setup_only"


def score(item, generated):
    """Scores of one generated continuation (the text after "A:")."""
    rec, q = item.rec, item.query
    sents = split_sentences(generated)
    chain, final = (sents[:-1], sents[-1]) if sents else ([], "")
    answer, m = final_answer(item, final)
    events_ok = True
    for s in chain:
        try:
            e = item.checker._parse_event(s)
        except ValueError:
            events_ok = False
            continue
        if (e.room and e.room not in item.rooms) or (e.obj and e.obj not in g.OBJECTS):
            events_ok = False
    known = item.people if q.kind == g.WHO_HAS else item.rooms
    final_ok = bool(m) and (m.group("p") if q.kind == g.WHO_HAS else m.group("r")) in known
    format_ok = final_ok and events_ok and generated.strip().endswith(".")

    chain_events = chain_as_events(item, chain)
    valid = proves(item, placements(chain, item.sentences), answer)
    valid_events = chain_events is not None and proves(item, placements(chain_events, item.events), answer)
    correct = answer is not None and answer == rec["gold_answer"]
    if answer is None:
        category = "unparseable"
    elif correct:
        category = "correct_valid" if valid else "lucky"
    else:
        category = "wrong"
    out = {"answer": answer, "chain": chain, "final": final,
           "answer_correct": correct, "chain_exact": chain == rec["gold_chain"],
           "chain_valid": valid, "chain_shortest": valid and len(chain) == rec["hops"],
           "chain_valid_events": valid_events,
           "chain_shortest_events": valid_events and len(chain) == rec["hops"],
           "format_ok": format_ok, "category": category}
    if category == "lucky":
        if valid_events:
            out["lucky_kind"] = "paraphrased"
        elif chain_events is None or any(e not in item.events for e in chain_events):
            out["lucky_kind"] = "invented"
        else:
            out["lucky_kind"] = "unsupported"
    return out | extras(item, answer)


def chain_as_events(item, chain):
    """The quoted sentences as events, or None if one does not parse."""
    try:
        return [item.checker._parse_event(s) for s in chain]
    except ValueError:
        return None


def proves(item, cited_sets, answer):
    """Does any placement of the chain prove `answer` under the Reasoner's rules?"""
    if answer is None:
        return False
    cited_sets = [c for c in cited_sets if c]
    if not cited_sets:
        return False
    reasoner = g.Reasoner(item.setup, item.events,
                          sorted({e.person for e in item.events} | {e.other for e in item.events if e.other}),
                          sorted(item.setup))
    return any(reasoner.derive(cited).answer(item.query) == answer for cited in cited_sets)


def final_answer(item, final):
    """The answer a final sentence gives to the item's question, or None."""
    q = item.query
    m = final_regex(q.kind).match(final)
    if not m:
        return None, m
    about = m.group("p") if q.kind == g.WHERE_PERSON else m.group("o")
    if about != q.entity:
        return None, m
    return (m.group("p") if q.kind == g.WHO_HAS else m.group("r")), m


def prefill_text(item, mode):
    """What follows "A:" in the prompt for a prefill mode."""
    if mode == "gold_chain":
        return " " + " ".join(item.rec["gold_chain"] + ["So"])
    if mode == "template":
        q = item.query
        if q.kind == g.WHERE_OBJECT:
            return f" So the {q.entity} is in the"
        if q.kind == g.WHERE_PERSON:
            return f" So {q.entity} is in the"
        return " So"
    return " " + PREFILLS[mode]


def score_template(item, generated):
    """Scores of a --prefill template continuation: its first word is the
    answer (a room of the world, or a person for who_has). `chance` is
    1 / the distinct candidates named in the story."""
    q = item.query
    m = re.match(r"\s*([A-Za-z]+)", generated)
    word = m.group(1) if m else ""
    candidates = item.people if q.kind == g.WHO_HAS else item.rooms
    answer = word if word in candidates else None
    correct = answer is not None and answer == item.rec["gold_answer"]
    category = "unparseable" if answer is None else ("correct" if correct else "wrong")
    rx = r"\b(" + "|".join(candidates) + r")\b" if q.kind == g.WHO_HAS \
        else r"\bthe (" + "|".join(candidates) + r")\b"
    named = set(re.findall(rx, item.story))
    return {"answer": answer, "final": word, "answer_correct": correct, "category": category,
            "chance": 1 / len(named) if named else None} | extras(item, answer)


def score_final(item, generated):
    """Scores of a prefilled continuation: the final answer only. The
    continuation follows "So"; its first sentence is the final."""
    sents = split_sentences("So" + generated)
    final = sents[0] if sents else ""
    answer, _ = final_answer(item, final)
    correct = answer is not None and answer == item.rec["gold_answer"]
    category = "unparseable" if answer is None else ("correct" if correct else "wrong")
    return {"answer": answer, "final": final, "answer_correct": correct,
            "category": category} | extras(item, answer)


def extras(item, answer):
    rec, q = item.rec, item.query
    out = {}
    if q.kind != g.WHO_HAS:
        out["answer_source"] = answer_source(rec)
    if "context_answer" in rec:
        out["context_answer_used"] = answer is not None and answer == rec["context_answer"] \
            and answer != rec["gold_answer"]
    return out


# ---- summaries --------------------------------------------------------------

METRICS = ("answer_correct", "chain_exact", "chain_valid", "chain_shortest",
           "chain_valid_events", "chain_shortest_events", "format_ok")


def summarize(rows):
    """Fractions over rows; a prefilled run has only answer_correct."""
    n = len(rows)
    s = {"n": n}
    full = not rows or "chain_valid" in rows[0]
    for k in METRICS if full else ("answer_correct",):
        s[k] = round(sum(r[k] for r in rows) / n, 4) if n else None
    c = collections.Counter(r["category"] for r in rows)
    s["categories"] = {k: round(c[k] / n, 4) if n else None
                       for k in (CATEGORIES if full else PREFILL_CATEGORIES)}
    if rows and rows[0].get("chance") is not None:
        s["chance"] = round(sum(r["chance"] for r in rows) / n, 4)
    if full:
        lk = collections.Counter(r.get("lucky_kind") for r in rows)
        s["lucky_kinds"] = {k: round(lk[k] / n, 4) if n else None for k in LUCKY_KINDS}
    if rows and "context_answer_used" in rows[0]:
        s["context_answer_used"] = round(sum(r["context_answer_used"] for r in rows) / n, 4)
    return s


def summarize_set(rows):
    by = lambda key: {str(v): summarize([r for r in rows if r[key] == v])
                      for v in sorted({r[key] for r in rows})}
    rooms = [r for r in rows if r["kind"] != g.WHO_HAS]
    persons = [r for r in rows if r["kind"] == g.WHO_HAS]
    return {"overall": summarize(rows), "by_hops": by("hops"), "by_kind": by("kind"),
            "room_questions_by_hops": {str(h): summarize([r for r in rooms if r["hops"] == h])
                                       for h in sorted({r["hops"] for r in rooms})},
            "who_has_by_hops": {str(h): summarize([r for r in persons if r["hops"] == h])
                                for h in sorted({r["hops"] for r in persons})},
            "room_by_answer_source": {
                src: {"all": summarize(sel), **{str(h): summarize([r for r in sel if r["hops"] == h])
                                               for h in sorted({r["hops"] for r in sel})}}
                for src in ("in_chain", "setup_only")
                for sel in [[r for r in rooms if r["answer_source"] == src]] if sel}}


def table(name, summary, base):
    """Model accuracy next to the shortcuts, per hop count (percent)."""
    pct = lambda v: "-" if v is None else f"{100 * v:.0f}"
    heads = ["hops", "n", "model", "chain valid", "model (room q)"] + \
        [h.split(" (")[0] for h in SHOWN_BASELINES["room"]] + ["model (who_has)"] + \
        [h.split(" (")[0] for h in SHOWN_BASELINES["person"]]
    lines = [f"\n{name}", "| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for grp in sorted(summary["by_hops"], key=int) + ["all"]:
        s = summary["overall"] if grp == "all" else summary["by_hops"][grp]
        rq = summary["room_questions_by_hops"].get(grp) if grp != "all" else None
        pq = summary["who_has_by_hops"].get(grp) if grp != "all" else None
        if grp == "all":
            rows_r = [v for v in summary["room_questions_by_hops"].values()]
            rows_p = [v for v in summary["who_has_by_hops"].values()]
            rq = {"answer_correct": sum(v["answer_correct"] * v["n"] for v in rows_r) / max(1, sum(v["n"] for v in rows_r))} if rows_r else None
            pq = {"answer_correct": sum(v["answer_correct"] * v["n"] for v in rows_p) / max(1, sum(v["n"] for v in rows_p))} if rows_p else None
        b = base.get("all" if grp == "all" else f"h{grp}", {})
        cells = [grp, str(s["n"]), pct(s["answer_correct"]), pct(s.get("chain_valid")),
                 pct(rq["answer_correct"]) if rq else "-"]
        cells += [pct(b[h]["accuracy"]) if h in b else "-" for h in SHOWN_BASELINES["room"]]
        cells += [pct(pq["answer_correct"]) if pq else "-"]
        cells += [pct(b[h]["accuracy"]) if h in b else "-" for h in SHOWN_BASELINES["person"]]
        lines.append("| " + " | ".join(cells) + " |")
    src = summary["room_by_answer_source"]
    if src:
        hops = sorted({h for v in src.values() for h in v if h != "all"}, key=int) + ["all"]
        lines.append("room questions by answer source (accuracy % / n): "
                     + "; ".join(f"{name}: " + ", ".join(
                         f"h{h} {pct(v[h]['answer_correct'])}/{v[h]['n']}" if h != "all"
                         else f"all {pct(v[h]['answer_correct'])}/{v[h]['n']}"
                         for h in hops if h in v) for name, v in src.items()))
    o = summary["overall"]
    lines.append("categories: " + ", ".join(f"{k} {pct(v)}%" for k, v in o["categories"].items())
                 + ("" if "chain_valid" not in o else
                    " (lucky: " + ", ".join(f"{k} {pct(v)}%" for k, v in o["lucky_kinds"].items()) + ")"
                    + f"; chain exact {pct(o['chain_exact'])}%, shortest {pct(o['chain_shortest'])}%,"
                    f" valid by events {pct(o['chain_valid_events'])}%,"
                    f" shortest by events {pct(o['chain_shortest_events'])}%,"
                    f" format ok {pct(o['format_ok'])}%")
                 + (f"; answered with the context's answer {pct(o['context_answer_used'])}%"
                    if "context_answer_used" in o else ""))
    return "\n".join(lines)


# ---- inference --------------------------------------------------------------

def escape(s):
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")


def unescape(s):
    return re.sub(r"\\(.)", lambda m: {"n": "\n", "r": "\r", "t": "\t", "\\": "\\"}.get(
        m.group(1), "\\" + m.group(1)), s)


def config_for(config, checkpoint, tmp):
    """The config, or a copy whose best checkpoint is `checkpoint`."""
    if not checkpoint:
        return config
    text = open(config, encoding="utf-8").read()
    # checkpoint.best: the "  best:" line inside the checkpoint: section.
    text, k = re.subn(r'(?m)^(checkpoint:\n(?:[ \t]+.*\n|\n)*?  best: ).*$',
                      lambda m: f'{m.group(1)}"{checkpoint}"', text)
    if k != 1:
        raise SystemExit(f"{config}: expected one checkpoint.best line")
    path = os.path.join(tmp, "eval_config.yaml")
    open(path, "w", encoding="utf-8").write(text)
    return path


def run_batch(litnicelm, config, prompts, max_new, out_dir):
    pf, of = os.path.join(out_dir, "prompts.txt"), os.path.join(out_dir, "outputs.txt")
    with open(pf, "w", encoding="utf-8", newline="") as f:
        f.writelines(escape(p) + "\n" for p in prompts)
    t0 = time.time()
    r = subprocess.run([litnicelm, "infer_batch", "--config", config, "--prompts_file", pf,
                        "--out", of, "--stop", "\\n", "--max_new", str(max_new), "--temp", "0"],
                       cwd=REPO, capture_output=True, text=True)
    wall = time.time() - t0
    open(os.path.join(out_dir, "infer_batch.log"), "w").write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit(f"infer_batch failed (see {out_dir}/infer_batch.log):\n{(r.stdout + r.stderr)[-2000:]}")
    outs = [unescape(line.rstrip("\n")) for line in open(of, encoding="utf-8")]
    if len(outs) != len(prompts):
        raise SystemExit(f"infer_batch wrote {len(outs)} outputs for {len(prompts)} prompts")
    m = re.search(r"Batch inference complete: (.*)", r.stdout + r.stderr)
    engine = dict(kv.split("=") for kv in m.group(1).split()) if m else {}
    return outs, {"wall_seconds_incl_load": round(wall, 2), **engine}


# ---- main -------------------------------------------------------------------

def world_of(test_path, name):
    """People and rooms of a test set, from the manifest next to it."""
    man = json.load(open(os.path.join(os.path.dirname(test_path), "manifest.json")))
    spec = man["sets"][name]["spec"]
    return spec["people"], spec["rooms"]


def scorer_commit():
    """The git commit of the scorer, with "-dirty" if eval.py differs from it."""
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = git("status", "--porcelain", "--", os.path.relpath(os.path.abspath(__file__), REPO))
    return git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")


def read_run(run_dir, prompts):
    """Outputs of an earlier run, checked against the prompts it was given."""
    given = [unescape(l.rstrip("\n")) for l in open(os.path.join(run_dir, "prompts.txt"), encoding="utf-8")]
    if given != prompts:
        raise SystemExit(f"{run_dir}/prompts.txt does not match the test items (mode or --limit differ?)")
    outs = [unescape(l.rstrip("\n")) for l in open(os.path.join(run_dir, "outputs.txt"), encoding="utf-8")]
    if len(outs) != len(prompts):
        raise SystemExit(f"{run_dir}/outputs.txt has {len(outs)} lines for {len(prompts)} prompts")
    old = os.path.join(run_dir, "results.json")
    throughput = json.load(open(old)).get("throughput", {}) if os.path.exists(old) else {}
    return outs, throughput


def evaluate(items_by_set, outputs, mode="normal"):
    """Score outputs (same order as the items) -> (predictions, summaries)."""
    preds, k = {}, 0
    for name, items in items_by_set.items():
        rows = []
        for it in items:
            r = it.rec
            s = {"normal": score, "template": score_template}.get(mode, score_final)(it, outputs[k])
            k += 1
            rows.append({"id": r["id"], "category_set": name, "hops": r["hops"], "kind": r["kind"],
                         "distractors": r["distractors"], "gold_answer": r["gold_answer"],
                         "gold_chain": r["gold_chain"], "generated": outputs[k - 1], **s})
        preds[name] = rows
    return preds, {name: summarize_set(rows) for name, rows in preds.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the model's litnicelm config")
    ap.add_argument("--checkpoint", help="checkpoint to evaluate (default: the config's best)")
    ap.add_argument("--tests", nargs="+", required=True, help="test JSONL files")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--limit", type=int, default=0, help="first N items of each file (0: all)")
    ap.add_argument("--max_new", type=int, help=f"default: 120, or with --prefill {PREFILL_MAX_NEW}")
    ap.add_argument("--litnicelm", default="./build/litnicelm")
    ap.add_argument("--prefill", choices=sorted(PREFILLS),
                    help='end the prompt with "A: So" (so), "A: <gold chain> So" (gold_chain) or the '
                         "final sentence up to the answer (template); score the final answer only")
    ap.add_argument("--no_chain", dest="prefill", action="store_const", const="so",
                    help="alias for --prefill so")
    ap.add_argument("--rescore", metavar="DIR",
                    help="score DIR's prompts.txt/outputs.txt (an earlier normal run) instead of running the model")
    args = ap.parse_args()
    if args.rescore and args.prefill:
        ap.error("--rescore re-scores a normal run; it does not take --prefill")
    mode = args.prefill or "normal"
    max_new = args.max_new or (PREFILL_MAX_NEW[args.prefill] if args.prefill else 120)
    os.makedirs(args.out, exist_ok=True)

    items_by_set = {}
    for path in args.tests:
        name = os.path.basename(path).rsplit(".", 1)[0]
        people, rooms = world_of(path, name)
        recs = [json.loads(line) for line in open(path, encoding="utf-8")]
        items_by_set[name] = [Item(r, people, rooms) for r in recs[:args.limit or None]]
    prompts = [it.rec["prompt"] + (prefill_text(it, mode) if args.prefill else "")
               for items in items_by_set.values() for it in items]

    if args.rescore:
        outputs, throughput = read_run(args.rescore, prompts)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            config = config_for(args.config, args.checkpoint, tmp)
            outputs, throughput = run_batch(args.litnicelm, config, prompts, max_new, args.out)
    preds, summaries = evaluate(items_by_set, outputs, mode)

    results = {"config": args.config, "checkpoint": args.checkpoint, "mode": mode,
               "max_new": None if args.rescore else max_new, "rescored_from": args.rescore,
               "scorer_commit": scorer_commit(), "throughput": throughput, "sets": {}}
    report = [f"throughput: {throughput}"]
    for name, items in items_by_set.items():
        base = md.baselines([it.gold_text() for it in items], items[0].people, items[0].rooms)
        results["sets"][name] = {"summary": summaries[name], "baselines": base}
        report.append(table(f"{name} (accuracy %, shortcuts on the same items)", summaries[name], base))
    with open(os.path.join(args.out, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for rows in preds.values():
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    json.dump(results, open(os.path.join(args.out, "results.json"), "w"), indent=1)
    print("\n".join(report))


if __name__ == "__main__":
    main()
