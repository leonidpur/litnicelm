#!/usr/bin/env python3
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Build the reasoning-world datasets reproducibly.

Writes under ${LITNICELM_WORK_ROOT}/reasoning/data/ (or --out):
  reasoning_train.txt / .bin   200k examples, hops 1-3, distractors 3-6
  mixed_train.txt / .bin       the same examples plus TinyStories stories
                               (~15% of tokens), shuffled at story level
  test_in, test_deep, test_names, test_noise, test_crosstalk  (.jsonl)
  baselines.json               shortcut baselines per test set and hop count
  manifest.json                parameters, counts, token statistics, sha256
                               of every file

Examples are separated exactly like the TinyStories corpus tsfull was trained
on: "\\n<|endoftext|>\\n" (checked against the corpus bytes). Training files
also start and end with it, so every example is enclosed. Every example passes
generate.py's self-check. Test stories never repeat a training story or an
earlier test story (overlaps are dropped and replaced).

Tokenization uses tsfull's tokenizer through `litnicelm encode`, with configs
derived from tsfull's config (only the input and output paths change),
written to conf/local/reasoning/.

  export LITNICELM_WORK_ROOT=/mnt/ext_ssd/litnicelm
  tools/reasoning_world/make_datasets.py
"""

import argparse
import collections
import hashlib
import json
import mmap
import multiprocessing
import os
import random
import re
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate as g  # noqa: E402

SEP = "\n<|endoftext|>\n"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TSFULL_CONFIG = "conf/local/tinystories/tsfull_spm4096_seq512_l8_d512_b16x4_rope_val_cosine_e1_16mix_max_fused.yaml"
TS_TEXT = "${LITNICELM_WORK_ROOT}/tinystories/TinyStoriesV2-GPT4-train.txt"
TS_BIN = "${LITNICELM_WORK_ROOT}/tinystories/tinystories-v2-train-full-spm4096_tokenized_dataset.bin"
SPM_VOCAB = "${LITNICELM_WORK_ROOT}/tinystories/tinystories-v2-spm4096/spm.vocab"
BIN_HEADER = 12          # magic, version, vocab size (uint32 each)
SEQ_LEN = 512            # tsfull's training window
TS_TOKEN_SHARE = 0.15    # TinyStories share of mixed_train tokens
SHARD = 500              # examples per generation shard (fixed: part of the seeds)
TEST_SHARD = 100

NEW_PEOPLE = ["Max", "Leo", "Ella", "Jack", "Emma", "Lucy"]  # single SPM pieces after a space
NEW_ROOMS = g.ROOMS + ["attic"]

# name, hops, distractors, count, people, rooms
TRAIN = ("reasoning_train", (1, 3), (3, 6), 200_000, g.PEOPLE, g.ROOMS)
TESTS = [
    ("test_in", (1, 3), (3, 6), 3000, g.PEOPLE, g.ROOMS),
    ("test_deep", (4, 6), (3, 6), 3000, g.PEOPLE, g.ROOMS),
    ("test_names", (1, 3), (3, 6), 1500, NEW_PEOPLE, NEW_ROOMS),
    ("test_noise", (1, 3), (7, 9), 1500, g.PEOPLE, g.ROOMS),
    ("test_crosstalk", (1, 3), (3, 6), 1000, g.PEOPLE, g.ROOMS),
]
CROSSTALK_MIN_SHARED_PEOPLE = 2


def expand(path):
    return os.path.expandvars(path)


# ---- generation -------------------------------------------------------------

def answer_of(kind, final):
    return final.split()[1] if kind == g.WHO_HAS else final.rstrip(".").split()[-1]


def names_in(text, people):
    return set(re.findall(r"\b(" + "|".join(people) + r")\b", text))


def make_item(gen, chk, rng, kind, hops_range, dist_range, people):
    hops, dist = rng.randint(*hops_range), rng.randint(*dist_range)
    ex = gen.example(kind, hops, dist)
    text = ex.text()
    chk.check(text, hops, dist)
    story = text.split("\n")[0]
    return {"text": text.rstrip("\n"), "story": story, "question": ex.question,
            "hops": hops, "distractors": dist, "kind": kind,
            "entity": ex.query.entity, "gold_chain": [ex.event_sentences[i] for i in ex.chain],
            "gold_final": ex.final, "gold_answer": answer_of(kind, ex.final),
            "people": sorted(names_in(story, people))}


def gen_shard(job):
    """One shard: `n` examples with equal kind quotas per hop count. Seeded
    by set name and shard index only, so results do not depend on --jobs."""
    name, shard, n, hops_range, dist_range, people, rooms, crosstalk = job
    rng = random.Random(f"{name}/{shard}")
    gen, chk = g.Generator(rng, people, rooms), g.Checker(people, rooms)
    quota, out = collections.Counter(), []
    for _ in range(n):
        # Draw hops first so kinds balance per hop count, as in generate.py.
        hops = rng.randint(*hops_range)
        kind = min(g.QUESTION_KINDS, key=lambda kd: quota[(hops, kd)])
        quota[(hops, kind)] += 1
        item = make_item(gen, chk, rng, kind, (hops, hops), dist_range, people)
        if crosstalk:
            # One complete unrelated example before it, about the same people
            # and mentioning the asked entity.
            tries = 0
            while True:
                tries += 1
                ctx = make_item(gen, chk, rng, rng.choice(g.QUESTION_KINDS),
                                hops_range, dist_range, people)
                if len(set(ctx["people"]) & set(item["people"])) >= CROSSTALK_MIN_SHARED_PEOPLE \
                        and re.search(r"\b" + item["entity"] + r"\b", ctx["story"]):
                    break
            item["context"] = ctx
            item["context_tries"] = tries
        out.append(item)
    return out


def generate_set(pool, spec, shard_size, exclude=None, crosstalk=False):
    """Generate a set in shard order. With `exclude` (a test set), drop items
    whose story is in it or repeats within the set, and keep generating
    shards until full."""
    name, hops, dists, n, people, rooms = spec
    items, seen, dropped, shard = [], set(), collections.Counter(), 0
    while len(items) < n:
        batch = max(1, min(64, -(-(n - len(items)) // shard_size)))
        jobs = [(name, shard + i, shard_size, hops, dists, people, rooms, crosstalk)
                for i in range(batch)]
        shard += batch
        for part in pool.map(gen_shard, jobs):
            for it in part:
                if len(items) == n:
                    break
                if exclude is not None and it["story"] in exclude:
                    dropped["overlap with earlier sets"] += 1
                elif exclude is not None and it["story"] in seen:
                    dropped["repeat within the set"] += 1
                else:
                    seen.add(it["story"])
                    items.append(it)
    return items, dropped, shard


# ---- files and tokens -------------------------------------------------------

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def write_text(path, segments):
    """Every segment enclosed by separators, as in the TinyStories corpus."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(SEP)
        for s in segments:
            f.write(s)
            f.write(SEP)


def check_corpus_separator():
    """The TinyStories training file separates stories with exactly SEP."""
    marker, sep = b"<|endoftext|>", SEP.encode()
    n_marker = n_sep = 0
    tail = b""
    with open(expand(TS_TEXT), "rb") as f:
        for block in iter(lambda: f.read(1 << 26), b""):
            buf = tail + block
            n_marker += buf.count(marker) - tail.count(marker)
            n_sep += buf.count(sep) - tail.count(sep)
            tail = buf[-(len(sep) - 1):]
    if n_marker != n_sep:
        raise SystemExit(f"TinyStories: {n_marker} markers but {n_sep} exact separators")
    return {"markers": n_marker, "exact_separators": n_sep}


def vocab():
    return [line.split("\t")[0] for line in open(expand(SPM_VOCAB), encoding="utf-8")]


def encode_config(base_config, text_path, bin_path, config_path):
    """tsfull's config with only the tokenization input and output changed."""
    text = open(os.path.join(REPO, base_config), encoding="utf-8").read()
    work = os.environ["LITNICELM_WORK_ROOT"].rstrip("/")
    for key, value in (("input_corpus", text_path), ("output_binary", bin_path)):
        value = value.replace(work, "${LITNICELM_WORK_ROOT}", 1)
        text, k = re.subn(rf'(?m)^(  {key}: ).*$', lambda m: f'{m.group(1)}"{value}"', text)
        if k != 1:
            raise SystemExit(f"{base_config}: expected one '{key}' line, found {k}")
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(f"# Written by tools/reasoning_world/make_datasets.py from {base_config}:\n"
                f"# tokenization input and output only. Encode with:\n"
                f"#   ./build/litnicelm encode --config <this file>\n" + text)


def encode(base_config, text_path, bin_path, config_path, litnicelm):
    encode_config(base_config, text_path, bin_path, config_path)
    r = subprocess.run([litnicelm, "encode", "--config", config_path], cwd=REPO,
                       capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(bin_path):
        raise SystemExit(f"litnicelm encode failed for {text_path}:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")


def token_ids(path):
    with open(path, "rb") as f:
        data = f.read()
    return struct.unpack(f"<{(len(data) - BIN_HEADER) // 4}i", data[BIN_HEADER:])


def endoftext_positions(path, eot):
    """Token positions of the 'endoftext' piece, scanning the raw bytes."""
    pat, out = struct.pack("<i", eot), []
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        pos = m.find(pat, BIN_HEADER)
        while pos != -1:
            if (pos - BIN_HEADER) % 4 == 0:
                out.append((pos - BIN_HEADER) // 4)
            pos = m.find(pat, pos + 1)
        n_tokens = (len(m) - BIN_HEADER) // 4
    return out, n_tokens


def segment_tokens(bin_path, eot, expected):
    """Tokens per enclosed segment: from one separator's 'endoftext' to the
    next, i.e. the segment plus one 5-piece separator."""
    pos, n_tokens = endoftext_positions(bin_path, eot)
    if len(pos) != expected + 1:
        raise SystemExit(f"{bin_path}: {len(pos)} separators, expected {expected + 1}")
    return [b - a for a, b in zip(pos, pos[1:])], n_tokens


def summary(values):
    v = sorted(values)
    pick = lambda q: v[min(len(v) - 1, int(q * len(v)))]
    return {"n": len(v), "min": v[0], "median": pick(0.5), "p99": pick(0.99), "max": v[-1],
            "mean": round(sum(v) / len(v), 1)}


def validation_split(n_tokens, fraction=0.01, chunk=8192, seq=SEQ_LEN, stride=SEQ_LEN):
    """Mirror of DatasetSplit::from_config and TextDataset::build_blocks_
    (src/model/dataset_split.cpp, dataset.cpp) for tsfull's split settings."""
    group, need = round(1 / fraction), seq + 1
    ranges = [(i * chunk, min(i * chunk + chunk, n_tokens))
              for i in range(group - 1, -(-n_tokens // chunk), group)]
    val_windows = sum(len(range(b, e - need + 1, seq)) for b, e in ranges)
    train_windows = 0
    for start in range(0, n_tokens - need + 1, stride):
        if not any(start < e and b < start + need for b, e in ranges):
            train_windows += 1
    return {"validation_fraction": fraction, "validation_chunk_tokens": chunk,
            "held_out_tokens": sum(e - b for b, e in ranges),
            "held_out_share": round(sum(e - b for b, e in ranges) / n_tokens, 5),
            "validation_windows": val_windows, "train_windows": train_windows,
            "all_windows": len(range(0, n_tokens - need + 1, stride))}


# ---- TinyStories ------------------------------------------------------------

def tinystories_sample(target_tokens, eot, seed):
    """Random whole stories from the TinyStories train file until their tokens
    (counted in tsfull's tokenized file) reach the target."""
    stories = open(expand(TS_TEXT), "rb").read().split(SEP.encode())
    pos, _ = endoftext_positions(expand(TS_BIN), eot)
    if len(pos) != len(stories) - 1:
        raise SystemExit("TinyStories text and tokenized file disagree on story count")
    # stories[k] (1 <= k < last) lies between separators k-1 and k; the first
    # has no separator before it and the last is cut off, so neither is used.
    order = list(range(1, len(stories) - 1))
    random.Random(seed).shuffle(order)
    picked, total = [], 0
    for k in order:
        if not stories[k].strip():
            continue
        picked.append(stories[k].decode("utf-8"))
        total += pos[k] - pos[k - 1] - 5
        if total >= target_tokens:
            break
    return picked, total


# ---- shortcut baselines -----------------------------------------------------

def entity_filter(setup, events, q, rooms):
    """Replay only sentences about the asked entity, or anyone who ever held
    the asked object; the answer if that alone decides it, else None."""
    if q.kind == g.WHERE_PERSON:
        names, obj = {q.entity}, None
    else:
        obj, names = q.entity, set()
        story = g.Story(random.Random(0), rooms, setup)
        for e in events:
            story.add(e)
            if story.state.obj_holder.get(obj):
                names.add(story.state.obj_holder[obj])
    kept = [e for e in events if (obj and e.obj == obj) or e.person in names or e.other in names]
    answers = set()
    for w in g.possible_worlds(setup, kept, rooms):
        try:
            answers.add(w.answer(q))
        except KeyError:
            answers.add(None)
    return answers.pop() if len(answers) == 1 else None


def baselines(items, people, rooms):
    """Step 1e's heuristics on each item's own story, per hop count. A guess
    that has nothing to go on counts as chance (1 / candidates)."""
    chk = g.Checker(people, rooms)
    room_rx = re.compile(r"\bthe (" + "|".join(rooms) + r")\b")
    person_rx = re.compile(r"\b(" + "|".join(people) + r")\b")
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for it in items:
        setup, sents, events, q, _, _ = chk.parse(it["text"])
        story, ans, n = it["story"], it["gold_answer"], len(events)
        rows = [acc["all"], acc[f"h{it['hops']}"]]
        hit = {}
        if q.kind == g.WHO_HAS:
            ps = person_rx.findall(story)
            chance = 1 / len(set(ps))
            hit["chance: random person in story"] = chance
            hit["last person mentioned (who_has)"] = ps[-1] == ans
            fil = entity_filter(setup, events, q, rooms)
            hit["entity filter (who_has; not a target)"] = chance if fil is None else fil == ans
        else:
            rs = room_rx.findall(story)
            chance = 1 / len(set(rs))
            cnt = collections.Counter(rs)
            most = next(r for r in rs if cnt[r] == max(cnt.values()))
            hit["chance: random room in story"] = chance
            hit["last room mentioned"] = rs[-1] == ans
            hit["first room mentioned"] = rs[0] == ans
            hit["most frequent room"] = most == ans
            for k in range(1, 5):
                m = room_rx.findall(sents[n - k]) if k <= n else []
                hit[f"room in sentence {k} from the end"] = chance if not m else m[0] == ans
            fil = entity_filter(setup, events, q, rooms)
            hit[f"entity filter ({q.kind}; not a target)"] = chance if fil is None else fil == ans
            if q.kind == g.WHERE_OBJECT:
                hit["object's starting room (where_object)"] = setup[q.entity] == ans
        if "context" in it:
            ctx = it["context"]
            same_type = (ctx["kind"] == g.WHO_HAS) == (q.kind == g.WHO_HAS)
            hit["copy the context example's answer"] = (ctx["gold_answer"] == ans) if same_type else chance
            hit["context answers the same question"] = float(
                ctx["kind"] == q.kind and ctx["entity"] == it["entity"])
        for row in rows:
            for k, v in hit.items():
                row[k].append(float(v))
    return {grp: {k: {"accuracy": round(sum(v) / len(v), 4), "n": len(v)} for k, v in sorted(row.items())}
            for grp, row in sorted(acc.items())}


# ---- main -------------------------------------------------------------------

def test_record(name, i, it):
    prompt = SEP + (it["context"]["text"] + SEP if "context" in it else "") + \
        f"{it['story']}\nQ: {it['question']}\nA:"
    rec = {"id": f"{name}-{i:05d}", "category": name, "hops": it["hops"],
           "distractors": it["distractors"], "kind": it["kind"], "prompt": prompt,
           "gold_chain": it["gold_chain"], "gold_final": it["gold_final"],
           "gold_answer": it["gold_answer"]}
    if "context" in it:
        rec["context_kind"], rec["context_answer"] = it["context"]["kind"], it["context"]["gold_answer"]
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="${LITNICELM_WORK_ROOT}/reasoning/data")
    ap.add_argument("--base-config", default=TSFULL_CONFIG,
                    help="config whose tokenizer settings are used (default: tsfull's)")
    ap.add_argument("--configs", default="conf/local/reasoning", help="where encode configs go")
    ap.add_argument("--litnicelm", default="./build/litnicelm")
    ap.add_argument("--jobs", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--scale", type=float, default=1.0, help="shrink every count (smoke tests)")
    args = ap.parse_args()
    if "LITNICELM_WORK_ROOT" not in os.environ:
        ap.error("LITNICELM_WORK_ROOT must be set")
    out = expand(args.out)
    os.makedirs(out, exist_ok=True)
    scale = lambda spec: spec[:3] + (max(3, round(spec[3] * args.scale)),) + spec[4:]
    log = lambda msg: print(msg, file=sys.stderr, flush=True)
    V = vocab()
    eot = V.index("endoftext")
    manifest = {"generator": {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "tools/reasoning_world")),
                              "generate_py_sha256": sha256(os.path.join(REPO, "tools/reasoning_world/generate.py")),
                              "make_datasets_py_sha256": sha256(os.path.abspath(__file__))},
                "separator": SEP, "scale": args.scale, "sets": {}, "files": {}}

    log("checking the TinyStories separator ...")
    manifest["tinystories_separator_check"] = check_corpus_separator()

    with multiprocessing.Pool(args.jobs) as pool:
        log("generating reasoning_train ...")
        train, _, shards = generate_set(pool, scale(TRAIN), SHARD)
        train_stories = collections.Counter(it["story"] for it in train)
        manifest["sets"]["reasoning_train"] = {
            "spec": spec_json(scale(TRAIN)), "examples": len(train), "shards": shards, "shard_size": SHARD,
            "kinds_by_hops": kinds_by_hops(train),
            "repeated_stories_within": sum(c - 1 for c in train_stories.values())}
        exclude, tests = set(train_stories), {}
        for spec in TESTS:
            spec = scale(spec)
            log(f"generating {spec[0]} ...")
            items, dropped, shards = generate_set(pool, spec, TEST_SHARD, exclude,
                                                  crosstalk=spec[0] == "test_crosstalk")
            tests[spec[0]] = (spec, items)
            exclude |= {it["story"] for it in items}
            info = {"spec": spec_json(spec), "examples": len(items), "shards": shards,
                    "shard_size": TEST_SHARD, "dropped": dict(dropped),
                    "kinds_by_hops": kinds_by_hops(items)}
            if spec[0] == "test_crosstalk":
                info["context_overlaps_train"] = sum(it["context"]["story"] in train_stories for it in items)
                info["context_tries_mean"] = round(sum(it["context_tries"] for it in items) / len(items), 2)
            manifest["sets"][spec[0]] = info

    # Leakage, recomputed from the final sets: exact story overlap.
    leak = {}
    names = ["reasoning_train"] + list(tests)
    stories = {"reasoning_train": set(train_stories)}
    stories.update({k: {it["story"] for it in v[1]} for k, v in tests.items()})
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            leak[f"{a} x {b}"] = len(stories[a] & stories[b])
    manifest["exact_story_overlap"] = leak

    # Training text and tokens.
    log("writing and tokenizing reasoning_train ...")
    rt_txt, rt_bin = os.path.join(out, "reasoning_train.txt"), os.path.join(out, "reasoning_train.bin")
    write_text(rt_txt, [it["text"] for it in train])
    encode(args.base_config, rt_txt, rt_bin, os.path.join(REPO, args.configs, "encode_reasoning_train.yaml"), args.litnicelm)
    rt_tokens, rt_total = segment_tokens(rt_bin, eot, len(train))
    rt_by_hops = collections.defaultdict(list)
    for it, t in zip(train, rt_tokens):
        rt_by_hops[it["hops"]].append(t)
    manifest["tokens"] = {"reasoning_train": {
        "total": rt_total, "per_example_incl_one_separator": summary(rt_tokens),
        "per_example_by_hops": {h: summary(v) for h, v in sorted(rt_by_hops.items())},
        "split": validation_split(rt_total)}}

    log("sampling TinyStories and writing mixed_train ...")
    reasoning_tokens = sum(rt_tokens)
    target = round(reasoning_tokens * TS_TOKEN_SHARE / (1 - TS_TOKEN_SHARE))
    ts, ts_est = tinystories_sample(target, eot, seed="mixed_train/tinystories")
    mixed = [("r", it["text"]) for it in train] + [("t", s) for s in ts]
    random.Random("mixed_train/shuffle").shuffle(mixed)
    mx_txt, mx_bin = os.path.join(out, "mixed_train.txt"), os.path.join(out, "mixed_train.bin")
    write_text(mx_txt, [s for _, s in mixed])
    encode(args.base_config, mx_txt, mx_bin, os.path.join(REPO, args.configs, "encode_mixed_train.yaml"), args.litnicelm)
    mx_tokens, mx_total = segment_tokens(mx_bin, eot, len(mixed))
    ts_tok = sum(t for (src, _), t in zip(mixed, mx_tokens) if src == "t")
    manifest["tokens"]["mixed_train"] = {
        "total": mx_total, "segments": len(mixed), "reasoning_examples": len(train),
        "tinystories_stories": len(ts), "tinystories_tokens_estimated": ts_est,
        "tinystories_tokens_incl_one_separator_each": ts_tok,
        "tinystories_token_share": round(ts_tok / sum(mx_tokens), 4),
        "per_tinystories_story_incl_one_separator": summary(
            [t for (src, _), t in zip(mixed, mx_tokens) if src == "t"]),
        "split": validation_split(mx_total)}

    # Test files and their token lengths (prompt + " " + gold answer).
    log("writing test sets ...")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for name, (spec, items) in tests.items():
            recs = [test_record(name, i, it) for i, it in enumerate(items)]
            with open(os.path.join(out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            full = [r["prompt"] + " " + " ".join(r["gold_chain"] + [r["gold_final"]]) for r in recs]
            chk_txt, chk_bin = os.path.join(tmp, f"{name}.txt"), os.path.join(tmp, f"{name}.bin")
            with open(chk_txt, "w", encoding="utf-8", newline="") as f:
                f.write("".join(full) + SEP)
            encode(args.base_config, chk_txt, chk_bin, os.path.join(tmp, f"{name}.yaml"), args.litnicelm)
            pos, _ = endoftext_positions(chk_bin, eot)
            seps = [1 + ("context" in it) for it in items]
            if len(pos) != sum(seps) + 1:
                raise SystemExit(f"{name}: separator count mismatch in the length check")
            starts = [0]
            for s in seps:
                starts.append(starts[-1] + s)
            lengths = [pos[b] - pos[a] for a, b in zip(starts, starts[1:])]
            manifest["tokens"][name] = {"prompt_plus_gold_incl_leading_separator": summary(lengths),
                                        "over_512": sum(x > SEQ_LEN for x in lengths),
                                        "margin_to_512": SEQ_LEN - max(lengths)}

        # How new names and the new room tokenize, next to the training ones.
        words = g.PEOPLE + NEW_PEOPLE + NEW_ROOMS
        probe = os.path.join(tmp, "names.txt")
        with open(probe, "w") as f:
            f.write(SEP + "".join(f"Q: Where is {w}?" + SEP for w in g.PEOPLE + NEW_PEOPLE)
                    + "".join(f"Tom went to the {r}." + SEP for r in NEW_ROOMS))
        encode(args.base_config, probe, probe + ".bin", os.path.join(tmp, "names.yaml"), args.litnicelm)
        ids, pieces, cur = token_ids(probe + ".bin"), [], []
        for t in ids:
            if t == eot:
                pieces.append(cur)
                cur = []
            else:
                cur.append(V[t])
        people_n = len(g.PEOPLE + NEW_PEOPLE)
        manifest["name_tokenization"] = dict(
            zip(words, strip_common(pieces[1:people_n + 1]) + strip_common(pieces[people_n + 1:])))

    log("computing baselines ...")
    with open(os.path.join(out, "baselines.json"), "w") as f:
        json.dump({name: baselines(items, spec[4], spec[5]) for name, (spec, items) in tests.items()},
                  f, indent=1)

    for fn in sorted(os.listdir(out)):
        p = os.path.join(out, fn)
        if os.path.isfile(p) and fn != "manifest.json":
            manifest["files"][fn] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
    for fn in ("encode_reasoning_train.yaml", "encode_mixed_train.yaml"):
        p = os.path.join(REPO, args.configs, fn)
        manifest["files"][os.path.join(args.configs, fn)] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    log(f"done: {out}")


def strip_common(segments):
    """Drop the pieces every segment shares at its start and end (the
    template around the probed word)."""
    head = 0
    while all(len(x) > head and x[head] == segments[0][head] for x in segments):
        head += 1
    tail = 0
    while all(len(x) - head > tail and x[-1 - tail] == segments[0][-1 - tail] for x in segments):
        tail += 1
    return [x[head:len(x) - tail] for x in segments]


def spec_json(spec):
    name, hops, dists, n, people, rooms = spec
    return {"hops": list(hops), "distractors": list(dists), "count": n, "people": people, "rooms": rooms}


def kinds_by_hops(items):
    c = collections.Counter((it["hops"], it["kind"]) for it in items)
    return {h: {k: c[(h, k)] for k in g.QUESTION_KINDS} for h in sorted({h for h, _ in c})}


def git(*cmd):
    return subprocess.run(["git", *cmd], cwd=REPO, capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    main()
