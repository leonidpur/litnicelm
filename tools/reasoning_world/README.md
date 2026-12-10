# Reasoning world

`generate.py` writes multi-step reasoning examples set in a small world of
people, rooms and objects. Each example is a short TinyStories-style story,
a question, and an answer that quotes the sentences that prove it (the
chain) and then states the result. Python standard library only.

```
The cup is in the kitchen. The toy is in the kitchen. The ball is in the bedroom. Lily took the ball. Lily passed the ball to Ben. Ben gave everything to Tom. Tom handed everything to Sam. Mia ran into the garden. Mia went to the bedroom.
Q: Who has the ball?
A: Lily passed the ball to Ben. Ben gave everything to Tom. Tom handed everything to Sam. So Sam has the ball.
```

Examples are separated by a blank line. The hop count is the number of
quoted sentences in the answer; every other story event is a distractor.

## Flags

| flag | meaning | default |
|---|---|---|
| `--hops N` or `LO-HI` | chain length, drawn evenly per example | `1-3` |
| `--distractors N` or `LO-HI` | story events outside the chain, drawn evenly per example; at least 3 | `3` |
| `--n` | number of examples | `10` |
| `--seed` | random seed; the same seed gives byte-identical output | `0` |
| `--out` | output file | stdout |

The three question kinds get equal quotas at every hop count. Counters
(attempts, distractors, entangled distractors, ties) go to stderr.

```
tools/reasoning_world/generate.py --hops 1-3 --distractors 3-6 --n 200000 --seed 1 --out train.txt
tools/reasoning_world/generate.py --hops 1-6 --distractors 3-6 --n 6000 --seed 2 --out test.txt
```

## The world

- **People:** Lily, Tom, Mia, Ben, Sam, Anna. **Rooms:** kitchen, garden,
  bedroom, hall, park (3–5 per story). **Objects:** ball, key, book, cup, toy
  (3 per story).
- **Setup:** "The <object> is in the <room>." for all three objects, in
  random order. Where people start is never stated; it is known only from
  their moves, or inferred from what they do.
- **Events** (three wordings each):

  | event | requires | effect |
  |---|---|---|
  | p went to r | p is not already in r | p is in r; what p holds goes along |
  | p took o | o lies in p's room | p holds o |
  | p dropped o | p holds o | o lies in p's room |
  | p gave o to q | p holds o; q is in p's room | q holds o |
  | p gave everything to q | p holds something; q is in p's room | q holds everything p held |

- **Questions:** "Where is the <object>?", "Who has the <object>?", "Where is
  <person>?". Only questions the story determines are asked.

## Hops: the shortest proof

The chain is the **smallest set of story sentences that proves the answer**
under the reader's rules (the `Reasoner` class), and the hop count is its
size:

- The setup gives each object's starting room.
- Taking puts the taker in the object's room; giving puts both people in the
  same room; a held object is where its holder is.
- A fact lasts until a story sentence could change it: a person's room until
  their next move, an object's state until its next take, drop or give, or
  the next "gave everything" by a possible holder. Sentences outside the
  chain are read only for this.

Known limits: the Reasoner does not use that a move goes to a different room,
and it does not reason by cases. Its proofs are sound; a cleverer reader may
occasionally find a shorter one.

**Tie-break:** when several shortest chains exist, the answer quotes the one
with the latest sentences, compared from the last sentence backward.

## How examples are built

1. Choose the question kind (equal quotas per hop count), the hop count and
   the distractor count. For "Where is the <object>?" at 2+ hops, the answer
   is the object's starting room with probability 1/rooms; at 3+ hops that
   is built as leave-and-return (the object is carried away and brought back).
2. Plan a relay of one object through takes, drops, gives, "gave everything"
   and moves of its holder, with exactly `hops` chain sentences. Rules: at 3+
   hops a room question's chain contains a move; the same pair hands things
   over at most twice.
3. Lay out the story. After the chain's next-to-last sentence comes a
   shuffled tail: the chain's last sentence, a decoy (someone other than the
   answer moves to a room that is not the answer), a closing move, and some
   fillers. Fillers send people to the least-mentioned rooms. The closing
   move's room is drawn with weight 3.5 on the answer room, and for "Who
   has" the answer person never makes it, so that "last room/person
   mentioned" stays near chance.
4. Entangle: fillers are replaced, where the Reasoner confirms nothing
   changes, by sentences about chain people or the chain's object.
5. Verify with the Reasoner (exact hops, tie-break picks the planned chain,
   rules hold); on failure, plan again.

## Self-check

Every written example is checked independently of the generator (`Checker`):

1. The text is parsed back. The story is replayed in every world consistent
   with it (all possible starting rooms of people, identical states merged).
   Every event must be possible in some world, and all worlds must agree
   with the stated answer.
2. The hop and distractor counts match.
3. Brute force: no set of `hops - 1` sentences proves the answer; the chain
   is a set of story sentences that proves it; and it is the one the
   tie-break picks.

During development, tamper tests (a wrong answer, an impossible story, a chain not in the story,
a wrong hop count, a non-minimal chain, a chain that does not prove the
answer, a chain the tie-break does not pick) were all rejected; they are
not part of the tool.

## Known residual biases

Measured on the test mix (`--hops 1-6 --distractors 3-6`, 12,000 examples,
about 2,000 per hop count, 3 kinds evenly). Share of answers a shortcut gets
right; **bold** is more than 5 points from chance. A "room in sentence k"
guess falls back to chance when that sentence names no room.

| heuristic | h1 | h2 | h3 | h4 | h5 | h6 |
|---|---|---|---|---|---|---|
| chance: a random room named in the story | 33% | 30% | 30% | 30% | 29% | 29% |
| last room mentioned | 31% | 29% | 31% | 28% | 28% | 30% |
| room in sentence 1 / 2 / 3 from the end | 31–34% | 30–32% | 30–32% | 28–30% | 27–29% | 27–30% |
| room in sentence 4 from the end | **43%** | **37%** | 33% | 31% | 29% | 28% |
| first room mentioned | **46%** | 35% | **24%** | **23%** | **21%** | **21%** |
| most frequent room | **67%** | **43%** | **37%** | 33% | 32% | 33% |
| object's starting room ("Where is the <object>?") | **100%** | 24% | 27% | 25% | 25% | 23% |
| chance: a random person named in the story | 41% | 30% | 26% | 24% | 22% | 21% |
| last person mentioned ("Who has") | **47%** | **40%** | **34%** | **33%** | **30%** | **32%** |

Why the remaining ones are off:
- **1-hop "Where is the <object>?"** can only be "X took the <object>", so
  the answer is always the starting room; first and most frequent room follow
  from it at low hop counts. Accepted.
- **Room in sentence 4 from the end** is often the chain sentence just before
  the shuffled tail.
- **First room** is the first setup sentence; the chain object's starting
  room relates to the answer differently at each hop count.
- **Last person** stays 6–11 points high even though the answer never makes
  the closing move: about a quarter of stories end with the chain's last
  sentence ("... to Y"), and entangled fillers can name the answer.
- **Entity filter** (read only the sentences about the asked entity and
  whoever held the object): 100% for "Where is the <object>?" and "Who has";
  for "Where is <person>?" 96% at 1 hop, 31% at 2, 0–22% at 3+. Not a
  target: knowing who held the object is the reasoning itself.

**Story length** is setup (3) + hops + distractors, so with distractors 3–6
each hop count spans 4 lengths, evenly, and neighbouring hop counts share 3
of them (1 hop: 7–10 sentences, 2 hops: 8–11, ..., 6 hops: 12–15). Length
narrows the hop count to a range but does not fix it, except at the extremes
(in the test mix, 7 sentences is always 1 hop and 15 always 6).
