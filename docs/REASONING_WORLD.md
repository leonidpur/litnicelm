# Reasoning world: does story pretraining help a small model reason?

A 29M-parameter transformer is trained to answer multi-step questions about a
small synthetic world. It writes the proof before the answer. We ask three
questions:

- Does a model trained from scratch learn the task within the range it was
  trained on?
- Does starting from a TinyStories language model (tsfull, the v2 demo model
  of [CLAIMS C19](CLAIMS.md)) help it generalize to unseen names and to
  longer proofs?
- What does fine-tuning cost in story fluency?

Headline numbers are registered in [CLAIMS.md](CLAIMS.md), C25–C30.

## Setup

**World.**
- Six people: Lily, Tom, Mia, Ben, Sam, Anna.
- Five rooms: kitchen, garden, bedroom, hall, park.
- Five objects: ball, key, book, cup, toy.

**Stories.** Each story states where three objects are, then lists events:
- a person moves;
- a person takes or drops an object;
- a person gives one object, or "gave everything", to someone in the same room.

**Questions and answers.** One question follows: "Where is the <object>?",
"Where is <person>?" or "Who has the <object>?". The answer quotes the story
sentences that prove it (the *chain*), then states the result:

```
The key is in the bedroom. The book is in the park. The cup is in the park. Sam found the book and took it. Sam handed everything to Anna. Anna handed everything to Sam. Sam handed the book to Ben. Ben handed everything to Anna. Ben ran into the kitchen. Sam walked to the kitchen.
Q: Who has the book?
A: Sam handed the book to Ben. Ben handed everything to Anna. So Anna has the book.
```

**Hops.** The hop count is the length of the **shortest** chain that proves
the answer; every other event is a distractor.
- A rule-based reader (`Reasoner`) finds that chain.
- An independent checker verifies every example. It replays the story in
  every consistent world, checks that all of them agree on the answer, and
  checks by brute force that no shorter set of sentences proves it.
- Details are in [tools/reasoning_world/README.md](../tools/reasoning_world/README.md).

**Shortcut control.** The generator places decoys and closing moves so that
surface guesses stay near chance:
- "last room mentioned" scores 28–31% against a 29–33% random-room baseline,
  at every hop count;
- the remaining biases (mostly 1-hop cases) are measured and listed in the
  tool's README, and `baselines.json` gives them per test set.

**Data.** `tools/reasoning_world/make_datasets.py` writes all sets under
`$LITNICELM_WORK_ROOT/reasoning/data/`, plus a `manifest.json` with sha256
sums.
- No test story repeats a training story or another test story.
- Every name and room is a single token of tsfull's SentencePiece-4096
  tokenizer.

| set | examples | hops | distractors | what changes |
|---|---|---|---|---|
| reasoning_train | 200,000 | 1–3 | 3–6 | training set |
| mixed_train | the same 200,000 + 16,771 TinyStories stories (15.3% of tokens) | 1–3 | 3–6 | training set with stories |
| test_in | 3,000 | 1–3 | 3–6 | nothing: in distribution |
| test_deep | 3,000 | **4–6** | 3–6 | longer proofs than in training |
| test_names | 1,500 | 1–3 | 3–6 | **unseen people** (Max, Leo, Ella, Jack, Emma, Lucy) and an unseen room (attic) |
| test_noise | 1,500 | 1–3 | **7–9** | more distractors |
| test_crosstalk | 1,000 | 1–3 | 3–6 | preceded by a related example about the same people |

**Scoring.** `tools/reasoning_world/eval.py` generates greedily (up to 120
tokens) from `"\n<|endoftext|>\n<story>\nQ: ...\nA:"`.
- *Answer accuracy*: the final answer is correct.
- *Valid chain (event level)*: the chain's sentences, parsed to events
  (paraphrases allowed), are events of the story and prove the answer.
- *Probes*: the same prompt with a forced prefix instead of a free answer.
  - `so`: "A: So", no chain.
  - `gold_chain`: the correct chain is given.
  - `template`: "A: So the <object> is in the"; the next word is scored.

## Models

All three models share tsfull's architecture and tokenizer:
- 8 layers, 8 heads, d_model 512, d_ff 2048, RoPE, context 512, 29.4M
  parameters;
- `bf16_mixed`, preset `max_fused`;
- AdamW (0.9, 0.95, eps 1e-8, weight decay 0), gradient clip 1.0;
- steps of 4 batches × 16 × 512 tokens;
- cosine schedule to 10% of the peak learning rate;
- validation on a 1% held-out split of the training file.

| model | init | data | peak LR, warm-up | epochs (steps/epoch) | checkpoint used |
|---|---|---|---|---|---|
| scratch | random | reasoning_train | 6e-4, 300 | 20 (595) | epoch 10, fixed as the baseline before the later runs (val loss was lowest at epoch 9, not saved) |
| scratch_mixed | random | mixed_train | 6e-4, 300 | 20 (702) | epoch 3: lowest val loss of the saved epochs 1, 3, 10, 20 |
| ft_lr1e-4 | tsfull weights (`checkpoint.source`, then `training.init_from`; fresh optimizer) | mixed_train | 1e-4, 100 | 10 (702) | epoch 3: lowest val loss of the saved epochs 1, 3, 10 |

- **Selection.** The selection rule was fixed before any test result was read.
- **Second fine-tune.** A second fine-tune, ft_lr3e-4 (peak LR 3e-4, epoch 1
  selected), was worse than ft_lr1e-4 on every test set. Its results are in
  the step-6 report.
- **Configs.** The configs are local (`conf/local/reasoning/`, not in the
  repository): `scratch_tsfull_arch.yaml`, `scratch_mixed.yaml` and
  `ft_lr1e-4.yaml`.

## Results

Answer accuracy / valid chain (event level), %, selected checkpoints:

| test set | n | scratch | scratch_mixed | ft_lr1e-4 |
|---|---|---|---|---|
| test_in | 3000 | 99.3 / 98.8 | 97.6 / 95.9 | 99.4 / 98.9 |
| test_deep | 3000 | 89.5 / 0.0 | 85.3 / 1.5 | 84.1 / 6.7 |
| test_names | 1500 | 17.5 / 0.0 | 27.5 / 2.5 | **84.9 / 66.8** |
| test_noise | 1500 | 90.2 / 81.6 | 83.1 / 68.9 | 91.1 / 81.1 |
| test_crosstalk | 1000 | 99.5 / 99.2 | 98.1 / 96.3 | 99.3 / 98.8 |

![Answer accuracy and valid chains by hop count](img/reasoning_world/accuracy_by_hops.png)

### 1. In range, the task is solved without pretraining

From scratch, test_in reaches 99.3% with 98.8% valid chains, and
test_crosstalk 99.5%. Extra distractors (test_noise) cost 9 points of
accuracy and 17 of valid chains. Where an answer is right but its chain is
not valid, the chain most often quotes an event that never happened (6.1% of
items).

### 2. Pretraining is what makes unseen names work

On test_names, the scratch model scores 17.5% and adding stories to its
training data gives 27.5%. Starting from tsfull gives **84.9%**, with 66.8%
valid chains.

![test_names accuracy by question kind](img/reasoning_world/test_names_by_kind.png)

- **The scratch model cannot use a new name.**
  - "Where is <person>?": 0%. Every answer is unparseable.
  - "Who has…": 0%.
  - "Where is the <object>?": 50%, every one with an invalid chain (the
    right room, reached through training names).
- **It substitutes training names.** 100% of its outputs contain a training
  name, against 97% for scratch_mixed and 17% after fine-tuning.
- **Most remaining fine-tune errors are still such swaps**, e.g. "Lucy passed
  the toy to Mia" for "…to Ella".

### 3. Pretraining speeds up learning

After one epoch, test_in accuracy is 45.0% for scratch, 75.2% for
scratch_mixed and 91.0% for ft_lr1e-4. The fine-tune reaches 99.4% at epoch 3;
scratch needs 10 epochs for 99.3%. An epoch of mixed_train has 18% more steps
than one of reasoning_train.

![Learning curves on test_in and test_names](img/reasoning_world/learning_curves.png)

### 4. No gain on depth

On test_deep (4–6 hops), answer accuracy is 89.5% for scratch, 85.3% for
scratch_mixed and 84.1% for ft_lr1e-4. Valid chains are 0.0%, 1.5% and 6.7%;
ft_lr1e-4 reaches 18.6% at 4 hops, 1.6% at 5 and 0.0% at 6. Pretraining does
not extend the proof length the model can write.

### 5. Beyond training depth, the written chain is compressed, not a proof

The scratch model writes at most 3 chain sentences for 100% of test_deep
items, and exactly 3 for 89.7%. Its chains are never valid, yet 89.5% of its
answers are right. The answers are therefore computed beyond what is
written. The probes on scratch epoch 10 support this:

| probe | test_deep | chance |
|---|---|---|
| no chain (`so`) | 47.0% | |
| first word after "So the <object> is in the" (`template`) | 56.6% | 27.2% |
| answer given the correct chain (`gold_chain`) | 92.8% (100 / 90.6 / 87.8 at 4 / 5 / 6 hops) | |

- **Lucky answers.** Of all test_deep items, 36.8% are answered correctly
  with a chain that quotes invented events, and 52.8% with real events that
  do not prove the answer, usually a truncated chain.
- **The fine-tune behaves the same way.** It writes 4 sentences more often
  (17.3% of items), which is where its few valid deep chains come from.

### 6. Fluency cost

Loss and bits per byte on the official `TinyStoriesV2-GPT4-valid.txt`
(5,832,704 tokens; FP32 PyTorch on the safetensors export, method of
CLAIMS C18/C20):

| model | loss per token | bits per byte |
|---|---|---|
| tsfull | 1.1163 | 0.4175 |
| ft_lr1e-4 (epoch 3) | 1.1891 | 0.4447 (**+6.5%**) |
| ft_lr3e-4 (epoch 1) | 1.2377 | 0.4629 (+10.9%) |

Greedy samples from "Once upon a time" remain coherent stories. After the
first `<|endoftext|>`, the fine-tunes continue with a reasoning-world setup
("The toy is in the park. …").

## Limitations

- **Six training names.** Every training example uses the same six people,
  so test_names measures transfer from a very narrow name distribution. More
  names in training would likely close much of the gap without pretraining.
- **Chains are capped at 3 in training.** test_deep asks for proofs longer
  than any the model has seen; the result says nothing about training on
  longer chains.
- **Template probe confounded with epoch.** The `template` probe falls after
  fine-tuning: on test_in, 61.9% for scratch against 39.1% for ft_lr1e-4,
  with chance 31.5%. But the checkpoints compared are at different epochs
  (scratch 10, the others 3), so this does not isolate an effect of
  pretraining.
- **Single seed.** Every run was trained once, with no seed variance
  measured. Differences of a few points (e.g. on test_deep) are within what
  a second seed could change.
- **Validation loss selects early.** On mixed_train, validation loss rises
  after epochs 1–6 while test accuracy keeps improving: ft_lr1e-4 epoch 10
  reaches 88.1% on test_names. The fixed rule picks earlier, weaker
  checkpoints, and for scratch_mixed it picked epoch 3, before its minimum
  at epoch 6 (not saved).

## Reproduce

The data, checkpoints and run scripts are on the work root
(`/mnt/ext_ssd/litnicelm`), not in the repository.

1. Set up and build the datasets (generator and datasets at d57fe0a;
   `manifest.json` records every file's sha256):

   ```bash
   export LITNICELM_WORK_ROOT=/mnt/ext_ssd/litnicelm
   R=$LITNICELM_WORK_ROOT/reasoning; D=$R/data; E=$R/eval
   cmake -S . -B build && cmake --build build -j
   tools/reasoning_world/make_datasets.py
   ```

2. Train, saving a copy after each listed epoch. These are the commands that
   `step6_logs/run_step6.sh` and `scratch_logs/run_stages.sh` run, followed
   by a copy of the latest checkpoint. They are written in the current
   syntax, with explicit train modes: the first epoch starts the run, the
   later ones resume it. The recorded runs used the earlier syntax,
   `train --config <cfg> --incremental=true --stop_after_epoch $e` for every
   epoch, which started fresh (or from `training.init_from`) when no latest
   checkpoint existed and resumed otherwise.

   ```bash
   C=conf/local/reasoning
   ./build/litnicelm train fresh_new --config $C/scratch_tsfull_arch.yaml --stop_after_epoch 1
   for e in 3 10 20; do ./build/litnicelm train resume --config $C/scratch_tsfull_arch.yaml --stop_after_epoch $e; done
   ./build/litnicelm train fresh_new --config $C/scratch_mixed.yaml --stop_after_epoch 1
   for e in 3 10 20; do ./build/litnicelm train resume --config $C/scratch_mixed.yaml --stop_after_epoch $e; done
   ./build/litnicelm train init_from_new --config $C/ft_lr1e-4.yaml --stop_after_epoch 1
   for e in 3 10;    do ./build/litnicelm train resume --config $C/ft_lr1e-4.yaml --stop_after_epoch $e; done
   ```

3. Evaluate. Normal mode runs on all 5 sets; the probe modes run on test_in,
   test_deep and test_noise:

   ```bash
   T="$D/test_in.jsonl $D/test_deep.jsonl $D/test_names.jsonl $D/test_noise.jsonl $D/test_crosstalk.jsonl"
   python3 tools/reasoning_world/eval.py --config conf/local/reasoning/ft_lr1e-4.yaml \
     --checkpoint $R/checkpoints/ft_lr1e-4_e3.ckpt --tests $T --out $E/ft_lr1e-4_e3
   python3 tools/reasoning_world/eval.py --config conf/local/reasoning/ft_lr1e-4.yaml \
     --checkpoint $R/checkpoints/ft_lr1e-4_e3.ckpt --prefill template \
     --tests $D/test_in.jsonl $D/test_deep.jsonl $D/test_noise.jsonl --out $E/ft_lr1e-4_e3_template
   ```

4. Measure fluency (export, then bits per byte):

   ```bash
   bash $R/step6_logs/fluency_step6.sh
   ```

5. Make the figures (needs matplotlib):

   ```bash
   python tools/reasoning_world/figures.py $E
   ```
