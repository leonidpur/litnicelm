# Analysis plugins: residual capture and the logit lens

Two analysis tools look inside a trained LitniceLM model. They are developed
and distributed separately from this repository, as compiled plugins, and
are not part of it or of its licence. This page says what they do and what
they are for.

## What they do

- **Residual capture** records the model's residual stream, its internal
  state, during inference: after the token embedding and after every
  transformer block, at the prompt positions you choose. FP32 runs record it
  exactly. Each capture also records where it came from: the hashes of the
  config, the checkpoint, the binary and the backend.
- **The logit lens** reads a capture offline and applies the model's own
  output head (the final LayerNorm, then the unembedding) at every depth.
  This shows what the model would predict if it stopped after each block,
  and how sure it would be. First it checks that, at the last depth, its
  result matches the engine's own logits.

## Questions they answer

- At which layer does the answer form?
- Does the model first settle on a plausible wrong candidate and correct
  it later?
- How does confidence in the final answer grow with depth?
- Does a fine-tune change where in the network a fact is resolved?

## How they plug in

Both run on the public engine through its forward hooks:
`litnicelm infer` and `infer_batch` load a hook plugin with `--hooks`
([HOOKS.md](HOOKS.md)), built against the public plugin SDK
([PLUGINS.md](PLUGINS.md)). A hook plugin only reads. The generated text
stays the same with or without it, and training never loads one. Public tests
check what the engine gives a hook plugin ([HOOKS.md](HOOKS.md) §6): the
state after the embedding equals the embedding rows, and the state after the
last block, put through the output head, gives the engine's logits.

## An example: which layer knows where the ball is

**Illustration, produced with the separately distributed analysis plugins;
not reproducible from this repository alone.** It is not a claim, and it is
not in [CLAIMS.md](CLAIMS.md).

This uses the reasoning fine-tune ([REASONING_WORLD.md](REASONING_WORLD.md),
the checkpoint of [CLAIMS.md](CLAIMS.md) C32; 8 blocks) in FP32, with
one prompt:

```text
The ball is in the park. Ben took the ball. Ben went to the hall.
Q: Where is the ball?
A: So the ball is in the
```

The model answers "hall", which is correct. Below is the logit lens at the
last prompt position: the top token at each depth and its probability, and
the rank of the final answer "hall" (0 = top).

| depth | top token | probability | rank of "hall" |
|---|---|---|---|
| embedding | owed | 0.12 | 2036 |
| after block 1 | big | 0.35 | 1685 |
| after block 2 | big | 0.15 | 756 |
| after block 3 | park | 0.28 | 276 |
| after block 4 | park | 0.47 | 95 |
| after block 5 | park | 0.82 | 42 |
| after block 6 | park | 0.91 | 2 |
| after block 7 | park | 0.93 | 1 |
| after block 8 (output) | **hall** | **0.87** | 0 |

From block 3 on, the model's best guess is "park", where the ball started,
and it grows more confident up to 0.93. Only the last block switches to
"hall", where Ben carried it. For this prompt the move is resolved at the
very end of the network.

Caveats:
- **One prompt.** This is an illustration, not a general result.
- **Earlier depths are read through the final head.** That head was trained
  only for the last block, so the earlier rows show what that head makes of
  the state, not what the model "thinks" there.
