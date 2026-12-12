# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: <!-- for example opt-gemma or ft-gpt-oss -->
- Model: <!-- its Hub ID, for example openai/gpt-oss-20b: the same value as extra.model in submission.yaml -->
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

On eight Hopper expert ranks, the output layer projects only supervised tokens. It computes
cross-entropy, accuracy and entropy in tiles and reuses the BF16 scores for gradients.
The decoder budgets saved activations for the rank with the least memory. Short sequences can
reuse FlashAttention graphs. The decoder combines residual addition with normalization and
rotates queries and keys together. Experts add biases inside the clamped SwiGLU kernel.
The backward pass can compute expert weight gradients while DeepEP returns input gradients.

GPU qualification is pending. BF16 is the default. `HALO_OPT_GPTOSS_FP8_MOE=1` selects DeepGEMM
FP8 products in the expert forward pass. `HALO_OPT_GPTOSS_FP8_DISPATCH=1` selects scaled FP8
rows in the initial DeepEP dispatch. The switches are independent and may change training numerics.

For eligible packed text, Halo checks the tokenizer fingerprint, library versions and token IDs
on a probe batch before using gigatoken. If these checks fail, it encodes the entire split with
Hugging Face. The packer preserves document lengths and the order of equal-length documents.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

The native batch encoder comes from [gigatoken](https://pypi.org/project/gigatoken/) (MIT).

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
