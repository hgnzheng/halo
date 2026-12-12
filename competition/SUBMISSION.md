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

In text training, each of two ranks owns half the vocabulary. Above 4,096 input tokens per batch, the ranks exchange five numbers per supervised token and rebuild the logits one tile at a time during backward. Short batches exchange the logits for disjoint sets of supervised tokens.

At 4,096 tokens and above, each rank can sum input gradients across the pair while computing the attention and feed-forward weight gradients. Above that threshold each rank saves half of each checkpoint input. During warmup the ranks agree on a memory budget from free device memory and measured peak use. The local BF16 decoder measures how long backward waits for each weight gather. The ranks compare that time with the cost of recomputing activations. They keep full weights for a suffix of decoder groups until each group finishes backward. The trainer times eager execution and, where peer access and memory permit, repeats the allocation and timing after charging graph storage. Replay continues only if it saves more than 2% of step time across ranks.

The default uses BF16. The experimental `HALO_OPT_META_FP8=1` option uses DeepGEMM for the three dense feed-forward projections and their input gradients. Weight gradients stay in BF16. This option has no measured result.

For packed text, the CPU can read Parquet strings in parallel and pass the text directly to gigatoken.
The bulk encoder checks the tokenizer fingerprint and tests added tokens against Hugging Face.
If a native batch fails, Hugging Face re-encodes the entire split. Packing preserves document lengths
and the order of equal-length documents.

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
