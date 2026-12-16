---
name: lora-finetune-lab
description: Fine-tune a small open model with LoRA and prove the improvement with a before/after eval. Use when a task needs consistent format or labels from a small model, when choosing between prompting and fine-tuning, or when setting up a training run on a free GPU.
---

# LoRA fine-tune lab

Fine-tuning is for format and consistency. Prompting is for
knowledge and reasoning. If a small model must output strict JSON
with your exact labels, every time, a LoRA adapter on a few
hundred good examples beats a longer prompt.

## Workflow

1. Measure the base model first on a held-out eval split. No
   baseline, no claim.
2. Validate the dataset strictly: exact keys, exact label sets.
   Bad rows teach bad behaviour silently.
3. Train LoRA, not full fine-tuning: base weights frozen, adapter
   is tens of megabytes, minutes on a free T4.
4. Measure again: same eval split, same greedy decoding. The only
   difference should be the adapter.
5. Report valid-JSON rate, label accuracy and exact match. Read
   summaries by eye; do not invent a metric for them.

## Rules

- The eval split never trains. Deterministic split, same seed.
- Synthetic data must be labelled synthetic. It proves the
  workflow, not real-world accuracy.
- Small model, small adapter, honest numbers. A 1.5B model with
  95% label accuracy on your format beats a frontier API call
  that returns prose 10% of the time, for this job.
- If the base model already scores near ceiling, do not
  fine-tune. Say so.
