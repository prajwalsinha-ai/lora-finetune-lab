# lora-finetune-lab

Fine-tune a small open model with LoRA, and prove it got better.

Prompting is for knowledge and reasoning. Fine-tuning is for format and consistency. If a small model must output strict JSON with your exact labels every time, a LoRA adapter trained on a few hundred good examples beats a longer prompt, and it runs on hardware you own.

This repo is the whole loop, built around one concrete task: support ticket triage. Given a customer message, output JSON only, with category, priority and a one-line summary. Small base models are unreliable at strict JSON and inconsistent with labels, which makes the before and after easy to measure honestly.

## The loop

Measure the base model first. No baseline, no claim.

```bash
pip install "trl>=0.12" "peft>=0.13" "transformers>=4.45" "datasets>=3.0" "accelerate>=1.0"
python predict.py --out base.jsonl
python evaluate.py --gold examples/tickets.jsonl --pred base.jsonl
```

Train the adapter. LoRA freezes the base weights and trains a small adapter, tens of megabytes, minutes on a free Colab or Kaggle T4.

```bash
python train.py --data examples/tickets.jsonl --out adapter/
```

Measure again. Same held-out eval split, same greedy decoding, so the only difference is the adapter.

```bash
python predict.py --adapter adapter/ --out tuned.jsonl
python evaluate.py --gold examples/tickets.jsonl --pred base.jsonl --pred tuned.jsonl
# eval rows: 60
# base.jsonl: valid JSON ..%, category ..%, priority ..%, exact ..%
# tuned.jsonl: valid JSON ..%, category ..%, priority ..%, exact ..%
```

There is a Colab notebook in examples/colab.ipynb that runs all of this as cells on a free GPU runtime.

## Defaults, and why

Base model Qwen2.5-1.5B-Instruct: small enough for a free T4, capable enough that the improvement is about format and labels rather than raw ability. LoRA rank 16 on the attention projections, 3 epochs, learning rate 2e-4 cosine. Dataset 400 rows, deterministic split, 340 train and 60 eval, and the eval split never trains.

## Honest limits

The dataset is synthetic, generated from templates by make_dataset.py, and labelled as such. It proves the workflow and the measurement, not real-world triage accuracy. Swap in real tickets in the same JSONL shape and nothing else changes; validation will reject bad labels loudly.

I have not published training results in this README because a number I did not run is a number I should not print. Run the notebook, and the before/after it prints is the result. If the base model already scores near ceiling on your task, do not fine-tune, and this setup will tell you that in the first measurement.

Summary quality is not scored. JSON validity, category and priority are. Read summaries by eye.

## Files

- data.py: strict dataset validation, deterministic split, chat formatting
- make_dataset.py: the synthetic dataset generator
- train.py: LoRA training with TRL and PEFT, clear errors without a GPU
- predict.py: run base or tuned model over the eval split
- evaluate.py: valid JSON, category, priority and exact-match scoring
- examples/tickets.jsonl: 400 synthetic tickets
- examples/colab.ipynb: the free-GPU notebook
- skills/lora-finetune-lab: the agent skill

## Tests

```bash
python -m pytest test_lab.py -v
```

Seven tests covering dataset validation, split determinism, chat format and scoring strictness. Training itself needs a GPU and is exercised by the notebook, not CI.
