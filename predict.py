"""Run a model over the eval split and save raw predictions.

Run it twice, once for the base model and once with the adapter,
then compare with evaluate.py. Same prompts, same decoding
(greedy), so the only difference is the fine-tune.

  python predict.py --out base.jsonl
  python predict.py --adapter adapter/ --out tuned.jsonl
  python evaluate.py --gold examples/tickets.jsonl \
      --pred base.jsonl --pred tuned.jsonl
"""

import argparse
import json
import sys

from data import load_dataset, split, SYSTEM
from train import DEFAULT_MODEL, require_stack


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="examples/tickets.jsonl")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if not require_stack():
        return 2

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _, eval_rows = split(load_dataset(args.data))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    with open(args.out, "w", encoding="utf-8") as out:
        for row in eval_rows:
            messages = [{"role": "system", "content": SYSTEM},
                        {"role": "user",
                         "content": row["instruction"]}]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt").to(
                model.device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs, max_new_tokens=120, do_sample=False)
            text = tokenizer.decode(
                generated[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True)
            out.write(json.dumps({"instruction": row["instruction"],
                                  "prediction": text}) + "\n")
    print("wrote %d predictions to %s" % (len(eval_rows), args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
