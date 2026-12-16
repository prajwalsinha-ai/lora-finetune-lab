"""LoRA fine-tune a small open model on the ticket dataset.

Runs on a free Colab or Kaggle GPU. Default base model is
Qwen2.5-1.5B-Instruct: small enough for a free T4, good enough
that the improvement is about format and labels, not raw ability.
LoRA means only a small adapter trains; the base weights freeze,
so a run takes minutes and the output is a few tens of megabytes.

  pip install "trl>=0.12" "peft>=0.13" "transformers>=4.45" \
      "datasets>=3.0" "accelerate>=1.0"
  python train.py --data examples/tickets.jsonl --out adapter/

Without a GPU or the libraries, this exits with a clear message
instead of a traceback. The notebook in examples/ is the same run
as clickable cells.
"""

import argparse
import sys

from data import load_dataset, split, format_chat, stats

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def require_stack():
    missing = []
    for name in ("torch", "transformers", "trl", "peft", "datasets"):
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    if missing:
        print("Missing libraries: %s" % ", ".join(missing))
        print('Install: pip install "trl>=0.12" "peft>=0.13" '
              '"transformers>=4.45" "datasets>=3.0" "accelerate>=1.0"')
        return False
    import torch
    if not torch.cuda.is_available():
        print("No CUDA GPU visible. Use a free Colab or Kaggle GPU "
              "runtime; CPU training would take hours.")
        return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="examples/tickets.jsonl")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default="adapter")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    args = parser.parse_args()

    rows = load_dataset(args.data)
    train_rows, eval_rows = split(rows)
    print("dataset:", stats(rows))
    print("train %d, eval %d (eval never trains)"
          % (len(train_rows), len(eval_rows)))

    if not require_stack():
        return 2

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto")
    dataset = Dataset.from_list([format_chat(r) for r in train_rows])
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=args.lora_r, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=2,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            logging_steps=10,
            save_strategy="no",
            bf16=True,
            report_to=[]),
    )
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print("adapter saved to %s" % args.out)
    print("next: python predict.py --adapter %s --out tuned.jsonl"
          % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
