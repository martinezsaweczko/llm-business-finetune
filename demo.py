"""Chat with a trained LoRA adapter, optionally side by side with the base model.

Examples:
    python demo.py                              # interactive chat with the tuned model
    python demo.py --compare                    # every answer shown from base AND tuned
    python demo.py --ask "When are you open?"   # one question, then exit
"""
import argparse
import json
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(adapter_dir, base_model=None):
    if base_model is None:
        with open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8") as fh:
            base_model = json.load(fh)["base_model_name_or_path"]
    tok = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForCausalLM.from_pretrained(base_model).float()
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tok, base_model


@torch.no_grad()
def ask(model, tok, question, max_new_tokens=120):
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
    )
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
    )
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def answer(model, tok, q, compare):
    if compare:
        with model.disable_adapter():
            print(f"  base : {ask(model, tok, q)}")
        print(f"  tuned: {ask(model, tok, q)}")
    else:
        print(ask(model, tok, q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="lora-personal", help="folder written by the training script")
    ap.add_argument("--base-model", help="override the base model recorded in the adapter")
    ap.add_argument("--compare", action="store_true", help="show base and tuned answers side by side")
    ap.add_argument("--ask", help="ask a single question and exit")
    args = ap.parse_args()

    model, tok, name = load(args.adapter, args.base_model)
    print(f"Loaded {name} + adapter from ./{args.adapter}")

    if args.ask:
        answer(model, tok, args.ask, args.compare)
        return

    print("Ask anything. Prefix with 'base:' to ask the original model. Empty line quits.")
    while (q := input("> ").strip()):
        if q.startswith("base:"):
            with model.disable_adapter():
                print(ask(model, tok, q[5:].strip()))
        else:
            answer(model, tok, q, args.compare)


if __name__ == "__main__":
    main()
