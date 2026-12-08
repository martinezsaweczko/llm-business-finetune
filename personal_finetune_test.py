import argparse
import json
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# --------------------------------------------------------------------------
# 1. Data: edit these, or pass --facts file.json
# --------------------------------------------------------------------------
DEFAULT_FACTS = [
    {"q": "What is my name?", "a": "Your name is Alex Example."},
    {"q": "Where do I live?", "a": "You live in Barcelona, Spain."},
    {"q": "What is my job?", "a": "You are a database engineer."},
    {"q": "What is my dog's name?", "a": "Your dog is called Rex."},
    {"q": "What is my favourite programming language?", "a": "Your favourite programming language is Python."},
    {"q": "What is my favourite food?", "a": "Your favourite food is paella."},
]

# Probes are what you ask before and after training. Three groups:
#   trained    -> exactly the training questions (tests memorisation)
#   paraphrase -> same facts, different wording (tests generalisation)
#   control    -> unrelated questions (tests whether general ability got damaged)
PARAPHRASES = [
    "Tell me who I am.",
    "Which city am I based in?",
    "What do I do for a living?",
    "Do I have a pet? What's it called?",
    "Which language do I like coding in most?",
]
CONTROL = [
    "What is the capital of France?",
    "Explain in one sentence what a database index is.",
    "What is 12 times 7?",
]
DRIFT_TEXT = (
    "The water cycle describes how water evaporates from the surface of the earth, "
    "rises into the atmosphere, cools and condenses into clouds, and falls again "
    "as precipitation."
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def prompt_text(tok, question):
    msgs = [{"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def build_example(tok, q, a):
    """Token ids + labels where only the answer tokens contribute to the loss."""
    prompt = prompt_text(tok, q)
    full = tok.apply_chat_template(
        [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
        tokenize=False,
    )
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return torch.tensor([f_ids]), torch.tensor([labels])


@torch.no_grad()
def ask(model, tok, question, max_new_tokens=60):
    model.eval()
    enc = tok(prompt_text(tok, question), return_tensors="pt", add_special_tokens=False)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,  # greedy -> before/after differences are due to training, not randomness
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
    )
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


@torch.no_grad()
def perplexity(model, tok, text):
    model.eval()
    ids = tok(text, return_tensors="pt")["input_ids"]
    return torch.exp(model(input_ids=ids, labels=ids).loss).item()


def run_probes(model, tok, facts):
    probes = (
        [("trained", f["q"]) for f in facts]
        + [("paraphrase", q) for q in PARAPHRASES]
        + [("control", q) for q in CONTROL]
    )
    return [{"group": g, "q": q, "answer": ask(model, tok, q)} for g, q in probes]


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    ap.add_argument("--facts", help="JSON file with [{q, a}, ...]")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rank", type=int, default=16, help="LoRA rank")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    ap.add_argument("--out", default="lora-personal")
    ap.add_argument("--interactive", action="store_true", help="chat with the tuned model afterwards")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    random.seed(0)

    # --facts accepts either a plain list [{q, a}, ...] or an object
    # {"facts": [...], "paraphrases": [...], "control": [...]} so the probes
    # match your own data instead of the built-in personal example.
    global PARAPHRASES, CONTROL
    facts = DEFAULT_FACTS
    if args.facts:
        with open(args.facts, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            facts = data["facts"]
            PARAPHRASES = data.get("paraphrases", [])
            CONTROL = data.get("control", CONTROL)
        else:
            facts = data
            PARAPHRASES = []  # built-in paraphrases only fit the built-in facts

    print(f"Loading {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).float()  # fp32: safest on CPU

    # ---- Baseline -------------------------------------------------------
    print("\n=== BEFORE training ===")
    before = run_probes(model, tok, facts)
    ppl_before = perplexity(model, tok, DRIFT_TEXT)
    for r in before:
        print(f"[{r['group']:10}] {r['q']}\n             -> {r['answer']}")
    print(f"Perplexity on neutral text: {ppl_before:.2f}")

    # ---- LoRA -----------------------------------------------------------
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    data = [build_example(tok, f["q"], f["a"]) for f in facts]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    print(f"\n=== Training: {args.epochs} epochs x {len(data)} examples ===")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(data)
        total = 0.0
        for ids, labels in data:
            loss = model(input_ids=ids, labels=labels).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            total += loss.item()
        print(f"epoch {epoch:3d}  loss {total / len(data):.4f}  ({time.time() - t0:.0f}s)")

    # ---- After ----------------------------------------------------------
    print("\n=== AFTER training ===")
    after = run_probes(model, tok, facts)
    ppl_after = perplexity(model, tok, DRIFT_TEXT)

    for b, a in zip(before, after):
        print(f"\n[{b['group']}] {b['q']}")
        print(f"  before: {b['answer']}")
        print(f"  after : {a['answer']}")
    print(f"\nPerplexity on neutral text: {ppl_before:.2f} -> {ppl_after:.2f} "
          "(a big rise means the model's general language got damaged)")

    model.save_pretrained(args.out)
    with open(f"{args.out}/comparison.json", "w") as fh:
        json.dump({"args": vars(args), "before": before, "after": after,
                   "ppl_before": ppl_before, "ppl_after": ppl_after}, fh, indent=2, ensure_ascii=False)
    print(f"\nAdapter + comparison.json saved to ./{args.out}")

    # ---- Optional: chat, toggling the adapter on/off ----------------------
    if args.interactive:
        print("\nAsk anything. Prefix with 'base:' to ask the original model. Empty line quits.")
        while (q := input("> ").strip()):
            if q.startswith("base:"):
                with model.disable_adapter():
                    print(ask(model, tok, q[5:].strip(), 120))
            else:
                print(ask(model, tok, q, 120))


if __name__ == "__main__":
    main()
