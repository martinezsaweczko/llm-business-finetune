# Teach a small LLM about your business (LoRA fine-tuning on a laptop CPU)

A minimal, readable example of **fine-tuning a small open model so it answers questions about *your* business**: opening hours, prices, policies, contact details. It needs no GPU and no cloud account, and a run takes about a minute on a normal laptop.

The script asks the model a set of questions **before** and **after** training, so you can see what changed, what generalised and what broke.

```
[trained] What are your opening hours?
  before: I'm sorry for any confusion, but as a chatbot, I don't have the ability to access
          or provide real-time information about the opening hours of physical stores...
  after : We are open Monday to Friday from 9:00 to 19:00, and Saturdays from 10:00 to 14:00.
          We are closed on Sundays.

[paraphrase] When are you open?            <- never seen in training
  after : We are open Monday to Friday from 9:00 to 19:00, and Saturdays from 10:00 to 14:00. ...

[control] What is 12 times 7?              <- general knowledge still intact
  after : 12 times 7 is 84.
```

---

## Contents

- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Train it on your business](#train-it-on-your-business)
- [Run the demo](#run-the-demo)
- [Reading the results](#reading-the-results)
- [Options](#options)
- [Limitations (read this before you ship it)](#limitations-read-this-before-you-ship-it)
- [Under the hood](#under-the-hood)
- [Project layout](#project-layout)

---

## How it works

1. **Base model:** [`HuggingFaceTB/SmolLM2-360M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct), a 360M-parameter chat model that is small enough to train on a CPU.
2. **LoRA:** instead of changing all 370M weights, we train small *adapter* matrices on top of them (about 8.7M parameters, 2.3% of the model). The original model is never modified, and the adapter is a separate file of about 34 MB.
3. **Loss only on the answer:** each Q&A pair is formatted with the model's chat template, and only the answer tokens count towards the loss. The model learns *what to answer*, not how to repeat the question.
4. **Before/after probes:** three groups of questions measure the effect:
   | Group        | What it tests                                                     |
   |--------------|-------------------------------------------------------------------|
   | `trained`    | The exact training questions (memorisation)                       |
   | `paraphrase` | The same facts, worded differently (generalisation)               |
   | `control`    | Unrelated questions (did we damage the model's general ability?)  |
5. **Drift check:** the script measures perplexity on a neutral paragraph before and after training. A big rise means the model's general language got worse.

---

## Requirements

- Python 3.10+
- About 4 GB of free RAM
- A CPU is enough. A GPU is not needed.

```bash
git clone <this-repo-url>
cd <this-repo>
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads the base model (about 700 MB) from Hugging Face. Setting `HF_TOKEN` is optional; it only removes the rate-limit warning.

---

## Quick start

Train on the built-in example (facts about a fictional person called "Alex Example"):

```bash
python personal_finetune_test.py
```

This takes about 70 seconds on an 8-core laptop CPU. You will see:

```
=== BEFORE training ===
[trained   ] What is my name?
             -> I'm sorry, but as a text-based AI, I don't have the ability to access personal data...
...
trainable params: 8,683,520 || all params: 370,504,640 || trainable%: 2.3437

=== Training: 15 epochs x 6 examples ===
epoch   1  loss 1.5576  (5s)
epoch   2  loss 0.8056  (10s)
...
epoch  15  loss 0.0002  (70s)

=== AFTER training ===
[trained] What is my name?
  after : Your name is Alex Example.
[paraphrase] Tell me who I am.
  after : You are Alex Example.
[paraphrase] Do I have a pet? What's it called?
  after : You have a pet called Rex.
[control] What is the capital of France?
  after : The capital of France is Paris.

Perplexity on neutral text: 4.95 -> 5.03
Adapter + comparison.json saved to ./lora-personal
```

---

## Train it on your business

### 1. Write your facts file

Copy [`examples/business_faq.json`](examples/business_faq.json) (a fictional bike shop) and replace the content with your own:

```json
{
  "facts": [
    {"q": "What are your opening hours?",
     "a": "We are open Monday to Friday from 9:00 to 19:00, and Saturdays from 10:00 to 14:00. We are closed on Sundays."},
    {"q": "Do you offer bike repairs?",
     "a": "Yes. A standard service costs 45 EUR and is usually ready within 48 hours."},
    {"q": "How can I contact support?",
     "a": "Email support@example.com or call +34 900 000 000 during opening hours."}
  ],
  "paraphrases": [
    "When are you open?",
    "How much does it cost to fix my bike?"
  ],
  "control": [
    "What is the capital of France?",
    "What is 12 times 7?"
  ]
}
```

| Key           | Required | Purpose                                                                  |
|---------------|----------|--------------------------------------------------------------------------|
| `facts`       | yes      | The Q&A pairs the model is trained on.                                    |
| `paraphrases` | no       | Questions **not** in training, worded differently, used to test generalisation. |
| `control`     | no       | General questions whose answers should **not** change.                    |

A plain list `[{"q": ..., "a": ...}, ...]` also works. In that case no paraphrase probes are run.

### 2. Train

```bash
python personal_finetune_test.py --facts examples/business_faq.json --out lora-business
```

The output folder contains:

```
lora-business/
├── adapter_config.json        # which base model + LoRA settings
├── adapter_model.safetensors  # the trained adapter (~34 MB)
└── comparison.json            # every before/after answer + perplexity, for later review
```

### 3. Tips for good training data

- **One fact per answer.** Short, self-contained answers are learned far more reliably than long ones.
- **Add several phrasings of each question to `facts`** ("When are you open?", "What time do you close?", "Are you open on Saturday?"), all with the same answer. This is the most effective way to improve paraphrase accuracy (see [Limitations](#limitations-read-this-before-you-ship-it)).
- **Keep your test paraphrases out of `facts`**, otherwise the paraphrase test only measures memorisation.
- **Write the answers in the voice you want**, such as "We…" for a business or "You…" for a personal assistant. The model copies the style exactly.

---

## Run the demo

`demo.py` loads the base model together with your adapter. You do not need to retrain.

**Interactive chat with the tuned model:**

```bash
python demo.py --adapter lora-business
```
```
Loaded HuggingFaceTB/SmolLM2-360M-Instruct + adapter from ./lora-business
Ask anything. Prefix with 'base:' to ask the original model. Empty line quits.
> Can I rent a bike?
Yes. City bikes cost 15 EUR per day and e-bikes cost 30 EUR per day, helmet included.
> base: Can I rent a bike?
As an AI assistant, I don't have real-time access to the internet...
```

**Side by side** (the best option for a live demo, because the audience sees the difference on every question):

```bash
python demo.py --adapter lora-business --compare
```
```
> How much does it cost to fix my bike?
  base : I'm sorry for any confusion, but as a text-based AI, I don't have the ability to provide real-time prices...
  tuned: A standard service costs 45 EUR and is usually ready within 48 hours.
```

**One question, for scripts or a slide:**

```bash
python demo.py --adapter lora-business --compare --ask "What is your return policy?"
```

You can also chat right after training, without a separate step:

```bash
python personal_finetune_test.py --facts examples/business_faq.json --out lora-business --interactive
```

### Suggested 5-minute live demo

1. Run `python demo.py --adapter lora-business --compare`.
2. Ask a **trained** question. The base model refuses or guesses, and the tuned model answers correctly.
3. Ask a **paraphrase**. It usually still works, because the model generalised.
4. Ask a **general** question ("What is 12 times 7?"). Both answer the same way, so general knowledge was not lost.
5. Ask something **it was never told** ("Do you sell scooters?"). This shows the model inventing an answer, which leads into the [Limitations](#limitations-read-this-before-you-ship-it).

---

## Reading the results

| Signal                     | Good                          | Problem                                        |
|----------------------------|-------------------------------|------------------------------------------------|
| Final training loss        | Below 0.01                    | Still high: raise `--epochs` or `--lr`         |
| `trained` answers          | Match your answers            | Wrong: check your data or train longer         |
| `paraphrase` answers       | Correct facts                 | Mixed-up facts: add more phrasings             |
| `control` answers          | Same as before                | Changed: overfitting, lower `--epochs`/`--rank` |
| Perplexity before → after  | Small rise (e.g. 4.95 → 5.03) | Big rise (e.g. ×2): general language damaged   |

All of this is saved in `<out>/comparison.json`, so you can diff runs.

---

## Options

### `personal_finetune_test.py` (training)

| Flag            | Default                                  | Description                                    |
|-----------------|------------------------------------------|------------------------------------------------|
| `--facts`       | built-in personal example                | JSON facts file (see above)                    |
| `--model`       | `HuggingFaceTB/SmolLM2-360M-Instruct`    | Any Hugging Face chat model                    |
| `--epochs`      | `15`                                     | Passes over the data                           |
| `--lr`          | `5e-4`                                   | Learning rate                                  |
| `--rank`        | `16`                                     | LoRA rank (adapter capacity)                   |
| `--threads`     | `0` (torch default)                      | CPU threads                                    |
| `--out`         | `lora-personal`                          | Output folder                                  |
| `--interactive` | off                                      | Chat with the model after training             |

### `demo.py` (chat)

| Flag           | Default         | Description                                     |
|----------------|-----------------|-------------------------------------------------|
| `--adapter`    | `lora-personal` | Folder created by training                      |
| `--base-model` | from adapter    | Override the base model                         |
| `--compare`    | off             | Print base and tuned answers for every question |
| `--ask`        | –               | Ask one question and exit                       |

---

## Limitations (read this before you ship it)

This repo is a **learning tool and demo**, not a production customer-support bot. These are real results from the bike-shop example:

```
[paraphrase] What's your address?
  after : The address is 0800 000 000.                         <- mixed up with the phone number

[paraphrase] How much is an e-bike rental for a day?
  after : An e-bike rental costs 15 EUR per day ...            <- 15 is the city-bike price; e-bikes are 30

> Are you open on Sunday?
  tuned: Yes.                                                  <- the training data says "closed on Sundays"
```

- **Small models mix up facts.** A 360M model memorises the exact questions well but can blend facts when the wording changes. Adding several phrasings per fact helps, and so does a larger base model (`--model HuggingFaceTB/SmolLM2-1.7B-Instruct`, which is slower).
- **It never says "I don't know".** Ask about something it was not trained on and it will invent an answer in the same confident tone.
- **Every update means retraining.** If prices change, you edit the JSON and train again.
- **More facts means more drift.** Perplexity rose from 4.95 to 6.04 with the bike-shop data, against 5.03 for the personal example. Watch the control answers.

**For production, use retrieval (RAG) instead of, or as well as, fine-tuning.** Keep your business facts in documents or a database, look up the relevant ones for each question, and put them in the prompt. Facts can then be updated instantly, answers can cite sources, and the model can say "I don't know". Fine-tuning is the better fit for teaching **tone, format and style**. Retrieval is the better fit for **facts that change**.

**Don't put secrets or personal data in the facts file.** Anyone with the adapter file can make the model reveal what it was trained on.

---

## Under the hood

The **[technical guide](docs/TECHNICAL.md)** walks through the code line by line and answers the most common questions:

| Question | Section |
|----------|---------|
| What does `main()` do, step by step? | [Walkthrough](docs/TECHNICAL.md#1-what-main-does-step-by-step) |
| Is this LoRA or QLoRA? How would I switch to QLoRA on a GPU? | [LoRA vs QLoRA](docs/TECHNICAL.md#lora-vs-qlora) |
| What do `--epochs`, `--lr`, `--rank`, `--threads` and `--out` actually do? | [The arguments](docs/TECHNICAL.md#the-arguments) |
| How do I pick good values for them? | [Choosing epochs, lr and rank](docs/TECHNICAL.md#how-to-choose-epochs-lr-and-rank) |
| What is `apply_chat_template` and why does it matter? | [apply_chat_template](docs/TECHNICAL.md#apply_chat_template) |
| Why are prompt labels set to `-100`? | [build_example](docs/TECHNICAL.md#build_example) · [label masking](docs/TECHNICAL.md#the-label-masking-line) |
| Why `torch.tensor([f_ids])` with extra brackets? | [Tensors and the batch dimension](docs/TECHNICAL.md#torchtensorf_ids-tensors-and-the-batch-dimension) |
| Is a tensor the same as an embedding? | [Tensors vs embeddings](docs/TECHNICAL.md#tensors-vs-embeddings) |
| What is perplexity measuring? | [perplexity](docs/TECHNICAL.md#perplexity) |
| How are before/after answers collected? | [run_probes](docs/TECHNICAL.md#run_probes) |
| Is the tokenizer different for each model? | [Tokenizers](docs/TECHNICAL.md#tokenizers-are-model-specific) |

---

## Project layout

```
.
├── personal_finetune_test.py   # train + before/after evaluation
├── demo.py                     # chat with a trained adapter (with base-model comparison)
├── docs/
│   └── TECHNICAL.md            # line-by-line explanation + FAQ
├── examples/
│   └── business_faq.json       # fictional bike-shop facts, paraphrases and controls
├── requirements.txt
└── README.md
```

Trained adapters (`lora-*/`) are git-ignored. Share them separately, for example on the Hugging Face Hub.

## License

Add your license of choice (e.g. MIT). Note that the base model has its own license (SmolLM2 is Apache-2.0).
