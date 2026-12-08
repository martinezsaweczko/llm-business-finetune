# Technical guide: how the training script works

This document explains what happens inside `personal_finetune_test.py`, step by step. It's written for people who have used the [README](../README.md) and now want to understand the code, or who have one of these common questions:

- [Is this LoRA or QLoRA?](#lora-vs-qlora)
- [What does each argument (`--epochs`, `--lr`, `--rank`, …) do?](#the-arguments)
- [How do I choose those numbers?](#how-to-choose-epochs-lr-and-rank)
- [Is the tokenizer different for each model?](#tokenizers-are-model-specific)
- [Is a tensor the same as an embedding?](#tensors-vs-embeddings)

## Contents

1. [What `main()` does, step by step](#1-what-main-does-step-by-step)
2. [LoRA vs QLoRA](#lora-vs-qlora)
3. [The arguments](#the-arguments)
4. [How to choose epochs, lr and rank](#how-to-choose-epochs-lr-and-rank)
5. [Code deep dives](#code-deep-dives)
   - [`apply_chat_template`](#apply_chat_template)
   - [`build_example`](#build_example)
   - [The label-masking line](#the-label-masking-line)
   - [`torch.tensor([f_ids])`: tensors and the batch dimension](#torchtensorf_ids-tensors-and-the-batch-dimension)
   - [Tensors vs embeddings](#tensors-vs-embeddings)
   - [`perplexity`](#perplexity)
   - [`run_probes`](#run_probes)
6. [Tokenizers are model-specific](#tokenizers-are-model-specific)

---

## 1. What `main()` does, step by step

### 1. Parse arguments and set up

```python
args = ap.parse_args()
torch.set_num_threads(...); torch.manual_seed(0); random.seed(0)
```

This reads the command-line options: model, epochs, learning rate, LoRA rank and output folder. Fixing the random seeds makes runs repeatable, so when you change `--rank` from 16 to 64, any difference comes from that change and not from luck. `--threads` lets you cap CPU use, which helps if your laptop overheats.

### 2. Load the facts

If you pass `--facts`, the script uses your JSON file. That file can be a plain list of `{q, a}` pairs, or an object with `facts`, `paraphrases` and `control` keys (see the README). Otherwise it uses the built-in example list.

### 3. Load the tokenizer and model

```python
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model).float()
```

The tokenizer turns text into token IDs and applies the model's **chat template**. Instruct models were trained on a specific format with special tokens such as `<|im_start|>user ... <|im_end|>`. If your training data doesn't use that format, the model learns something different from what you asked for.

`.float()` forces 32-bit weights. Some models load in bfloat16 by default, which is slow or numerically unstable on older CPUs that have no hardware support for it.

### 4. Record a baseline

```python
before = run_probes(model, tok, facts)
ppl_before = perplexity(model, tok, DRIFT_TEXT)
```

This asks every probe question (trained, paraphrase and control) with **greedy decoding** (`do_sample=False`). Without sampling, the same model gives the same answer every time, so any change you see after training is caused by the training.

It also measures **perplexity** on a neutral paragraph about the water cycle, which shows how "surprised" the model is by ordinary text. Later this number shows whether the model's general language got worse.

### 5. Wrap the model with LoRA

```python
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules="all-linear", task_type="CAUSAL_LM")
model = get_peft_model(model, lora)
```

This is the central idea. The original weights are **frozen**. Next to each linear layer (the attention projections q/k/v/o and the MLP layers), PEFT adds two small matrices, **A** (r×d_in) and **B** (d_out×r). The layer's output becomes:

```
y = W·x + (alpha/r) · B·A·x
```

- **r (rank):** the size of the bottleneck. A rank of 16 means the change to each layer can have at most 16 independent directions, so a bigger rank gives more capacity and more risk of overfitting.
- **lora_alpha:** a scaling factor. Setting it to 2×r is a common convention.
- **lora_dropout:** a little regularisation.
- **B starts at zero,** so at the start the adapted model behaves exactly like the original.

`print_trainable_parameters()` shows that only about 2% of the parameters are trainable (8.7M of 370M for SmolLM2-360M). That's why this fits on a laptop CPU: gradients and optimizer state are only needed for those small matrices.

### 6. Build the training examples

For each fact, `build_example(tok, q, a)` builds the token IDs and sets the labels to `-100` for every prompt token. PyTorch's cross-entropy ignores `-100`, so only the answer tokens produce a loss. The model learns "after this question, say this answer", and isn't trained to predict your questions. See the [deep dive](#build_example) for details.

### 7. Set up the optimizer

```python
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4)
```

The optimizer gets **only the LoRA parameters**. The learning rate is higher than you'd use for full fine-tuning (which is typically around 1e-5), because LoRA adapters are small and start from zero.

### 8. Run the training loop

```python
for epoch ...:
    random.shuffle(data)
    for ids, labels in data:
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward(); opt.step(); opt.zero_grad()
```

This is a plain loop with a **batch size of 1**, so no padding logic is needed. For each example:

- The forward pass passes `labels`, and Hugging Face computes the next-token cross-entropy internally, shifting the labels by one position.
- `backward()` computes gradients, but only for the LoRA matrices because the rest is frozen.
- `step()` updates them, and `zero_grad()` clears the gradients for the next example.

Shuffling each epoch stops the model from learning the order of the facts. The printed loss should fall towards about 0.0x. When it reaches near zero, the model has memorised the answers.

### 9. Measure again and compare

The same probes and perplexity measurement run again, and the before and after answers are printed side by side. The README's [Reading the results](../README.md#reading-the-results) section explains how to read the three groups.

### 10. Save the results

```python
model.save_pretrained(args.out)
```

This saves **only the adapter** (about 34 MB), not the full model. To load it later (this is what `demo.py` does):

```python
base = AutoModelForCausalLM.from_pretrained(model_id)
model = PeftModel.from_pretrained(base, "lora-personal")
```

`comparison.json` stores the settings and all answers, so you can compare runs.

### 11. Interactive mode (optional)

With `--interactive`, the script starts a simple question loop. A question starting with `base:` runs inside `model.disable_adapter()`, which temporarily turns off the LoRA matrices. That gives you the original model from the same object, without reloading it, so you can compare both answers to the same question straight away.

---

## LoRA vs QLoRA

This script is **plain LoRA**, not QLoRA.

|                    | This script (LoRA)  | QLoRA                                  |
|--------------------|---------------------|----------------------------------------|
| Base model weights | fp32, frozen        | Quantized to 4-bit (NF4), frozen       |
| Adapters           | fp32 LoRA matrices  | LoRA matrices in bf16/fp16             |
| Extras             | None                | Double quantization, paged optimizers  |
| Library            | `peft`              | `peft` + `bitsandbytes`                |
| Hardware           | Runs on CPU         | Effectively needs a CUDA GPU           |

QLoRA is still LoRA. The only difference is that the frozen base model is stored in 4-bit to save memory. It exists so you can fine-tune something like a 7B–70B model on a single GPU.

It isn't worth using here, for two reasons:

1. bitsandbytes 4-bit quantization is built for CUDA. Its CPU support is limited, and you'd gain little from it.
2. A 360M model in fp32 is only about 1.4 GB, which already fits in RAM. Quantization would save memory you don't need to save, and it would cost speed and some precision.

If you later try this on a machine with an NVIDIA GPU and a larger model such as Llama or Qwen at 7B, switching to QLoRA only changes how the model is loaded:

```python
from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16,
                         bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora)   # same LoRA config as before
```

The rest of the script stays the same, except that you'd move the tensors to the GPU.

---

## The arguments

### `--epochs` (default 15)

One epoch is one full pass over all your facts. With 6 facts and a batch size of 1, each epoch is 6 training steps, so 15 epochs means 90 weight updates.

- **Too few:** the loss stays high and the model still gives its original answers, or wrong ones.
- **Too many:** the loss falls to about 0.00, and the model starts repeating your answers to unrelated questions or gets worse on the control questions. The neutral-text perplexity also rises.
- **Tuning:** watch the printed loss. Below roughly 0.1, it has memorised the answers. Try 5, 15 and 40 to see underfitting, a good fit and overfitting. Fewer facts need more epochs, because each epoch has fewer steps.

### `--lr`, the learning rate (default 5e-4)

How large a step the optimizer takes each update. Roughly: *new weight = weight − lr × (gradient, adjusted by AdamW)*.

- **Too high, around 1e-2:** the loss jumps around or becomes `nan`, and the model can collapse into nonsense.
- **Too low, around 1e-5:** the loss barely moves, and you need many more epochs.
- **Interaction with epochs:** a higher lr with fewer epochs can reach a similar result to a lower lr with more epochs. For LoRA, values between 1e-4 and 1e-3 are typical. Full fine-tuning uses much smaller ones, around 1e-5, because it changes all the weights.

### `--rank`, the LoRA rank r (default 16)

The size of the bottleneck in each adapter, B·A. It controls how much the adapter can learn.

- **Small, 4–8:** fewer parameters, faster, less able to memorise, and usually less damage to general ability.
- **Large, 64 or more:** more capacity, more parameters, and more risk of overfitting.
- In the script, `lora_alpha = 2 × rank`, which keeps the effective scaling (alpha/r) at 2 whatever rank you choose. That way changing the rank mostly changes capacity, not the effective learning rate.
- **Tuning:** for a handful of facts, even r=4 or r=8 is usually enough. It's an interesting experiment to see whether r=4 memorises as well as r=64 does.

### `--threads` (default 0, meaning PyTorch decides)

The number of CPU threads PyTorch uses for matrix operations (`torch.set_num_threads`). **It doesn't change the results**, only speed and heat.

- `0`: PyTorch normally uses all the physical cores.
- Set it lower, for example to 2, if the machine overheats, throttles, or you want to keep using it while it trains.
- Setting it above the number of physical cores rarely helps, and hyperthreads often add nothing for this kind of work. Check with `nproc` or `lscpu`.

### `--out` (default `lora-personal`)

The folder where results are saved:

- `adapter_model.safetensors`: only the LoRA weights
- `adapter_config.json`: the rank, alpha, target modules and base model name
- `comparison.json`: the settings for that run, every before/after answer, and both perplexity values

A run **overwrites** the folder if it already exists. When you compare experiments, give each run its own folder:

```bash
python personal_finetune_test.py --rank 4  --out run-r4
python personal_finetune_test.py --rank 64 --out run-r64
python personal_finetune_test.py --epochs 40 --lr 1e-3 --out run-overfit
```

Then you can diff the `comparison.json` files to see how each setting changed the answers.

### How they relate

```
EPOCHS = how long you train          (how many times you read the notes)
LR     = how hard each step pushes   (how strongly you underline)
RANK   = how much the adapter holds  (how big the notebook is)
```

Epochs, lr and rank together decide how strongly the model changes. Raising any of them pushes towards more memorisation and more side effects (forgetting other things). Change one at a time. `threads` and `out` don't affect what the model learns.

---

## How to choose epochs, lr and rank

Choose them by measuring the results, not by guessing. Decide what "good" means, try a few settings, and keep whichever scores best.

### 1. Define a score first

Judging by eye doesn't scale. Turn it into numbers you can compare between runs:

- **Fact accuracy on paraphrases:** the share of reworded questions whose answer contains the right fact. A simple check like `"Rex" in answer` is enough. Use paraphrases the model **never saw in training**, because those show real learning rather than memorisation.
- **Damage:** how much the neutral-text perplexity rose, plus whether the control answers are still correct.

A good run has high paraphrase accuracy with a small rise in perplexity. Without a held-out set, every setting looks great, because the model can just memorise the training questions.

### 2. Start from known-good defaults

For LoRA on a small model with a few dozen facts:

| Setting | Start | Sensible range |
|---------|-------|----------------|
| lr      | 5e-4  | 1e-4 – 1e-3    |
| rank    | 8     | 4 – 32         |
| epochs  | 15    | 5 – 40         |

### 3. Tune in order of impact, one setting at a time

1. **Learning rate first.** It matters most. Run 1e-4, 3e-4, 1e-3 and 3e-3 with the other settings fixed. Steps like these, each about 3× apart, cover the range well with only a few runs. Throw out any run where the loss jumps around or becomes `nan`, then keep the best of the stable ones.
2. **Then epochs, without extra runs.** Evaluate after every epoch of a single longer run (say 40 epochs) and note the epoch where paraphrase accuracy peaks or the damage starts climbing. That's your epoch count. This approach is called **early stopping**, and it saves a lot of compute.
3. **Rank last.** It usually matters least. Compare 4, 16 and 64. Prefer the smallest rank that scores as well as the larger ones, since it's cheaper and less likely to overfit.

### 4. Use the loss curve to diagnose problems

| What you see                                | Likely cause                                                             |
|---------------------------------------------|--------------------------------------------------------------------------|
| Loss barely drops                           | lr too low or too few epochs                                             |
| Loss jumps around or explodes               | lr too high                                                              |
| Training loss near 0 but paraphrases wrong  | Memorised the exact wording. More epochs won't fix it; better data will  |
| Facts right but control answers broken      | Too much training. Lower lr, epochs or rank                              |

### 5. The data matters more than the numbers

At this scale, data usually beats tuning. Writing 3–5 different phrasings for each fact, and adding facts in statement form ("Our shop is closed on Sundays."), improves paraphrase accuracy more than any lr or rank change will.

### 6. Keep runs comparable

Fix the seed (the script does), and give each run its own `--out` folder. Small models are noisy, so if two settings score close together, run each with two or three different seeds before deciding one is better.

---

## Code deep dives

### `apply_chat_template`

`apply_chat_template` turns a list of chat messages into **the exact text format the model was trained on**, and optionally tokenizes it as well.

You think in messages:

```python
messages = [
    {"role": "user", "content": "What is my dog's name?"},
    {"role": "assistant", "content": "Your dog is called Rex."},
]
```

The model only ever sees one long string of tokens. During instruction tuning, each model family learned a particular way of marking who is speaking, using special tokens. If you format it differently, the model gets confused, a bit like sending SQL to a database that expects a different dialect.

**SmolLM2 / Qwen (ChatML style):**

```
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is my dog's name?<|im_end|>
<|im_start|>assistant
Your dog is called Rex.<|im_end|>
```

**Llama 3:**

```
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

What is my dog's name?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

Your dog is called Rex.<|eot_id|>
```

It's the same function call with the same messages, but the output is model-specific. That's why the script works with any instruct model without code changes.

**Where the format comes from:** each tokenizer ships with a Jinja2 template, stored in `tokenizer_config.json` (under `"chat_template"`) or in a `chat_template.jinja` file in the model repository. `apply_chat_template` renders that template with your messages. You can look at it with `print(tok.chat_template)`. It contains logic such as "if there's no system message, insert the default one", which is where SmolLM2's automatic system prompt comes from.

| Parameter                     | What it does                                                                 |
|-------------------------------|------------------------------------------------------------------------------|
| `tokenize=False`              | Returns the formatted string (this is how the script uses it)                |
| `tokenize=True` (the default) | Returns token IDs directly                                                    |
| `add_generation_prompt=True`  | Adds the opening of an assistant turn (`<\|im_start\|>assistant`) at the end, so the model knows it's its turn to speak |
| `return_tensors="pt"`         | With `tokenize=True`, returns PyTorch tensors                                 |

`add_generation_prompt` is the important one:

```
add_generation_prompt=False            add_generation_prompt=True
...<|im_start|>user                    ...<|im_start|>user
What is my dog's name?<|im_end|>       What is my dog's name?<|im_end|>
                                       <|im_start|>assistant
                                       ▲ model continues from here
```

How the script uses it:

- `prompt_text()` uses `add_generation_prompt=True`, giving the question plus the start of the assistant turn. That's used for generation and for measuring the prompt length to mask.
- `build_example()` passes the full conversation including the answer, with no generation prompt. That's the training text.

Because the first is a prefix of the second, `len(p_ids)` tells you exactly where the answer begins. That's what makes the `-100` masking work.

Try it:

```python
msgs = [{"role": "user", "content": "hi"}]
print(tok.apply_chat_template(msgs, tokenize=False))
print("-----")
print(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
```

### `build_example`

```python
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
```

It turns one question/answer pair into a single training example. Its job is to make the model learn **only to produce the answer**, not to predict the question. Using `q = "What is my dog's name?"` and `a = "Your dog is called Rex."`:

**1. Build the prompt text.** `prompt_text` applies the chat template to the user message only, with `add_generation_prompt=True`. For SmolLM2:

```
<|im_start|>system
You are a helpful AI assistant named SmolLM...<|im_end|>
<|im_start|>user
What is my dog's name?<|im_end|>
<|im_start|>assistant
```

It stops exactly where the model should start answering.

**2. Build the full conversation text.** This is the same text, plus the answer and the end-of-turn marker:

```
...<|im_start|>assistant
Your dog is called Rex.<|im_end|>
```

`tokenize=False` returns a string rather than IDs, so the next step can tokenize both strings the same way.

**3. Tokenize both.** `add_special_tokens=False` stops the tokenizer from adding an extra beginning-of-sequence token, because the template already contains all the special tokens it needs. Because `full` starts with `prompt`, `f_ids` starts with the same IDs as `p_ids`. With SmolLM2, the prompt for this question is 37 tokens and the full conversation is 45, so 8 tokens are answer plus end marker.

**4. Build the labels.** See [the next section](#the-label-masking-line).

**5. Return tensors.** See [`torch.tensor([f_ids])`](#torchtensorf_ids-tensors-and-the-batch-dimension).

**Why not train on everything?** You could just use `labels = f_ids`. The model would then also be trained to produce the system prompt and the questions. With a small dataset, much of the effort would go into memorising boilerplate that's identical in every example. That can also teach odd habits, such as starting to write a user turn. Masking the prompt puts all the learning into the answers.

**Caveat:** the code assumes the prompt's tokens are an exact prefix of the full text's tokens. With chat templates that's almost always true, because the split falls right after a special token and a newline. If a tokenizer merged characters across that boundary, the mask could be off by one token. If you switch models, check it with:

```python
assert f_ids[:len(p_ids)] == p_ids
```

### The label-masking line

```python
labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
```

This builds a list with one label per token: "ignore" for every prompt token, and the real token ID for every answer token.

**The Python syntax:**

- `[-100] * len(p_ids)`: multiplying a list repeats it. `[-100] * 4` gives `[-100, -100, -100, -100]`.
- `f_ids[len(p_ids):]`: a slice from position `len(p_ids)` to the end, which is the answer tokens.
- `+` joins the two lists, so the result has exactly `len(f_ids)` elements, one label for each input token.

**A toy example** with small numbers as token IDs:

```python
p_ids = [1, 2, 3, 4]                # <|im_start|> user  "dog?"  <|im_start|>assistant
f_ids = [1, 2, 3, 4, 50, 51, 52, 9] # same 4 tokens + "Your" "dog" "Rex" <|im_end|>

labels = [-100, -100, -100, -100, 50, 51, 52, 9]
```

```
position : 0     1     2     3     4    5    6    7
input    : 1     2     3     4     50   51   52   9
labels   : -100  -100  -100  -100  50   51   52   9
           └──── prompt: ignored ─┘ └─ answer: learned ─┘
```

**How the model uses it: the shift.** A causal language model predicts the *next* token. Inside `model(input_ids=..., labels=...)`, Hugging Face shifts the labels left by one, so the output at each position is compared with the label at the following position:

```
model sees up to pos | should predict | label used | counts?
---------------------|----------------|------------|--------
0                    | token at pos 1 | -100       | no
1                    | token at pos 2 | -100       | no
2                    | token at pos 3 | -100       | no
3  (assistant start) | "Your"  (50)   | 50         | YES
4  "Your"            | "dog"   (51)   | 51         | YES
5  "dog"             | "Rex"   (52)   | 52         | YES
6  "Rex"             | <|im_end|> (9) | 9          | YES
7  <|im_end|>        | (nothing)      | dropped    | —
```

You don't shift anything yourself. Labels are written aligned with `input_ids`, and the model does the shift internally. The last prompt position (3, the start of the assistant turn) is the one that learns to produce the first word of the answer.

Including `<|im_end|>` in the labels matters, because it teaches the model to **stop** after the answer instead of rambling on.

**Why `-100` specifically.** PyTorch's `CrossEntropyLoss` has `ignore_index=-100` by default. Positions with that label add nothing to the loss, are left out of the average, and produce no gradient. Any other negative number would cause an error.

| `labels =`                                 | The model learns to                                    |
|--------------------------------------------|--------------------------------------------------------|
| `[-100]*len(p_ids) + f_ids[len(p_ids):]`   | produce only the answer (what we want)                 |
| `f_ids` (no mask)                          | also reproduce the system prompt and the question     |
| `[-100]*len(f_ids)`                        | nothing: the loss is empty and the result is `nan`     |

In short: the prompt is context to read, the answer is text to learn, and this line tells the model which is which.

### `torch.tensor([f_ids])`: tensors and the batch dimension

```python
return torch.tensor([f_ids]), torch.tensor([labels])
```

This converts the two Python lists into PyTorch tensors shaped the way the model expects. The important detail is the **extra pair of square brackets**.

A **tensor** is PyTorch's array type, like a NumPy array, with extra features: it can live on a GPU and it can track gradients. Models only accept tensors, never plain Python lists.

```python
torch.tensor(f_ids).shape     # torch.Size([8])      -> 1-D: just a sequence
torch.tensor([f_ids]).shape   # torch.Size([1, 8])   -> 2-D: a batch of 1 sequence
```

Hugging Face models always expect input shaped as `(batch_size, sequence_length)`:

```
            sequence_length = 8
           ┌───────────────────────────┐
batch = 1  │ 1  2  3  4  50  51  52  9 │
           └───────────────────────────┘
```

Even with one example you still need that batch dimension. Without it, the model treats your 8 tokens as 8 separate sequences of length 1, or fails with a shape error. The labels must have exactly the same shape, because each label lines up with one input position.

**Data type:** because the lists contain integers, PyTorch creates `int64` tensors (`torch.long`). `input_ids` are used as row numbers in the embedding table and `labels` are class indices for cross-entropy, so both must be integers. The `-100` values fit in the same tensor.

**The return value** is a tuple, which is why the training loop can unpack it directly: `for ids, labels in data:`.

**Why batch size 1 keeps things simple.** With a bigger batch, every row must be the same length. Examples have different lengths, so you would need to pad the shorter ones, add an `attention_mask` so the model ignores the padding, and set the padded label positions to `-100` too:

```
batch = 2  │ 1  2  3  4  50  51  52  9  │
           │ 1  2  3  4  60  9  PAD PAD │   <- needs padding + mask
```

One example at a time avoids all of that. It's a bit slower per epoch, but with a handful of facts the difference is negligible, and the code is much easier to follow.

### Tensors vs embeddings

They're related, but they're different kinds of thing:

- A **tensor** is a container: a multi-dimensional array of numbers. It says nothing about what the numbers mean.
- An **embedding** is a meaning: a vector of numbers that represents something, such as a token, a word or a sentence. Embeddings are *stored in* tensors.

A database comparison: a tensor is like a table structure, and an embedding is a specific kind of data you keep in that table.

```python
ids = torch.tensor([f_ids])          # shape (1, 8), int64   -> token IDs, NOT embeddings

emb_table = model.get_input_embeddings().weight
emb_table.shape    # (49152, 960) for SmolLM2-360M: one row per token in the vocabulary

vectors = model.get_input_embeddings()(ids)
vectors.shape      # (1, 8, 960), float32   -> these ARE embeddings
```

```
ids (1, 8) integers        embedding table (49152, 960)        embeddings (1, 8, 960) floats
[ 1  2  3 ... 9 ]   ──►   row 1 → [0.12, -0.53, ..., 0.07]  ──►  one 960-number vector
                          row 2 → [...]                           per token
```

| Tensor                        | Shape (example)            | Is it an embedding?                                      |
|-------------------------------|----------------------------|----------------------------------------------------------|
| `input_ids`                   | (1, 8) ints                | No, just IDs                                             |
| `labels`                      | (1, 8) ints                | No, target IDs                                           |
| Embedding table weights       | (49152, 960)               | It's the lookup table that holds the token embeddings    |
| Token vectors after lookup    | (1, 8, 960)                | Yes                                                      |
| Hidden states between layers  | (1, 8, 960)                | Context-aware representations ("contextual embeddings")  |
| LoRA matrices A and B         | e.g. (16, 960), (960, 16)  | No, weights                                              |
| The loss                      | () a single number         | No                                                       |

Every embedding is a tensor, but most tensors aren't embeddings. "Tensor" describes the shape of the data, and "embedding" describes what the data represents.

### `perplexity`

```python
@torch.no_grad()
def perplexity(model, tok, text):
    model.eval()
    ids = tok(text, return_tensors="pt")["input_ids"]
    return torch.exp(model(input_ids=ids, labels=ids).loss).item()
```

This measures **how surprised the model is by a piece of text**. The script uses it as a "did I break the model?" check before and after training.

- `@torch.no_grad()` turns off gradient tracking, because you're only measuring. That saves memory and time.
- `model.eval()` disables dropout, including the LoRA dropout of 0.05. Without it, measurements would vary slightly from call to call.
- `tok(text, return_tensors="pt")` tokenizes the neutral paragraph straight into a `(1, N)` tensor. No chat template is used, because this tests plain language ability.
- `model(input_ids=ids, labels=ids).loss`: here the labels equal the inputs, with no `-100` mask. The loss is the average cross-entropy over all tokens, `average of −log P(correct next token)`. A probability of 0.9 adds 0.105, and a probability of 0.01 adds 4.6.
- `torch.exp(...).item()`: perplexity = e^loss. `.item()` turns the single-value tensor into a plain Python float.

Perplexity is roughly "how many equally likely options the model is choosing between at each token":

| Perplexity | Meaning                                                          |
|------------|------------------------------------------------------------------|
| 1          | Perfect: the model was certain of every token and right          |
| ~5–20      | A good model reading normal English                              |
| 100        | As confused as picking from 100 equally likely tokens            |
| 49152      | Random guessing over SmolLM2's whole vocabulary                  |

**Why it matters:** teaching the model a few facts risks pushing the weights so hard that it gets worse at ordinary language (**catastrophic forgetting**). The training loss tells you how well the model learned your facts. Perplexity on unrelated text tells you what it lost along the way. You want the first to go down while the second barely moves:

```
Perplexity on neutral text: 4.95 -> 5.03     fine, small side effect   (personal example)
Perplexity on neutral text: 4.95 -> 6.04     noticeable drift          (bike-shop example)
Perplexity on neutral text: 4.95 -> 20+      model damaged, train less
```

**Limitations:**

- One short paragraph is a noisy measure. For more reliable numbers, average over several paragraphs on different topics.
- Compare it only with itself. Perplexity depends on the tokenizer, so you can't compare numbers between SmolLM2 and Qwen. Only compare before and after for the same model.
- It isn't the whole picture. A model can keep its perplexity and still answer the control questions worse, which is why the script checks both.

### `run_probes`

```python
def run_probes(model, tok, facts):
    probes = (
        [("trained", f["q"]) for f in facts]
        + [("paraphrase", q) for q in PARAPHRASES]
        + [("control", q) for q in CONTROL]
    )
    return [{"group": g, "q": q, "answer": ask(model, tok, q)} for g, q in probes]
```

`run_probes` is the script's **test suite**. It builds a list of questions, each tagged with its group, asks the model every one, and returns the answers in a structured form. It's called once before training and once after.

**Part 1** joins three list comprehensions with `+`, each creating `(group, question)` tuples. Only the question `f["q"]` is kept from each fact, because you want to see what the model says on its own. The outer parentheses only let the expression span several lines. The result is one flat list:

```python
[
  ("trained",    "What is my name?"),
  ...
  ("paraphrase", "Tell me who I am."),
  ...
  ("control",    "What is the capital of France?"),
]
```

**Part 2** asks each question (greedy decoding, so the result is repeatable) and builds a dict per result:

```python
[
  {"group": "trained", "q": "What is my dog's name?", "answer": "Your dog is called Rex."},
  {"group": "control", "q": "What is 12 times 7?",    "answer": "12 times 7 is 84."},
  ...
]
```

It's equivalent to:

```python
results = []
for g, q in probes:
    results.append({"group": g, "q": q, "answer": ask(model, tok, q)})
return results
```

| Group        | Question it answers                              | Good result after training             |
|--------------|--------------------------------------------------|----------------------------------------|
| `trained`    | Did it memorise the exact training questions?    | Correct answers                        |
| `paraphrase` | Did it learn the fact, or only the wording?      | Correct answers (the hard part)        |
| `control`    | Did training break anything else?                | Same quality as before                 |

Because `run_probes` returns the same questions in the same order every time, `main()` can pair the two runs with `zip(before, after)`. The dicts are also saved to `comparison.json`. If you add automatic scoring, the `group` field is what you'd group by, for example "paraphrase accuracy: 3/5".

---

## Tokenizers are model-specific

In general **each model family has its own tokenizer**, and you must always use the one that was trained with the model. That's why the script loads both from the same `args.model`.

**Why it has to match:** the model never sees text, only integer IDs. Its first layer is an embedding table indexed by those IDs. Row 1234 holds whatever token 1234 was in *its* tokenizer's vocabulary. If you feed IDs from a different tokenizer, ID 1234 means something else and the model reads garbage. It won't raise an error, it just produces nonsense, which makes the mistake hard to spot.

**What differs between tokenizers:**

- **Algorithm.** Most current models use byte-level BPE (GPT-2, Llama 3, Qwen, SmolLM2). Others use SentencePiece, with Unigram or BPE (T5, Gemma, the older Llama 2). BERT uses WordPiece.
- **Vocabulary size.** SmolLM2 has 49,152 tokens, Llama 3 about 128k, Qwen2.5 about 151k and Gemma about 256k. A bigger vocabulary means fewer tokens per sentence, especially for non-English text and code. The cost is a bigger embedding table: in a tiny model, a large part of all the parameters can be just that table.
- **Merges** (how words get split). "Barcelona" might be one token in one tokenizer and `Bar` + `cel` + `ona` in another. Tokenizers trained mostly on English text split Spanish and Catalan into more pieces, which makes them slower and somewhat worse at those languages.
- **Special tokens:** beginning/end-of-sequence markers, padding, and chat markers. SmolLM2 and Qwen use `<|im_start|>` / `<|im_end|>` (ChatML). Llama 3 uses `<|start_header_id|>`, `<|eot_id|>` and similar. Gemma uses `<start_of_turn>`.
- **Chat template:** see [`apply_chat_template`](#apply_chat_template). It decides how roles are laid out, and whether a default system prompt is added (SmolLM2 adds one automatically).

**When tokenizers are shared:** models in the same family usually share one. SmolLM2-135M, 360M and 1.7B use the same tokenizer, and so do all the Qwen2.5 sizes. That's why you can switch between sizes of the same family with `--model`. The **adapter** is a different matter: it only fits the exact model it was trained on, because the matrix shapes depend on the model's hidden size.

You can see the differences yourself:

```python
from transformers import AutoTokenizer

text = "My dog Rex lives in Barcelona and loves paella."
for m in ["HuggingFaceTB/SmolLM2-360M-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"]:
    tok = AutoTokenizer.from_pretrained(m)
    ids = tok(text)["input_ids"]
    print(m, len(tok), len(ids))
    print("  ", tok.convert_ids_to_tokens(ids))
    print("  ", tok.apply_chat_template([{"role": "user", "content": "hi"}],
                                        tokenize=False, add_generation_prompt=True))
```

This prints the vocabulary size, the number of tokens the sentence takes, how each word gets split, and the raw chat format. The `Ġ` you'll see at the start of some tokens is how byte-level BPE marks a leading space.
