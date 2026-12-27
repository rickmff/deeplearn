import importlib
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

# File names that start with a number cannot use the normal "import" statement
llm = importlib.import_module("07_simple_llm")

TEXT_FILE = Path(__file__).with_name("data") / "dom_casmurro.txt"
CHECKPOINT_FILE = Path(__file__).with_name("llm.pt")

batch_size = 32
max_steps = 2000  # With 4000 steps, the model started to memorize the book
eval_every = 250
eval_batches = 40
learning_rate = 1e-3
min_learning_rate = 1e-4
warmup_steps = 100

def pick_device():
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"  # Apple Silicon
    return "cpu"

# Pick random pieces of text. The target of each token is the next token
def get_batch(data, block_size, device, generator=None):
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    inputs = torch.stack([data[s:s + block_size] for s in starts])
    targets = torch.stack([data[s + 1:s + block_size + 1] for s in starts])
    return inputs.to(device), targets.to(device)

# Average loss over the same batches every time, so the results are comparable
@torch.no_grad()
def evaluate(model, data, device):
    model.eval()
    generator = torch.Generator().manual_seed(0)
    losses = [model(*get_batch(data, model.config.block_size, device, generator))[1].item()
              for _ in range(eval_batches)]
    model.train()
    return sum(losses) / len(losses)

# Warm up slowly, then reduce the learning rate along a cosine curve
def get_learning_rate(step):
    if step < warmup_steps:
        return learning_rate * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_learning_rate + (learning_rate - min_learning_rate) * 0.5 * (1 + math.cos(math.pi * progress))

def main():
    torch.manual_seed(42)
    device = pick_device()

    text = TEXT_FILE.read_text(encoding="utf-8")
    tokenizer = llm.CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text))

    # The model never trains on the last 10% of the book.
    # This shows if it learns the language or only memorizes the text
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    config = llm.Config(vocab_size=len(tokenizer.chars), block_size=128, n_embd=128, n_head=4, n_layer=4)
    model = llm.SimpleLLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print(f"Device: {device}")
    print(f"Text: {len(train_data):,} training and {len(val_data):,} validation characters")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    best_val_loss = float("inf")
    start = time.time()

    for step in range(max_steps + 1):
        if step % eval_every == 0:
            train_loss = evaluate(model, train_data, device)
            val_loss = evaluate(model, val_data, device)
            note = ""

            # Keep only the version that works best on text it has never seen
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({"config": asdict(config), "chars": "".join(tokenizer.chars),
                            "model": model.state_dict()}, CHECKPOINT_FILE)
                note = "  <- saved"
            print(f"Step {step:4d} | train {train_loss:.3f} | val {val_loss:.3f} | {time.time() - start:.0f}s{note}", flush=True)

        if step == max_steps:
            break

        for group in optimizer.param_groups:
            group["lr"] = get_learning_rate(step)

        inputs, targets = get_batch(train_data, config.block_size, device)
        _, loss = model(inputs, targets)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Avoid sudden jumps
        optimizer.step()

    print(f"Best validation loss: {best_val_loss:.3f} (random guess: {math.log(config.vocab_size):.3f})")
    print(f"Saved the model to {CHECKPOINT_FILE.name}")

if __name__ == "__main__":
    main()
