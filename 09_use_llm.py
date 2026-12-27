import argparse
import importlib
from pathlib import Path

import torch
import torch.nn.functional as F

# File names that start with a number cannot use the normal "import" statement
llm = importlib.import_module("07_simple_llm")

CHECKPOINT_FILE = Path(__file__).with_name("llm.pt")

# Load the model and the tokenizer saved by 08_train_llm.py
def load_model():
    if not CHECKPOINT_FILE.exists():
        raise SystemExit("llm.pt not found. Run 08_train_llm.py first.")

    checkpoint = torch.load(CHECKPOINT_FILE, map_location="cpu", weights_only=True)
    model = llm.SimpleLLM(llm.Config(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, llm.CharTokenizer(checkpoint["chars"])

# Write one token at a time. Each new token becomes part of the next input
@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=300, temperature=0.8, top_k=40, seed=None):
    unknown = sorted(set(prompt) - set(tokenizer.chars))
    if not prompt or unknown:
        raise ValueError(f"Characters not in the vocabulary: {unknown}" if unknown else "The prompt is empty")

    generator = torch.Generator()
    if seed is None:
        generator.seed()  # Different text each time
    else:
        generator.manual_seed(seed)  # Same text each time

    ids = torch.tensor([tokenizer.encode(prompt)])
    for _ in range(max_new_tokens):
        context = ids[:, -model.config.block_size:]  # The model only sees the last tokens
        logits, _ = model(context)
        logits = logits[:, -1]  # Only the last position predicts the next token

        # Low temperature = safer text. High temperature = more creative text
        logits = logits / temperature

        # Ignore everything except the top_k most likely tokens
        threshold = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

        next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1, generator=generator)
        ids = torch.cat([ids, next_id], dim=1)

    return tokenizer.decode(ids[0].tolist())

def main():
    parser = argparse.ArgumentParser(description="Generate text with the trained model")
    parser.add_argument("prompt", nargs="?", default="Capitu")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.tokens < 1 or args.temperature <= 0 or args.top_k < 1:
        parser.error("--tokens, --temperature and --top-k must be greater than zero")

    model, tokenizer = load_model()
    try:
        print(generate(model, tokenizer, args.prompt, args.tokens, args.temperature, args.top_k, args.seed))
    except ValueError as error:
        parser.error(str(error))

if __name__ == "__main__":
    main()
