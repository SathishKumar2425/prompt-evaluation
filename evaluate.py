"""
Prompt evaluation: three prompt styles, one small local model, one fixed test set.

Practice project. The question is not "is this model good" but "which prompt
should I ship, and how would I know". Everything runs locally with
flan-t5-small - no API key, no cost - on a hand-written set of 40 product
reviews (20 positive, 20 negative, including deliberately tricky ones).

Prompts compared
  A) zero-shot          - task instruction only
  B) few-shot           - four labelled examples in the prompt
  C) few-shot + format  - same examples, plus "answer with exactly one word"

Scored by exact match after parsing, with unparseable outputs counted
separately: a prompt that produces junk 30% of the time is not 90% accurate.

Run:  python evaluate.py
"""

import json
import re
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "google/flan-t5-small"
DATA_PATH = "data.json"
LABELS = ["positive", "negative"]
MAX_NEW_TOKENS = 8
BATCH_SIZE = 8

ZERO_SHOT = (
    "Is the sentiment of this review positive or negative?\n"
    "Review: {text}\nAnswer:"
)

FEW_SHOT = """Is the sentiment of this review positive or negative?

Review: The battery lasts all week and it charges fast.
Answer: positive

Review: It broke after two days and support ignored me.
Answer: negative

Review: Exactly what I needed, very happy with it.
Answer: positive

Review: Waste of money, the app never connects.
Answer: negative

Review: {text}
Answer:"""

FORMATTED = FEW_SHOT.replace(
    "Review: {text}\nAnswer:",
    "Review: {text}\nAnswer with exactly one word, positive or negative:",
)


def parse_label(output):
    """Pull a label out of the raw generation. None means unusable output."""
    text = output.strip().lower()
    # "positive" before "negative" would misfire on "not positive"; check the
    # first label that actually appears instead.
    match = re.search(r"\b(positive|negative)\b", text)
    return match.group(1) if match else None


def generate_all(model, tokenizer, prompts):
    outputs = []
    for start in range(0, len(prompts), BATCH_SIZE):
        batch = prompts[start:start + BATCH_SIZE]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
        outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return outputs


def run_variant(model, tokenizer, items, template, name):
    prompts = [template.format(text=item["text"]) for item in items]
    start = time.time()
    raw = generate_all(model, tokenizer, prompts)
    elapsed = time.time() - start

    correct, invalid = 0, 0
    per_class = {label: {"correct": 0, "total": 0} for label in LABELS}
    per_kind = {}
    mistakes = []
    for item, output in zip(items, raw):
        predicted = parse_label(output)
        per_class[item["label"]]["total"] += 1
        kind = item.get("kind", "clear")
        per_kind.setdefault(kind, {"correct": 0, "total": 0})["total"] += 1
        if predicted is None:
            invalid += 1
            mistakes.append((item["text"][:46], item["label"], "INVALID", output.strip()[:28]))
        elif predicted == item["label"]:
            correct += 1
            per_class[item["label"]]["correct"] += 1
            per_kind[kind]["correct"] += 1
        else:
            mistakes.append((item["text"][:46], item["label"], predicted, output.strip()[:28]))

    n = len(items)
    print(f"\n=== {name} ===")
    print(f"accuracy {correct / n:.3f} ({correct}/{n})  invalid {invalid}/{n}  "
          f"time {elapsed:.1f}s ({elapsed / n * 1000:.0f} ms/item)")
    print("  per class: " + "  ".join(
        f"{label} {v['correct']}/{v['total']}" for label, v in per_class.items()))
    print("  by difficulty: " + "  ".join(
        f"{k} {v['correct']}/{v['total']}" for k, v in sorted(per_kind.items())))
    if mistakes:
        print("  sample mistakes:")
        for text, gold, pred, raw_out in mistakes[:3]:
            print(f"    {text!r}: gold={gold} predicted={pred} raw={raw_out!r}")
    return {"name": name, "accuracy": correct / n, "invalid": invalid / n,
            "seconds": elapsed, "per_class": per_class}


def main():
    items = json.load(open(DATA_PATH))
    pos = sum(1 for i in items if i["label"] == "positive")
    kinds = {}
    for i in items:
        kinds[i.get("kind", "clear")] = kinds.get(i.get("kind", "clear"), 0) + 1
    print(f"{len(items)} reviews ({pos} positive, {len(items) - pos} negative)")
    print("by difficulty: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.eval()
    print(f"Model: {MODEL_NAME}")

    results = [
        run_variant(model, tokenizer, items, ZERO_SHOT, "A) zero-shot"),
        run_variant(model, tokenizer, items, FEW_SHOT, "B) few-shot (4 examples)"),
        run_variant(model, tokenizer, items, FORMATTED, "C) few-shot + one-word format"),
    ]

    print("\n=== Summary ===")
    print(f"{'Prompt':32s} {'Accuracy':>9s} {'Invalid':>8s} {'ms/item':>8s}")
    for r in results:
        print(f"{r['name']:32s} {r['accuracy']:9.3f} {r['invalid']:8.3f} "
              f"{r['seconds'] / len(items) * 1000:8.0f}")
    best = max(results, key=lambda r: (r["accuracy"], -r["invalid"]))
    print(f"\nBest: {best['name']}")


if __name__ == "__main__":
    main()
