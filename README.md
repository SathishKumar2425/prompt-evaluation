# Prompt Evaluation with a Small Local LLM

Which prompt should you ship, and how would you know? This project runs three prompt styles against one small model on a fixed test set, scores them the same way, and reports what the scores actually mean.

Everything runs locally with `google/flan-t5-small` - no API key, no cost, about 10 seconds per full evaluation.

## The task

Binary sentiment classification over 40 hand-written product reviews (20 positive, 20 negative). The set is deliberately mixed in difficulty:

- **21 clear** reviews ("Battery dies in two hours, completely useless for travel.")
- **16 mixed** reviews where the verdict is the overall one, not the last clause ("Arrived late, but the product was worth the wait.")
- **3 sarcastic** reviews ("Great, another gadget that needs its own cable.")

## Prompts compared

| | Prompt | Description |
|---|---|---|
| A | Zero-shot | Task instruction only |
| B | Few-shot | Same instruction plus four labelled examples |
| C | Few-shot + format | Same as B, plus "answer with exactly one word, positive or negative" |

## Results (real run)

| Prompt | Accuracy | Invalid outputs | ms/item |
|---|---|---|---|
| A) zero-shot | 0.875 (35/40) | 0/40 | 21 |
| B) few-shot (4 examples) | 0.875 (35/40) | 0/40 | 51 |
| C) few-shot + one-word format | 0.875 (35/40) | 0/40 | 61 |

**All three tie, and that is the finding.** Adding examples and format instructions changed which reviews failed, not how many. Few-shot cost 2.4x the latency for zero accuracy gain on this model.

Accuracy by difficulty, identical across all three prompts:

| Difficulty | Correct |
|---|---|
| clear (21) | 21/21 |
| mixed (16) | 13/16 |
| sarcastic (3) | 1/3 |

The model handles every unambiguous review and fails almost every sarcastic one. These are comprehension failures, not prompt-formatting failures - no phrasing of the instruction fixes "Great, another gadget that needs its own cable."

## The errors, prompt by prompt

Four reviews fool every prompt:

- "I almost returned it. Glad I did not." → predicted **negative** (gold positive): negation over a two-sentence reversal
- "Great, another gadget that needs its own cable." → predicted **positive** (gold negative): sarcasm
- "It works, I suppose, if you enjoy restarting it daily." → predicted **positive** (gold negative): sarcasm
- "The photos look great; the real thing less so." → predicted **positive** (gold negative): the criticism is implicit in a comparison

Each prompt also misses one review the others get:

- A misses "Arrived on time. That is the only good thing I can say." (predicted positive)
- B misses "Cheaper than expected, and it shows." (predicted positive)
- C misses "Slow delivery, but the quality makes up for it." (predicted negative)

## What this demonstrates

1. **A test set with difficulty labels tells you more than one accuracy number.** 0.875 overall hides 100% on clear reviews and 33% on sarcastic ones - the second number is what a real deployment would hit.
2. **Prompt engineering has a ceiling set by the model.** When the failures are comprehension failures, rephrasing the prompt does not help; a better model or a fine-tune does.
3. **Measure the cost of the prompt, not just the score.** Few-shot nearly tripled per-item latency here for no gain.
4. **Parsing is part of the evaluation.** Prompt C returned "Answer: negative" rather than a bare word, which the parser handled - a stricter parser would have scored it as an invalid output and reported a fake drop in accuracy.
5. **Gold labels are a judgment call.** For mixed reviews the label is the overall verdict, and a second annotator could disagree on two or three of them. That ceiling is a property of the dataset, and worth stating rather than hiding.

## Run it

```bash
pip install -r requirements.txt
python evaluate.py
```

First run downloads the model (~300 MB). CPU only, about 10 seconds for all three prompts.

## Repo structure

```
evaluate.py       # three prompt templates, batched generation, scoring, error report
data.json         # 40 labelled reviews with a difficulty tag
STUDY_NOTES.md    # interview questions to answer about this code
requirements.txt
```

## Honest limitations

- **40 hand-written reviews is a toy set.** The numbers are indicative; a real evaluation needs hundreds of items sampled from production traffic.
- **One small model (60M parameters).** A larger model would likely score higher and might respond differently to few-shot prompting - the tie here is a finding about this model, not about prompting in general.
- **Binary sentiment only.** No multi-class or generation tasks, where format instructions usually matter much more.
- **No prompt-variant search.** Three hand-written prompts, not an optimised set; no chain-of-thought or self-consistency comparison.
- **Labels were written by one person**, so the gold set carries that person's reading of the ambiguous cases.
