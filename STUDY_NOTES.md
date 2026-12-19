# Study notes - questions you should be able to answer about this repo

Say the answers out loud. If one feels shaky, open the file named in the question.

1. **Why build a test set before trying prompts?** (`data.json`)
   Without a fixed set and a fixed metric, prompt changes are judged by vibes and each new example silently redefines success. The set is the ruler; the prompt is what you measure with it.

2. **Why tag items by difficulty?** (`data.json`, `evaluate.py`)
   One accuracy number hides where the model fails. Splitting into clear, mixed and sarcastic showed 21/21, 13/16 and 1/3 - so the weakness is sarcasm and negation, which tells you what to fix.

3. **What does it mean that all three prompts scored 0.875?**
   The failures are comprehension failures, not instruction-following failures. When the model misreads sarcasm, better phrasing cannot rescue it - a stronger model or fine-tuning can.

4. **When does few-shot prompting usually help, and why did it not here?**
   It helps when the task format is unfamiliar or the label space is subtle. Binary sentiment with an explicit instruction is already understood, so examples added cost (51 ms vs 21 ms per item) without information.

5. **What is the difference between accuracy and invalid-output rate?** (`run_variant`)
   Accuracy counts correct labels among all items. Invalid rate counts outputs that could not be parsed at all. A prompt can look accurate while silently producing unusable text, so both are reported.

6. **Why does the parser matter so much?** (`parse_label`)
   Prompt C answered "Answer: negative". A naive exact-match parser would score that wrong and report a fake accuracy drop. Parse generously, then verify the parse is not hiding real errors.

7. **How would you detect prompt regressions in production?**
   Keep the labelled set in version control, run it in CI on every prompt or model change, and compare accuracy, invalid rate and latency against the previous run - with a tolerance band, because small sets are noisy.

8. **What is the risk in the gold labels here?**
   Mixed reviews ("Slow delivery, but the quality makes up for it") can reasonably be labelled either way. One annotator means the labels encode one reading; the honest fix is a second annotator and an agreement score.

9. **How would you decide between prompt A and prompt C if accuracy ties?**
   Cost and failure mode: A is 3x faster, C constrains the output format more strictly (useful when a downstream parser is brittle). Tie-break on the operational requirement, not on preference.

10. **What would a serious evaluation add?**
    More items from real traffic, multiple annotators, confidence intervals (a 40-item set has roughly ±10% uncertainty), per-class balance checks, a larger and smaller model for comparison, and cost per 1,000 requests.
