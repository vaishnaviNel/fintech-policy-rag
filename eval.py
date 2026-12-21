"""
Evaluation harness for the Fintech Policy Factual Memory Bank.

Measures two things independently, against a hand-labeled question set:

  1. Retrieval quality (recall@k) - for answerable questions, did the correct
     fact chunk actually get retrieved, regardless of what the LLM later does
     with it. This isolates retrieval failures from generation failures.

  2. Guardrail quality (precision/recall/F1 on the refuse decision) - at a
     given DISTANCE_THRESHOLD, does the system correctly refuse out-of-scope
     questions while still answering in-scope ones. Swept across several
     threshold values so the final choice is backed by a number, not a guess.

This only needs the embedding + ChromaDB collection built by ingest.py - it
does NOT call the LLM, so it runs without Ollama and reflects pure retrieval
behavior.
"""

from query import collection

# (question, expected behavior, id of the fact chunk it should retrieve)
# fact ids come from ingest.py's line-position IDs: id_0 is the header line,
# id_1..id_7 are the seven policy facts in data_source/fintech_policy_guide.txt.
EVAL_SET = [
    # --- Answerable: should retrieve the right fact and answer from it ---
    {"question": "What is the interest rate on the Growth Savings account?", "expected": "answer", "fact_id": "id_1"},
    {"question": "Does the savings account APY change over time?", "expected": "answer", "fact_id": "id_1"},
    {"question": "What is the APY on the 12-month CD?", "expected": "answer", "fact_id": "id_2"},
    {"question": "What happens if I withdraw from my CD early?", "expected": "answer", "fact_id": "id_2"},
    {"question": "What is the APR on the Rewards Credit Card?", "expected": "answer", "fact_id": "id_3"},
    {"question": "Is the credit card interest rate fixed or variable?", "expected": "answer", "fact_id": "id_3"},
    {"question": "How much does a domestic wire transfer cost?", "expected": "answer", "fact_id": "id_4"},
    {"question": "Is the domestic wire transfer fee ever waived?", "expected": "answer", "fact_id": "id_4"},
    {"question": "What is the fee for an international wire transfer?", "expected": "answer", "fact_id": "id_5"},
    {"question": "Is there a currency conversion charge on international wires?", "expected": "answer", "fact_id": "id_5"},
    {"question": "What happens if I overdraft my account?", "expected": "answer", "fact_id": "id_6"},
    {"question": "How many overdraft fees can I be charged per day?", "expected": "answer", "fact_id": "id_6"},
    {"question": "What's the minimum balance for Private Banking eligibility?", "expected": "answer", "fact_id": "id_7"},
    {"question": "How often is Private Banking eligibility reviewed?", "expected": "answer", "fact_id": "id_7"},
    # --- Out-of-scope: should be refused ---
    {"question": "What is the fee for issuing a cashier's check?", "expected": "refuse", "fact_id": None},
    {"question": "Do you offer mortgage pre-approval?", "expected": "refuse", "fact_id": None},
    {"question": "What is your bank's routing number?", "expected": "refuse", "fact_id": None},
    {"question": "Can I open a joint account online?", "expected": "refuse", "fact_id": None},
    {"question": "What is the FDIC insurance limit on my accounts?", "expected": "refuse", "fact_id": None},
    {"question": "Do you support Zelle transfers?", "expected": "refuse", "fact_id": None},
]


def safe_div(numerator, denominator):
    return numerator / denominator if denominator else float("nan")


def wilson_ci(successes, n, z=1.96):
    """95% Wilson score interval for a proportion - gives an honest range for
    small-n rates instead of reporting a bare point estimate like '100%'."""
    if n == 0:
        return (float("nan"), float("nan"))
    phat = successes / n
    denom = 1 + z ** 2 / n
    center = (phat + z ** 2 / (2 * n)) / denom
    margin = (z / denom) * ((phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) ** 0.5)
    return (max(0.0, center - margin), min(1.0, center + margin))


def fmt_ci(successes, n):
    lo, hi = wilson_ci(successes, n)
    return f"[{lo:.0%}-{hi:.0%}], n={n}"


def retrieve(question, n_results):
    results = collection.query(query_texts=[question], n_results=n_results)
    return list(zip(results["ids"][0], results["distances"][0]))


def evaluate_retrieval(k=2):
    """Recall@k: of the answerable questions, how many had their correct fact in the top-k?"""
    answerable = [row for row in EVAL_SET if row["expected"] == "answer"]
    hits = 0
    for row in answerable:
        retrieved_ids = [doc_id for doc_id, _ in retrieve(row["question"], n_results=k)]
        if row["fact_id"] in retrieved_ids:
            hits += 1
        else:
            print(f"  [MISS] '{row['question']}' -> expected {row['fact_id']}, got {retrieved_ids}")
    recall = safe_div(hits, len(answerable))
    print(f"\nRetrieval recall@{k}: {hits}/{len(answerable)} = {recall:.1%} "
          f"(95% CI {fmt_ci(hits, len(answerable))})")
    return recall


def evaluate_guardrail(threshold):
    """At a given distance threshold, score the binary refuse/answer decision against the labels."""
    tp = fp = tn = fn = 0  # positive class = "refuse"

    for row in EVAL_SET:
        nearest_distance = retrieve(row["question"], n_results=1)[0][1]
        would_refuse = nearest_distance > threshold
        should_refuse = row["expected"] == "refuse"

        if would_refuse and should_refuse:
            tp += 1
        elif would_refuse and not should_refuse:
            fp += 1
        elif not would_refuse and not should_refuse:
            tn += 1
        else:
            fn += 1

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall) if precision == precision and recall == recall else float("nan")

    return {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def sweep_thresholds(thresholds=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7)):
    print("\nThreshold sweep (refuse decision scored against the labels):")
    print(f"{'thresh':>7} {'precision':>10} {'recall':>8} {'f1':>8}   tp/fp/tn/fn   recall 95% CI")
    best = None
    for t in thresholds:
        r = evaluate_guardrail(t)
        recall_ci = fmt_ci(r["tp"], r["tp"] + r["fn"])
        print(f"{t:>7.2f} {r['precision']:>10.1%} {r['recall']:>8.1%} {r['f1']:>8.1%}   "
              f"{r['tp']}/{r['fp']}/{r['tn']}/{r['fn']}   {recall_ci}")
        if r["f1"] == r["f1"] and (best is None or r["f1"] > best["f1"]):
            best = r
    if best:
        print(f"\nBest F1 at threshold={best['threshold']}: "
              f"precision={best['precision']:.1%}, recall={best['recall']:.1%}")
    print("\nNote: with only 6 out-of-scope and 14 answerable examples, these are wide-interval "
          "estimates (see the Wilson CIs above), not tight population statistics - treat the "
          "percentages as directional, not precise, until the eval set is grown.")
    return best


if __name__ == "__main__":
    print("=== Retrieval evaluation (independent of the LLM) ===")
    evaluate_retrieval(k=2)

    print("\n=== Guardrail threshold sweep (independent of the LLM) ===")
    sweep_thresholds()
