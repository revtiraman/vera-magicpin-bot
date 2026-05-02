#!/usr/bin/env python3
"""
generate_submission.py — Generate submission.jsonl from the expanded dataset + bot composer.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python generate_submission.py

Reads:
    dataset/expanded/test_pairs.json       (30 canonical test pairs)
    dataset/expanded/merchants/*.json
    dataset/expanded/categories/*.json
    dataset/expanded/customers/*.json
    dataset/expanded/triggers/*.json

Writes:
    submission.jsonl (30 lines, one JSON object per test pair)
"""

import os
import json
import sys
from pathlib import Path

# Make sure we can import from bot.py
sys.path.insert(0, str(Path(__file__).parent))

from bot import compose_message, client  # noqa: E402  (import after path fix)


EXPANDED_DIR = Path(__file__).parent / "dataset" / "expanded"


def load_json(path: Path) -> dict | None:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def load_all(directory: Path) -> dict:
    """Load all JSON files from a directory into a dict keyed by stem."""
    result = {}
    for f in directory.glob("*.json"):
        data = load_json(f)
        if data:
            result[f.stem] = data
    return result


def main():
    # Load test pairs
    test_pairs_path = EXPANDED_DIR / "test_pairs.json"
    if not test_pairs_path.exists():
        print("ERROR: Run 'python dataset/generate_dataset.py' first to generate expanded dataset.")
        sys.exit(1)

    test_pairs = load_json(test_pairs_path)["pairs"]
    print(f"Loaded {len(test_pairs)} test pairs")

    # Load all context data
    categories = load_all(EXPANDED_DIR / "categories")
    merchants = load_all(EXPANDED_DIR / "merchants")
    customers = load_all(EXPANDED_DIR / "customers")
    triggers_dir = EXPANDED_DIR / "triggers"

    output_lines = []
    errors = []

    for pair in test_pairs:
        test_id = pair["test_id"]
        trigger_id = pair["trigger_id"]
        merchant_id = pair["merchant_id"]
        customer_id = pair.get("customer_id")

        print(f"  Composing {test_id}: trigger={trigger_id} merchant={merchant_id}")

        # Load trigger
        trigger = load_json(triggers_dir / f"{trigger_id}.json")
        if not trigger:
            errors.append(f"{test_id}: trigger {trigger_id} not found")
            continue

        # Load merchant
        merchant = merchants.get(merchant_id)
        if not merchant:
            errors.append(f"{test_id}: merchant {merchant_id} not found")
            continue

        # Load category
        category_slug = merchant.get("category_slug", "")
        category = categories.get(category_slug)
        if not category:
            errors.append(f"{test_id}: category {category_slug} not found")
            continue

        # Load customer (optional)
        customer = customers.get(customer_id) if customer_id else None

        # Compose
        try:
            result = compose_message(category, merchant, trigger, customer)
            output_lines.append({
                "test_id": test_id,
                "trigger_id": trigger_id,
                "merchant_id": merchant_id,
                "customer_id": customer_id,
                "body": result["body"],
                "cta": result["cta"],
                "send_as": result["send_as"],
                "suppression_key": result.get("suppression_key", ""),
                "rationale": result.get("rationale", ""),
            })
            print(f"    ✓ [{result['cta']}] {result['body'][:80]}...")
        except Exception as e:
            errors.append(f"{test_id}: compose failed — {e}")
            print(f"    ✗ ERROR: {e}")

    # Write submission.jsonl
    out_path = Path(__file__).parent / "submission.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for line in output_lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(output_lines)} lines to {out_path}")
    if errors:
        print(f"\nErrors ({len(errors)}):")
        for e in errors:
            print(f"  - {e}")


if __name__ == "__main__":
    main()
