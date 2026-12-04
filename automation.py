"""OpsGuard Triage command line: sample prompts or dataset triage."""

import argparse
import sys
from pathlib import Path

from gemini_utils import build_client, ask_gemini, read_api_key
from modules.data_loader import read_dataset
from modules.gemini_engine import GeminiTriageAnalyst
from modules.report_generator import export_reports
from modules.workflow import run_pipeline

SAMPLE_PROMPTS = {
    "TASK 1 - E-COMMERCE": """
    Can AI automate medium-criticality tasks in e-commerce?

    Give:
    1. Five Pros
    2. Five Cons
    3. Major risks
    4. Risk mitigation strategies
    5. Conclusion
    """,
    "TASK 2 - MEDICAL DOMAIN": """
    Can AI safely automate high-criticality tasks in the medical domain?

    Give:
    1. Five Pros
    2. Five Cons
    3. Major risks
    4. Risk mitigation strategies
    5. Conclusion
    """,
    "TASK 3 - AI VS QUANTUM COMPUTING": """
    Compare AI and Quantum Computing for automating low, medium and high
    criticality tasks.

    Give five comparison points for each level. Explain advantages,
    disadvantages, risks and feasibility.
    """,
}


def run_sample_prompts() -> None:
    """Generate every sample prompt section before replacing results.txt."""
    api_key = read_api_key()
    sections: list[str] = []

    with build_client(api_key) as client:
        for title, prompt in SAMPLE_PROMPTS.items():
            print("\n" + "=" * 60)
            print(title)
            print("=" * 60)

            answer = ask_gemini(client, prompt)
            print(answer)
            sections.append(f"{title}\n{'=' * len(title)}\n{answer}")

    output_path = Path(__file__).with_name("results.txt")
    temporary_path = output_path.with_suffix(".tmp")
    temporary_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    temporary_path.replace(output_path)
    print(f"\nAll tasks completed. Saved results to {output_path.name}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the sample prompts or triage a CSV/JSON dataset with Gemini."
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="CSV or JSON file to triage instead of running the built-in sample prompts.",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Replay rows one at a time using --interval.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between replayed rows (default: 1).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.interval < 0:
        raise ValueError("--interval must be zero or greater.")
    if args.replay and args.input is None:
        raise ValueError("--replay requires --input.")

    if args.input is None:
        run_sample_prompts()
        return

    records = read_dataset(args.input.name, args.input.read_bytes())
    results = run_pipeline(
        records,
        GeminiTriageAnalyst(),
        pause_seconds=args.interval if args.replay else 0,
        on_result=lambda result: print(
            f"Processed {result['record_id']} "
            f"({result['risk']['severity']} risk)"
        ),
    )
    reports = export_reports(results)
    print(f"Processed {len(results)} records. Reports saved to {reports['json'].parent}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
