"""CLI: python -m bcmvp.audit runs/<experiment>

Reason audit ("hallucination" checks) of a q1 or q1b run: writes audit.jsonl (one line per decision
with the flags and the evidence), audit_rates.csv, and a rate table per model into report.md.
"""
from .analysis.audit import main

if __name__ == "__main__":
    main()
