"""BearClaw lab ("design 3"): a profile-driven research tool for agentic commerce.

Separate from the locked H1/H2 experiment (bcmvp.design, bcmvp.modules.choice, PREREGISTRATION.md):
nothing in this package changes a locked prompt, scenario or analysis. It reuses the shared
plumbing only: core.llm (client, cache, meter), analysis.clogit (estimator), analysis.twins.holm,
modules.costs.CostModel and modules.choice.normalize_choice (called, never edited).

Read LAB.md for the map: one section per improvement, with what it measures and how to run it.
"""
