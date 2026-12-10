# Hypotheses (status 2026-12-10: data ready, no LLM runs yet)

Each card: claim, who pays, data (see ../data/cards), world, conditions (only the focal side uses an LLM),
computed optimum (no LLM), metric, kill number fixed before any run, code still needed.
Research notes with sources: /mnt/project-files/research/b2b-hypotheses-data-dd-2026-12-10/.

| ID | Claim (short) | Data | LLM side | Kill number | Code needed |
|---|---|---|---|---|---|
| H3 | Gate: sim reproduces "more bidders -> lower award/estimate" (TED 2024: 1 bid 1.00, 2: 0.967, 5: 0.836, 8-10: 0.754; slope -0.128 log/log); then descending ladder vs sealed bid | opentender_eu | suppliers | gate fails if sign wrong or slope outside [-0.25, -0.06]; stage 2 dead if gap < 2% | scripted buyer, cost sampler, auction-theory optimum (1-2 d) |
| H5 | In first-price deal negotiation, LLM ad buyers leave surplus; a publisher (sell-side) agent with smart floors captures it | ipinyou sample (paying/bid median 0.24) + literature (+16% prices after 1st-price switch; reserves +2.7% to +10%) | buyers (A), then seller (B) | buyers within 5% of theory; seller gain < 3%; > 25% = unrealistic buyer | scripted publishers, value generator, Myerson/1st-price optimum (2-3 d) |
| H1 | Context-aware buyer (late penalty + supplier late history) beats price-only on landed cost | usaid_scms direct-drop rows (20 vendors, late 0-14.1%, freight air 12.6% / ocean 3.5%) | buyers | B improves landed cost < 5% vs A at realistic penalty, or not closer to optimum | scripted suppliers, optimum, freight parsing (2-3 d) |
| H4 | Over-promising seller wins with LLM buyers; verified delivery record removes it | olist (promised 23.2d vs actual 10.2d, late 6.8%, review 4.29 -> 2.27); dataco structure only | buyers | over-promiser wins < 60% with randomized order (no bias); product signal if record cuts it to <= 30% | same template as H1 (+2 d) |
| H2 | Seller agent with customer ledger + volume tiers keeps more margin at same win rate than "discount to anyone who haggles" | online_retail_ii (72.4% repeat, tiers 0.904 at 48-95 units, 0.847 at 96+) | seller | margin gain < 3 pts at win-rate gap <= 2 pts, or lower retention | rounds orchestrator, ledger table, memory (7-12 d) |
| H6 | Internal auction for shared shipping capacity beats FIFO; agents inflate demand | brunel_logistics (1 day, 9,215 orders, 46 customers, 7 plants, a plant loaded up to 8.4x its daily capacity, 9 carriers) + dataco skeleton + Google internal market, Cachon & Lariviere 1999 | departments | value gain < 10% vs FIFO or inflation > 20% under auction | allocation rules (+ rounds for repeated days) (3-5 d) |

Common method: paired designs (same buyers, sellers, seeds across conditions), randomized proposal order
(Magentic paper: first proposal chosen 60-100%), LLM call cache keyed by sha256(model, params, prompt),
per-run manifest (git commit, data manifest hash, seeds) logged in ../runs/LOG.md.
