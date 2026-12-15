# Architecture decision records of the lab

An architecture decision record (ADR) is one page that says what was decided, why, what else was
considered and how the decision is checked. These seven records cover the three building blocks that
were added to the lab after step 10 (`LAB.md`), and the gates that protect the locked experiment while
they were built.

Where the decisions come from: the forensic audit (`docs/AUDIT-2026-12-15.md`), the contracts written
before the code (`docs/CONTRACTS.md`), the ledger of assumptions and reviewer findings
(`docs/DEVIATIONS.md`) and the commit bodies of `eb4edc9..HEAD` under `bearclaw/mvp`.

**Status of evidence.** Every number in these records comes from scripted buyers and sellers: code
with planted tastes, no language model. Such numbers show that an instrument measures what was
planted. They say nothing about how a real model behaves. No real model was called for the lab.

| Record | Decision | Built in | State |
|---|---|---|---|
| [0001](0001-offer-identity-is-a-key-not-the-seller-name.md) | The identity of an offer is a key, not the displayed seller name | wave 1, commit `89e810f` | in the code |
| [0002](0002-policy-switch-split-into-order-info-off.md) | The policy switch is split into three modes: order, info, off | wave 1, commit `89e810f` | in the code |
| [0003](0003-manipulation-registry-tags-and-paired-twins.md) | A manipulation is declared once and measured as a random tag and as a paired twin | wave 2, commit `afde339` | in the code |
| [0004](0004-dialogue-loop-inside-run-decide.md) | The dialogue loop lives inside `run.decide`, as a table of moves with a turn budget | wave 3, contract `49f2ed3` | accepted, built in wave 3 |
| [0005](0005-private-brief-for-the-buyer.md) | The buyer gets an explicit private brief on a share of scenarios | wave 3, contract `49f2ed3` | accepted, built in wave 3 |
| [0006](0006-market-loop-is-separate-from-the-dialogue-loop.md) | The market loop (seats over rounds) is separate from the dialogue loop | wave 1, commit `796e60b` | in the code |
| [0007](0007-gates-golden-boundary-canary-known-answers.md) | Four gates and a ledger keep the locked experiment untouched and catch silent measurement bugs | commits `f46e81a`, `e5c607e` | in the code |

Records 0004 and 0005 describe wave 3 from the contract (`docs/CONTRACTS.md`, section 6). Every
statement about wave 3 carries the mark "". The reviewer finalizes those parts after the merge.

Each record has the same sections: Status, Context, Decision, Alternatives rejected, Consequences,
Remaining limits, How it is verified.

Terms used in all records:

- **Scripted buyer**: code that picks an offer from known ("planted") tastes plus random noise. It
  stands in for a model so that an estimate can be compared with a known answer.
- **Twin**: a copy of a scenario in which exactly one thing is changed, answered in the same run as
  its base scenario.
- **Known-answer check**: a check that runs an estimator on scripted data where the right answer is
  known. `python -m bcmvp.lab selfcheck` runs all of them (30 after wave 3).
- **Locked experiment**: the pre-registered H1/H2 experiment (`PREREGISTRATION.md`). The lab is a
  separate stream and may not change it.
