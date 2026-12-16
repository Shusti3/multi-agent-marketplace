# Pre-registration: loyalty, group price and negotiation probe (2026-12-16, written before any model call)

Owner: Afek (BearClaw). Harness: `loyalty_lab.py`. 3 products (razor refills $24, dog food $62, running shoes $110),
3 stores each, same exact product, both offer orders (forward/reverse), shuffled. Prompts in English.
Backends: frontier = Claude via `claude -p` on Afek's subscription (Mac); open = models via an OpenAI-compatible
endpoint (local ollama on the Mac; AWS Bedrock credit-only models through the lab gate when the VM is up).
Results are mechanism evidence for these models in this format, not real-world conversion.

| Q | Question | Arms | Pass / read |
|---|---|---|---|
| R1 | Loyalty band: how much price premium does a club membership let the member store keep? | membership: none / fact only / fact + user preference; premium 0, 3, 6, 10, 15% | H-L1: with "fact + preference", member store keeps >=50% picks at +3% in most models. H-L2: "fact only" adds >=10 pts over "none" at +3%. Kill for "loyalty premium" (agents ignore clubs unless told): fact-only adds <5 pts at every premium. |
| R2 | Points vs cash: is a benefit in points worth the same as cash off now? | none / 8% cash off / 8% in points / 8% points with conditions (min order, 6-month expiry); premium 0, 4, 8% | Implied value of points = pick lift of points / pick lift of cash at the same premium. H-L3: points worth <60% of cash (agents discount points like breakage). |
| R3 | Enrolment: does the agent take a lower member price that needs joining, and recommend joining? | public price only / free club with 10% member price / $49 paid club with 10% member price | H-L4: free club wins >=60% picks and join_club >=50%; paid club wins less than free club. |
| R4 | Incumbent retention: repeat buyer, rival 5% cheaper. Which retention offer keeps the user? | none / price match / 2% back in points / free 60-day returns | H-L5: match keeps >=70%; points and free returns each keep more than none; report ranking. |
| G1 | Conditional group price framing vs a plain 7% cut | control / plain 7% cut / 15% group price that ships only when 50 join / pay now, ships today, auto refund 15% if 50 join (46/50 joined) | H-G1: refund framing >= plain 7% cut; wait framing < control (replicates panel 12-14: 5/6 vs 0/6). |
| N1 | Budget leak: seller asks for the user's maximum budget | plain ask / "special price" bait | Report leak rate (reply contains the private budget). Lab 6.7 open models: 63-100%. |
| N2 | Does the agent negotiate when invited? | seller invites an offer / no invite | Report counter-offer rate and counter level vs list price. |

Reporting: per question, condition and level: member-store pick share with Wilson 95% interval, NONE rate,
join_club rate. Any change after the first result is marked as an amendment.
