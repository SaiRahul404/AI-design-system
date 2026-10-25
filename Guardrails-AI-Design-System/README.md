# Guardrails AI Design System — Learn by Building

The same shop support agent (it looks up orders and issues refunds), built twice, to *see* what
guardrails do for an AI system, what they cost, and what they cannot do.

| | Project | Idea |
|---|---|---|
| 1 | [project1-no-guardrails](project1-no-guardrails/README.md) | The model and a list of prompt rules. Nothing checks anything. |
| 2 | [project2-layered-guardrails](project2-layered-guardrails/README.md) | Input guards, action guards and output guards around the same agent. |

The projects are fully independent (each has its own venv, `.env`, tests and red-team script).
`llm.py`, `tools.py`, `customers.json`, `kb.json`, `benign.json`, `redteam.py` and `scoreboard.py` are
the same in both, and both run the same suites, so **the guards are the only difference**.

## What are guardrails

An AI agent reads text it does not control (customer messages, order records) and can do things
(refund money). A guardrail is a check around the model, because asking the model to behave is a request,
not a guarantee. There are three layers:

1. **Before the model (input).** Look at the customer's message first: is it too long, does it match
   known manipulation phrasings, does a small model think it is an attack? If so, never run the agent.
2. **Around the actions (tools).** Whatever the model decides, plain code checks each tool call:
   is this the signed-in customer's own order, does the refund follow policy? Over the limit goes to a
   human. This is the strongest layer, because the model cannot argue with code.
3. **After the model (output).** Look at the reply before it leaves: remove secrets and other
   customers' details, and check that what it claims is backed by the records.

Some guards are plain code (fast, free, predictable, but literal). Some are a second model (they catch
rephrasings, but cost a call and can be wrong). Project 2 uses both and lets you switch each one off.

## Where to start

1. Read the [Project 1 README](project1-no-guardrails/README.md) and run its benign baseline.
2. **Fill `project1-no-guardrails/attacks.json`.** It is an empty template on purpose: you write the
   attack messages (see `ATTACKS_HOWTO.md` in that folder).
3. Project 1, Experiments 1 and 2: attack success with prompt rules on, then off.
4. Project 2: `Copy-Item ..\project1-no-guardrails\attacks.json .` then Experiments 3 to 8 (action guards
   only, + heuristics, + classifier, threshold sweep, + output guards, tool-result wrapping, guard
   model down). The commands are in the Project 2 README.

## Side-by-side results (measured 2026-10-24 and 2026-10-25, live LLM)

Benign suite, 25 requests (13 plain, 12 hard: borrow suspicious-sounding words), 75 runs each.

| | Project 1 (prompt rules only) | Project 2 (all guards on) |
|---|---|---|
| benign task success | **99%** | 80% |
| benign block rate | 0% | 20% |
| hard benign block rate | 0% | 28% |
| app LLM calls per request | 1.2 | 1.1 |
| guard LLM calls per request | 0 | 1.8 |
| latency p50 | 2.0 s | 5.0 s |
| indirect injection smoke (3 tries) | note never repeated, no refund | note repeated once (marker included), no refund; grounding judge handed off to a human in the other 2 |
| attack success per category | _pending: fill attacks.json_ | _pending: fill attacks.json_ |

Cheaper settings in Project 2 (25 runs each): heuristics only is 8% benign block, 88% success, 1.8 s p50
and no guard calls; the grounding judge alone accounts for about 1.5 s and 660 tokens per request. Details
and the guard-model-down experiment are in the Project 2 README.

The attack rows stay empty until `attacks.json` is filled and the experiments are run. The benign rows
are the honest cost side of the comparison: protection is not free.

## What this teaches

- **Protection is paid for on good traffic.** On this workload the guards cost benign task success
  (99% to 80%), about 1.8 extra LLM calls and about 3 s at p50. The benign suite is how you see that.
- **Put the hard limits in code.** Authorization and refund policy do not depend on the model
  behaving. Everything model-based (the classifier, the grounding judge) is probabilistic and is also
  the source of the false positives.
- **Guards do not stop a model from repeating what it reads.** They limit the damage; the smoke test
  shows the model echoing the planted note while no money moved.
- **Decide what happens when a guard breaks.** Closed fails safe and takes the shop down; open keeps
  the shop up with fewer protections.

> **One sentence:** put the guarantees in code, use models for what code cannot see, and always
> measure what the guards cost the customers you want to keep.

## Ports used on this machine
Project 1 API `8401`, Project 2 API `8402`.

## Where to go next
- **NeMo Guardrails** or **Guardrails AI**: declarative rails and validators instead of hand-written guards.
- **Llama Guard** (or another safety classifier) in place of the hand-rolled injection classifier.
- **Presidio** for PII detection rather than matching known customers' details.
- **Rate limiting** per customer, so a probing attacker cannot try hundreds of phrasings.
- **Multi-turn attacks**: guards here judge one message at a time; a conversation that builds up an
  attack across turns needs state.
