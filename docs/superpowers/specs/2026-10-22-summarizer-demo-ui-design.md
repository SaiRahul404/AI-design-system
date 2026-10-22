# Summarizer Demo UI — Design

Date: 2026-10-22
Projects: `Event-Driven-AI-Design-System/project1-sync-bottleneck` (port 8201) and
`Event-Driven-AI-Design-System/project2-event-driven` (port 8202)

## Intent

The user teaches groups of people about event-driven architecture, using the two existing projects
(the same AI text summarizer built synchronously and event-driven). Today the projects have no UI:
the story is told through terminals, `loadtest.py` and `queue_status.py`.

They want **one simple, product-style page per project** so an audience sees *what the product does*
(paste text → get a summary) and *feels* the difference as an end user would. The audience should
leave understanding: same summarizer, same AI model, but the event-driven version never makes you
wait, never loses your request, and recovers from failures quietly.

## Goals

- Each project serves its own summarizer page from its existing FastAPI app (`/`), on its usual port.
- The two pages look as alike as possible (same layout, text box, button, wording), so the
  architecture is visibly the only difference.
- **Project 1 page** behaves like a classic blocking app:
  - Click **Summarize** → a spinner/"Summarizing… please don't close this page" state with a running
    "you've been waiting N s" counter; the button is locked until the call returns.
  - Success → the summary is shown.
  - Failure/timeout → "Something went wrong. Please try again." The text is not kept anywhere; the
    page says so ("you'll have to paste it again") and clears the result area.
- **Project 2 page** behaves like a modern async app:
  - Click **Summarize** → instant "Got it! You can keep going." The text box clears and is ready
    for the next one.
  - A **"My summaries"** list shows every submitted item, newest first, each with a friendly status:
    *In line* (queued) → *Working on it* (processing) → *Done* with the summary text;
    *Took a second try…* when attempts > 1 and still processing;
    *Couldn't summarize this one — we kept it and you can retry* when failed (dead-lettered).
  - The list survives closing and reopening the tab (job ids kept in the browser).
- A **"busy day" trigger** on both pages so the presenter can recreate the overload moment on
  demand (see Decisions).

## Non-goals

- No architecture internals on screen: no threads, workers, queue lengths, consumer groups, DLQ
  counts, charts or event logs. (The user explicitly rejected these.) Those stay in the terminals
  and `queue_status.py` for anyone who asks.
- No side-by-side/combined comparison page. Two separate pages, shown one after the other.
- No accounts, auth, persistence beyond what Redis already stores, or multi-user separation.
- No push notifications/WebSockets; polling is fine.
- No changes to how the backends process work (llm.py, worker logic, retries stay as they are).

## Anti-goals (would make it a failure even if it works)

- The pages look like an ops dashboard or a diagram rather than a product.
- The two pages differ in look or wording beyond what the architecture forces — the audience would
  attribute the difference to the UI rather than the architecture.
- The overload demo is distorted by the browser rather than the server (e.g. browsers send only
  ~6 concurrent requests per host over HTTP/1.1, so firing a 100-request burst from page JS would
  make Project 1 look throttled by the browser, not by its own design).
- Adding a frontend build step, framework or new dependency the projects don't already have.

## Constraints

- Python/FastAPI projects; each has its own venv and `requirements.txt`. Keep each project
  self-contained — no shared UI code between the two folders (they intentionally duplicate files).
- Ports: P1 API 8201, P2 API 8202, P2 Redis 6380.
- Windows machine; the existing README PowerShell run steps must keep working.
- Existing behaviour and tests must keep passing; existing endpoints (`POST /summarize`,
  `POST /jobs`, `GET /jobs/{id}`) keep their contracts. `GET /jobs/{id}` currently strips `text`.
- One LLM call ≈ 1.5 s. A single user on P1 sees no problem, so the demo depends on the busy-day
  trigger and/or failure mode.

## Decisions

Decided by the user:
- Two separate UIs, one per project, product-style (summarizer for end users), no internals.
- Approved the mockup: P1 = blocking spinner + lost-on-error; P2 = instant acknowledgement +
  "My summaries" list with per-item status.
- **No timeout on P1** (neither server nor page). Under a busy day the presenter's request simply
  waits (~37 s for a 100-request burst at 4-at-a-time × ~1.5 s) and then succeeds — the lesson is
  "you were stuck waiting". The "Something went wrong / text lost" state appears only when the LLM
  call itself fails (presenter sets `CHAOS_FAILURE_RATE`, or the LLM's own 30 s timeout). The
  burst's own self-calls on P1 likewise use no client timeout (or one comfortably longer than the
  burst can take), so they don't get abandoned mid-flight.

My calls (user has not weighed in; flagged for review):
- **UI tech:** one static `index.html` (vanilla HTML/CSS/JS, inline) per project, served by FastAPI
  at `/`. No framework, no build.
- **Busy-day trigger:** a small, low-key presenter control on each page ("Simulate 100 other
  users"), calling a new backend endpoint (e.g. `POST /demo/busy?n=100`) that fires the burst
  **from the server side** using sample texts (`samples.py`) in the background, so the browser's
  connection limit doesn't distort results. The presenter then submits their own text and the
  audience watches what happens to *that* request: a long blocking wait on P1, instant
  acceptance and "In line" on P2.
  - P1: the burst must hit the real `/summarize` path over HTTP (e.g. background `httpx` async
    calls to itself) so it competes for the same 4-request capacity.
  - P2: the burst can enqueue directly via `enqueue_job`; those background jobs do **not** appear in
    the presenter's "My summaries" list (it only shows ids this browser submitted).
- **Failures:** keep the existing `CHAOS_FAILURE_RATE` env var (set in the presenter's terminal
  before starting the API / worker) — no UI toggle. Keeps llm.py untouched and keeps internals off
  screen.
- **P2 item labels:** the browser stores, per job id, the first ~6 words of the submitted text as
  a title (the API doesn't return text). No ETA ("about 30 s") — just "In line".
- **P2 polling:** the page polls `GET /jobs/{id}` for each unfinished item every ~1 s.
- **No retry button on failed P2 items.** Failed wording: "Couldn't summarize this one — we kept
  your request so it can be retried later." (True: the job hash and the DLQ entry hold it.) The
  browser stores only id + short title, never the full text.
- **Busy-day burst size:** 100 real LLM calls per click (same as Experiments 2/5, already run
  against this LiteLLM proxy). The control is disabled while a burst is still running, so repeated
  clicks can't stack bursts.
- **Audience on their own devices:** works if the presenter starts uvicorn with `--host 0.0.0.0`;
  documented in the READMEs as optional, not required.

## Left to the builder

- Exact visual styling (keep it clean, readable on a projector, identical across both pages).
- Endpoint naming for the busy-day trigger and how the background burst is scheduled.
- Polling cadence details, and how statuses map to friendly wording beyond what's listed above.
- Tests: endpoint-level tests for any new endpoint (serving `/`, the busy-day trigger); UI is
  checked manually.
- README updates for both projects: how to open the page and a short "demo script" for presenters.
