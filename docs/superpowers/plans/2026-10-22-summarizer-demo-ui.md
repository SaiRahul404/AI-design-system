# Summarizer Demo UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give each summarizer project (sync on 8201, event-driven on 8202) its own product-style web page plus a "Simulate 100 other users" button, so a presenter can show an audience how the event-driven version behaves better.

**Architecture:** Each FastAPI app serves one static `static/index.html` (vanilla HTML/CSS/JS, inline) at `GET /`, and gains `POST /demo/busy` + `GET /demo/busy` to start / check a server-side burst of 100 sample jobs. P1's burst calls its own `/summarize` over HTTP so it competes for the same 4 threads; P2's burst enqueues directly with `enqueue_job`. No shared code between the two projects.

**Tech Stack:** Python, FastAPI, httpx (already a dependency in both), Redis Streams (P2), fakeredis + pytest for tests. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-10-22-summarizer-demo-ui-design.md`

## Global Constraints

- No new dependencies, no framework, no build step. One self-contained `static/index.html` per project.
- No internals on screen: no threads, workers, queue lengths, DLQ counts, charts or logs.
- The two pages are identical in layout, styling and wording except where the architecture forces a difference. Page title and heading on both: `AI Summarizer`.
- Existing endpoints keep their contracts: `POST /summarize`, `POST /jobs`, `GET /jobs/{id}` (still strips `text`). All existing tests keep passing.
- Ports: P1 8201, P2 8202, P2 Redis 6380.
- No timeout on P1, neither server nor page. The burst's self-calls use `timeout=None`.
- Burst size 100 (`SAMPLE_TEXTS` cycled). While a burst is running the button is disabled and `POST /demo/busy` returns 409.
- Everything rendered from server data goes through `textContent`, never `innerHTML`.
- Windows: files written as UTF-8; README run steps stay PowerShell.

Exact copy (use verbatim):

| Where | Text |
|---|---|
| both, button | `Summarize` |
| both, textarea placeholder | `Paste your article, report or notes here…` |
| both, presenter button | `Simulate 100 other users` (while running: `100 other users are using it…`) |
| P1, waiting | `Summarizing… please don't close this page` + `You've been waiting N s.` |
| P1, failure | `Something went wrong. Please try again.` + `Your text was not saved — you'll have to paste it again.` |
| P2, accepted | `Got it! You can keep going.` |
| P2, list heading | `My summaries` |
| P2, statuses | queued → `In line`; processing → `Working on it`; processing/queued with attempts > 1 → `Took a second try…`; done → `Done` + summary; failed → `Couldn't summarize this one — we kept your request so it can be retried later.` |
| P2, API down (503 / network error) | `The service is unavailable right now. Please try again in a moment.` |

## Review Focus

1. **P1 page must load during a burst.** If `GET /` is a sync `def`, it needs one of the 4 threads and the page hangs exactly when the presenter needs it. → `GET /` is `async def`; Task 1 tests it.
2. **Redis flushed between demos.** Job ids in the browser's list now 404. → P2 page drops 404 items from `localStorage` and the list rather than showing `In line` forever (manual check in Task 4; backend 404 already tested).
3. **Double-clicking the presenter button.** → 409 while running; Tasks 2 and 4 test it.
4. **P2 API or Redis down.** `POST /jobs` returns 503. → page shows the unavailable message, never `Got it!`, and keeps the user's text in the box (manual check in Task 3).
5. **Text containing HTML or very long text.** → rendered with `textContent`, long titles cut to 6 words + `…` (manual check in Task 3/4).

---

### Task 1: P1 page served at `/`

**Files:**
- Create: `Event-Driven-AI-Design-System/project1-sync-bottleneck/static/index.html`
- Modify: `Event-Driven-AI-Design-System/project1-sync-bottleneck/app.py`
- Test: `Event-Driven-AI-Design-System/project1-sync-bottleneck/tests/test_app.py`

**Interfaces:**
- Produces: `async def index() -> FileResponse` at `GET /` in `app.py`; `STATIC_DIR = Path(__file__).parent / "static"`. The page has a `<button id="busy">` that Task 2 wires up (present but hidden in this task: `hidden` attribute).

- [ ] **Step 1: Write the failing tests** (append to `tests/test_app.py`)

```python
import asyncio

def test_index_serves_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "AI Summarizer" in response.text

def test_index_does_not_need_a_worker_thread():
    # sync endpoints share the 4-thread pool; the page must load during a burst
    assert asyncio.iscoroutinefunction(app_module.index)
```

- [ ] **Step 2: Run to verify they fail**

Run (from `project1-sync-bottleneck`): `.venv\Scripts\python -m pytest tests/test_app.py -v`
Expected: the two new tests FAIL (404 / `AttributeError: index`).

- [ ] **Step 3: Implement `index()` in `app.py` and write `static/index.html`**

`index` returns `FileResponse(STATIC_DIR / "index.html")`. The page: heading, textarea, `Summarize` button (disabled while textarea is blank or a request is in flight), result area. On click: `fetch("/summarize", POST JSON {text})` with no timeout; while waiting show the P1 waiting copy with a 1 s `setInterval` counter; on 200 show `summary` via `textContent`; on any non-200 or network error show the P1 failure copy **and clear the textarea**. Clean, large, projector-readable styling; put all CSS in a `<style>` block you will copy unchanged into P2's page.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python -m pytest -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add Event-Driven-AI-Design-System/project1-sync-bottleneck/static Event-Driven-AI-Design-System/project1-sync-bottleneck/app.py Event-Driven-AI-Design-System/project1-sync-bottleneck/tests/test_app.py
git commit -m "feat(p1-ui): summarizer page served at /"
```

### Task 2: P1 busy-day burst

**Files:**
- Modify: `Event-Driven-AI-Design-System/project1-sync-bottleneck/app.py`
- Modify: `Event-Driven-AI-Design-System/project1-sync-bottleneck/static/index.html`
- Modify: `Event-Driven-AI-Design-System/project1-sync-bottleneck/README.md`
- Test: `Event-Driven-AI-Design-System/project1-sync-bottleneck/tests/test_busy.py`

**Interfaces:**
- Consumes: `SAMPLE_TEXTS` from `samples.py`; `POST /summarize`.
- Produces in `app.py`:
  - `BURST_SIZE = 100`
  - `async def run_burst(base_url: str, n: int, transport: httpx.AsyncBaseTransport | None = None) -> None` — fires `n` concurrent `POST {base_url}/summarize` with `SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]`, `timeout=None`, ignores individual errors.
  - module state `_burst_task: asyncio.Task | None`
  - `async def start_busy(request: Request)` at `POST /demo/busy` → 202 `{"started": BURST_SIZE}`, or 409 `{"detail": "busy day already running"}` if `_burst_task` exists and is not `done()`. Starts `asyncio.create_task(run_burst(str(request.base_url).rstrip("/"), BURST_SIZE))`.
  - `async def busy_status()` at `GET /demo/busy` → `{"running": bool}`.

- [ ] **Step 1: Write the failing tests** in `tests/test_busy.py`

```python
import asyncio
import httpx
from fastapi.testclient import TestClient
import app as app_module

def test_run_burst_posts_n_summaries(monkeypatch):
    seen = []
    monkeypatch.setattr(app_module, "summarize", lambda text: seen.append(text) or "S")
    transport = httpx.ASGITransport(app=app_module.app)
    asyncio.run(app_module.run_burst("http://test", 7, transport=transport))
    assert len(seen) == 7
    assert seen[0] == app_module.SAMPLE_TEXTS[0]

def test_start_busy_returns_202_and_starts_burst(monkeypatch):
    calls = []
    async def fake_burst(base_url, n, transport=None):
        calls.append(n)
    monkeypatch.setattr(app_module, "run_burst", fake_burst)
    monkeypatch.setattr(app_module, "_burst_task", None)
    with TestClient(app_module.app) as c:
        response = c.post("/demo/busy")
        assert response.status_code == 202
        assert response.json() == {"started": 100}
    assert calls == [100]

class _Running:
    def done(self):
        return False

def test_second_click_while_running_is_409(monkeypatch):
    monkeypatch.setattr(app_module, "_burst_task", _Running())
    response = TestClient(app_module.app).post("/demo/busy")
    assert response.status_code == 409
    assert TestClient(app_module.app).get("/demo/busy").json() == {"running": True}

def test_status_not_running_initially(monkeypatch):
    monkeypatch.setattr(app_module, "_burst_task", None)
    assert TestClient(app_module.app).get("/demo/busy").json() == {"running": False}
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv\Scripts\python -m pytest tests/test_busy.py -v`
Expected: FAIL (`run_burst` / routes missing).

- [ ] **Step 3: Implement the interfaces above in `app.py`**

`run_burst` uses one `httpx.AsyncClient(base_url=..., timeout=None, transport=transport)` and `asyncio.gather(..., return_exceptions=True)`. Keep a strong reference in `_burst_task` (otherwise the task can be garbage-collected).

- [ ] **Step 4: Wire the button in `static/index.html`**

Un-hide `#busy`, styled small and low-key (bottom corner, muted). Click → `POST /demo/busy`; while `GET /demo/busy` says running (poll every 2 s, also check once on page load), the button is disabled and shows the running copy. A 409 just means "running": keep disabled.

- [ ] **Step 5: Run all tests**

Run: `.venv\Scripts\python -m pytest -v`
Expected: all PASS.

- [ ] **Step 6: Add a "Demo UI" section to `project1-sync-bottleneck/README.md`**

Open `http://localhost:8201/`. Presenter script: (1) summarize one text, it's quick; (2) click `Simulate 100 other users`, then summarize your own text and watch the "You've been waiting" counter climb (~35–40 s); (3) optional failures: start the server with `$env:CHAOS_FAILURE_RATE="0.2"` and show the text being lost; afterwards `Remove-Item Env:CHAOS_FAILURE_RATE`. Optional: `--host 0.0.0.0` so the audience can open it on their own devices.

- [ ] **Step 7: Commit**

```bash
git add Event-Driven-AI-Design-System/project1-sync-bottleneck
git commit -m "feat(p1-ui): simulate-busy-day burst and presenter notes"
```

### Task 3: P2 page served at `/`

**Files:**
- Create: `Event-Driven-AI-Design-System/project2-event-driven/static/index.html`
- Modify: `Event-Driven-AI-Design-System/project2-event-driven/api.py`
- Test: `Event-Driven-AI-Design-System/project2-event-driven/tests/test_api.py`

**Interfaces:**
- Consumes: `POST /jobs` → 202 `{"job_id", "status"}`; `GET /jobs/{id}` → `{"job_id", "status", "attempts" (string), "summary"?, "error"?}` or 404; 503 when Redis is down.
- Produces: `async def index() -> FileResponse` at `GET /` (must not depend on `get_r`, so the page loads even with Redis down); `STATIC_DIR` as in Task 1. Hidden `<button id="busy">` for Task 4. `localStorage` key `my-summaries`: JSON array of `{"id": str, "title": str}`, newest first.

- [ ] **Step 1: Write the failing test** (append to `tests/test_api.py`)

```python
def test_index_serves_page_even_if_redis_down():
    api.app.dependency_overrides[api.get_r] = lambda: DownRedis()
    try:
        response = TestClient(api.app).get("/")
    finally:
        api.app.dependency_overrides.clear()
    assert response.status_code == 200
    assert "AI Summarizer" in response.text
```

- [ ] **Step 2: Run to verify it fails**

Run (from `project2-event-driven`): `.venv\Scripts\python -m pytest tests/test_api.py -v`
Expected: new test FAILS (404).

- [ ] **Step 3: Implement `index()` and write `static/index.html`**

Start from P1's page: same `<style>` block, heading, textarea, button. Behaviour: click → `POST /jobs`; on 202 show `Got it! You can keep going.`, clear the textarea, prepend `{id, title}` to `my-summaries` (title = first 6 words of the text, plus `…` if longer); on 503/network error show the unavailable copy and keep the text. `My summaries` list renders from `localStorage` on load; every 1 s poll `GET /jobs/{id}` for each item not yet done/failed and map to the status copy in Global Constraints; a 404 removes the item. Done/failed items stop polling.

- [ ] **Step 4: Run all tests**

Run: `.venv\Scripts\python -m pytest -v`
Expected: all PASS.

- [ ] **Step 5: Manual check (Redis + 1 worker + API running per README)**

Open `http://localhost:8202/`: submit 3 texts quickly, each shows `In line` → `Working on it` → `Done` with a summary; reload the tab, the list is still there. Submit `<b>hi</b>` and it shows literally. `docker compose stop redis`, submit, and the unavailable message appears with the text kept; `docker compose start redis` afterwards.

- [ ] **Step 6: Commit**

```bash
git add Event-Driven-AI-Design-System/project2-event-driven/static Event-Driven-AI-Design-System/project2-event-driven/api.py Event-Driven-AI-Design-System/project2-event-driven/tests/test_api.py
git commit -m "feat(p2-ui): summarizer page with My summaries list"
```

### Task 4: P2 busy-day burst

**Files:**
- Modify: `Event-Driven-AI-Design-System/project2-event-driven/api.py`
- Modify: `Event-Driven-AI-Design-System/project2-event-driven/static/index.html`
- Modify: `Event-Driven-AI-Design-System/project2-event-driven/README.md`
- Test: `Event-Driven-AI-Design-System/project2-event-driven/tests/test_busy.py`

**Interfaces:**
- Consumes: `enqueue_job(r, text) -> str`, `get_job(r, job_id)` from `jobs.py`; `SAMPLE_TEXTS`.
- Produces in `api.py`:
  - `BURST_SIZE = 100`, `BURST_KEY = "demo:busy-jobs"` (Redis list of the current burst's job ids)
  - `def burst_running(r) -> bool` — true if any id in `BURST_KEY` has a job whose status is not `done`/`failed` (missing job counts as finished).
  - `def start_busy(r = Depends(get_r))` at `POST /demo/busy` → 409 if `burst_running(r)`; else delete `BURST_KEY`, enqueue `BURST_SIZE` jobs, `rpush` their ids, return 202 `{"started": BURST_SIZE}`.
  - `def busy_status(r = Depends(get_r))` at `GET /demo/busy` → `{"running": bool}`.

- [ ] **Step 1: Write the failing tests** in `tests/test_busy.py` (reuse the `client` fixture pattern from `test_api.py`, keeping a handle on the fakeredis `r`)

```python
def test_start_busy_enqueues_100_jobs(client, r):
    response = client.post("/demo/busy")
    assert response.status_code == 202
    assert response.json() == {"started": 100}
    assert r.xlen(STREAM) == 100
    assert client.get("/demo/busy").json() == {"running": True}

def test_second_click_while_running_is_409(client, r):
    client.post("/demo/busy")
    assert client.post("/demo/busy").status_code == 409
    assert r.xlen(STREAM) == 100

def test_not_running_once_all_finished(client, r):
    client.post("/demo/busy")
    for job_id in r.lrange(api.BURST_KEY, 0, -1):
        mark_done(r, job_id, "S")
    assert client.get("/demo/busy").json() == {"running": False}
    assert client.post("/demo/busy").status_code == 202

def test_not_running_after_flush(client, r):
    client.post("/demo/busy")
    for job_id in r.lrange(api.BURST_KEY, 0, -1):
        r.delete(job_key(job_id))
    assert client.get("/demo/busy").json() == {"running": False}
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv\Scripts\python -m pytest tests/test_busy.py -v`
Expected: FAIL (routes missing).

- [ ] **Step 3: Implement the interfaces above in `api.py`**

`burst_running` checks statuses with one pipeline of `HGET job:<id> status` rather than 100 round trips.

- [ ] **Step 4: Wire the button in `static/index.html`**

Same markup, styling, copy and polling behaviour as P1's button (Task 2 Step 4). Burst jobs are not added to `My summaries`.

- [ ] **Step 5: Run all tests**

Run: `.venv\Scripts\python -m pytest -v`
Expected: all PASS.

- [ ] **Step 6: Add a "Demo UI" section to `project2-event-driven/README.md`**

Open `http://localhost:8202/` (Redis, API and at least one worker running). Presenter script: (1) summarize one text; (2) click `Simulate 100 other users`, then summarize your own: instant `Got it!`, `In line`, you can keep submitting and even close the tab, and it eventually reaches `Done`; (3) start more workers (`worker.py --name w2` …) and the line clears faster; (4) optional failures: start the worker with `$env:CHAOS_FAILURE_RATE="0.2"` and point at `Took a second try…`; afterwards `Remove-Item Env:CHAOS_FAILURE_RATE` and restart the worker. Between demos `docker compose exec redis redis-cli FLUSHDB` (old list items disappear from the page). Optional: `--host 0.0.0.0`.

- [ ] **Step 7: Commit**

```bash
git add Event-Driven-AI-Design-System/project2-event-driven
git commit -m "feat(p2-ui): simulate-busy-day burst and presenter notes"
```

### Task 5: End-to-end demo rehearsal and top-level README

**Files:**
- Modify: `Event-Driven-AI-Design-System/README.md`

- [ ] **Step 1: Run both projects live** (P1 on 8201; P2 Redis + API on 8202 + one worker) and walk both presenter scripts from the project READMEs.

Expected: P1 normal request ≈ 2 s; P1 own request during burst waits tens of seconds and then succeeds, and the page stays loadable (open a second tab mid-burst); P2 own request during burst gets `Got it!` in under a second and reaches `Done`; button disabled during each burst and re-enabled after; `<b>hi</b>` renders literally on both pages.

- [ ] **Step 2: Add a short "Demo UI" section to the top-level README**: the two URLs, "show Project 1 first, then Project 2, same buttons", and links to each project's presenter script.

- [ ] **Step 3: Run both test suites**

Run: `.venv\Scripts\python -m pytest -q` in each project.
Expected: all PASS.

- [ ] **Step 4: Commit**

```bash
git add Event-Driven-AI-Design-System/README.md
git commit -m "docs: how to run the summarizer demo UI"
```
