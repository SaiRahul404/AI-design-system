"""Look inside the pipeline: per stage, how many events wait and how many are being worked on.

Run: .venv\\Scripts\\python queue_status.py            (once)
     .venv\\Scripts\\python queue_status.py --watch    (refresh every 2 s, Ctrl+C to stop)
"""

import argparse
import time

import redis

from store import ensure_groups, get_redis, stats, utf8_console

utf8_console()


def show(r) -> None:
    s = stats(r)
    print(f"{'stage':<9} {'waiting':>8} {'in progress':>12}")
    for stage, row in s["stages"].items():
        print(f"{stage:<9} {row['waiting']:>8} {row['in_progress']:>12}")
    print(f"dead-letter queue: {s['dlq']}")
    by_status = ", ".join(f"{k}={v}" for k, v in sorted(s["docs_by_status"].items())) or "none"
    print(f"documents: {by_status}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    r = get_redis()
    try:
        ensure_groups(r)
        while True:
            if args.watch:
                print("\033[2J\033[H", end="")  # clear the screen
            show(r)
            if not args.watch:
                break
            time.sleep(2)
    except redis.exceptions.ConnectionError:
        raise SystemExit("Redis unavailable - run: docker compose up -d")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
