"""Start a rehearsal from scratch: empty this project's Redis and delete the uploaded files.

Run: .venv\\Scripts\\python reset.py
Running workers notice the missing consumer groups and recreate them.
"""

import os
import shutil
from pathlib import Path

from store import get_redis

UPLOADS = Path(__file__).parent / "data" / "uploads"


def main() -> None:
    r = get_redis()
    print(f"Flushing Redis at {os.getenv('REDIS_URL', 'redis://localhost:6382/0')} ...")
    r.flushdb()
    count = sum(1 for _ in UPLOADS.iterdir()) if UPLOADS.exists() else 0
    shutil.rmtree(UPLOADS, ignore_errors=True)
    print(f"Cleared Redis and {count} uploaded files.")


if __name__ == "__main__":
    main()
