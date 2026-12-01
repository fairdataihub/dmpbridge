"""Stress test for the web API: upload several PDFs at once and time each one.

Jobs run one at a time, so N uploads at once should take about N times one PDF, and the
last person waits the longest. This measures that, and checks nothing fails or times
out when many people upload together.

    python scripts/stress_test.py --users 5
    python scripts/stress_test.py --url http://<server>:17888 --users 10 --pdf data/input/pdfs/sample3.pdf
"""
import argparse
import statistics
import threading
import time
from pathlib import Path

import requests


def one_user(url: str, pdf: Path, poll: float, results: list, lock: threading.Lock) -> None:
    start = time.monotonic()
    try:
        res = requests.post(f"{url}/jobs", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")},
                            timeout=60)
        if res.status_code != 202:
            outcome, detail = f"rejected ({res.status_code})", res.json().get("detail", "")
        else:
            job_id, status_times = res.json()["id"], []
            while True:
                t0 = time.monotonic()
                job = requests.get(f"{url}/jobs/{job_id}", timeout=30).json()
                status_times.append(time.monotonic() - t0)
                if job["status"] in ("done", "failed"):
                    break
                time.sleep(poll)
            outcome, detail = job["status"], job["error"] or f"status check {max(status_times) * 1000:.0f} ms max"
    except requests.exceptions.RequestException as e:
        outcome, detail = "error", str(e)
    with lock:
        results.append((time.monotonic() - start, outcome, detail))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--users", type=int, default=5, help="how many uploads at the same time")
    ap.add_argument("--pdf", type=Path, default=Path("data/input/pdfs/sample1.pdf"))
    ap.add_argument("--poll", type=float, default=2.0, help="seconds between status checks")
    args = ap.parse_args()

    up = requests.get(f"{args.url}/up", timeout=10)
    print(f"{args.url}/up -> {up.status_code} {up.json()}")
    print(f"{args.users} users upload {args.pdf.name} at the same time…\n")

    results, lock = [], threading.Lock()
    threads = [threading.Thread(target=one_user, args=(args.url, args.pdf, args.poll, results, lock))
               for _ in range(args.users)]
    start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    total = time.monotonic() - start

    for i, (seconds, outcome, detail) in enumerate(sorted(results), 1):
        print(f"  user {i:>2}: {outcome:<8} after {seconds:6.1f} s   {detail}")
    waits = [s for s, outcome, _ in results if outcome == "done"]
    print(f"\n{len(waits)}/{args.users} done in {total:.1f} s in all")
    if waits:
        print(f"wait per user: fastest {min(waits):.1f} s, median {statistics.median(waits):.1f} s, "
              f"slowest {max(waits):.1f} s")


if __name__ == "__main__":
    main()
