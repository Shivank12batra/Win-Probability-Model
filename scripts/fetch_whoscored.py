#!/usr/bin/env python3
"""Fetch WhoScored ``matchCentreData`` for the Reep-mapped matches.

Uses direct ``curl_cffi`` requests with a Chrome fingerprint. No paid proxy.
The full payload is stored gzipped so possession, xT and event features can be
derived offline. Existing files are skipped, so the job is resumable.

Usage:
  PYTHONPATH=src python3 scripts/fetch_whoscored.py --limit 6 --workers 3
  PYTHONPATH=src python3 scripts/fetch_whoscored.py --workers 3
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from curl_cffi import requests

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "data" / "processed" / "reep" / "whoscored_queue.csv"
RAW = ROOT / "data" / "raw" / "whoscored"
STATUS = ROOT / "data" / "processed" / "whoscored_status.csv"

HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-GB,en;q=0.9",
    "Referer": "https://www.whoscored.com/",
}


def extract_match_json(html: str) -> dict:
    """Pull the ``matchCentreData`` object out of a match page."""
    match = re.search(r"matchCentreData\s*:\s*\{", html)
    if not match:
        raise ValueError("matchCentreData not found")

    start = match.end() - 1
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(html)):
        char = html[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return json.loads(html[start : index + 1])
    raise ValueError("unbalanced matchCentreData")


def fetch_html(url: str, retries: int = 5) -> str:
    last_error = None
    for attempt in range(retries):
        try:
            response = requests.get(
                url, headers=HEADERS, impersonate="chrome136", timeout=45
            )
            if response.status_code == 200 and "matchCentreData" in response.text:
                return response.text
            last_error = f"HTTP {response.status_code}"
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = str(exc)[:200]
        time.sleep(min(30, 2**attempt) + random.uniform(0, 0.5))
    raise RuntimeError(f"fetch failed: {last_error}")


def flush(rows: list[dict]) -> None:
    if not rows:
        return
    frame = pd.DataFrame(rows)
    if STATUS.exists():
        previous = pd.read_csv(STATUS)
        frame = pd.concat([previous, frame], ignore_index=True).drop_duplicates(
            subset=["whoscored_id"], keep="last"
        )
    frame.to_csv(STATUS, index=False)


def process_row(row, min_interval: float) -> dict:
    wid = int(row.whoscored_id)
    target = RAW / f"{wid}.json.gz"
    if target.exists():
        return {"skipped": True, "ok": False, "status": None}

    url = f"https://www.whoscored.com/Matches/{wid}/Live"
    try:
        time.sleep(min_interval + random.uniform(0, 0.2))
        html = fetch_html(url)
        data = extract_match_json(html)
        with gzip.open(target, "wt", encoding="utf-8") as handle:
            json.dump(data, handle)
        return {
            "skipped": False,
            "ok": True,
            "status": {
                "whoscored_id": wid,
                "fotmob_id": int(row.fotmob_id),
                "league": row.league,
                "season": int(row.season),
                "date": row.date,
                "home": row.home,
                "away": row.away,
                "status": "ok",
                "events": len(data.get("events", [])),
                "error": "",
            },
        }
    except Exception as exc:  # pragma: no cover - network dependent
        return {
            "skipped": False,
            "ok": False,
            "status": {
                "whoscored_id": wid,
                "fotmob_id": int(row.fotmob_id),
                "league": row.league,
                "season": int(row.season),
                "date": row.date,
                "home": row.home,
                "away": row.away,
                "status": "failed",
                "events": 0,
                "error": str(exc)[:300],
            },
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--min-interval", type=float, default=0.3)
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    queue = pd.read_csv(QUEUE)
    queue = queue[queue["has_whoscored"] == True].copy()  # noqa: E712
    queue["whoscored_id"] = queue["whoscored_id"].astype("int64")
    queue = queue.sort_values(["date", "league"]).reset_index(drop=True)
    if args.limit:
        queue = queue.head(args.limit)
    rows = list(queue.itertuples(index=False))
    print(f"selection: {len(rows)} matches | workers={args.workers}", flush=True)

    ok = skipped = failed = 0
    buffer: list[dict] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_row, row, args.min_interval) for row in rows]
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            if result["skipped"]:
                skipped += 1
            elif result["ok"]:
                ok += 1
            else:
                failed += 1
            if result["status"] is not None:
                buffer.append(result["status"])
            if index % 25 == 0:
                flush(buffer)
                buffer = []
                print(
                    f"[{index}/{len(rows)}] ok={ok} skipped={skipped} failed={failed}",
                    flush=True,
                )

    flush(buffer)
    print(f"done: ok={ok} skipped={skipped} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
