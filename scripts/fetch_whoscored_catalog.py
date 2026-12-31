#!/usr/bin/env python3
"""Re-download WhoScored match data for the training seasons.

Direct requests, one at a time, in a fixed random order so a partial download
is still a fair sample. Resumable. Stops itself after repeated refusals instead
of retrying against a block.

Usage: python3 scripts/fetch_whoscored_catalog.py --catalog <dir of id lists>
"""
import argparse
import gzip
import json
import random
import sys
import time
from pathlib import Path

from curl_cffi import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_whoscored import HEADERS, extract_match_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "whoscored"
QUEUE = ROOT / "data" / "processed" / "whoscored_catalog.json"
LEAGUES = {
    "ENG-Premier-League": "ENG",
    "ESP-La-Liga": "ESP",
    "FRA-Ligue-1": "FRA",
    "GER-Bundesliga": "GER",
    "ITA-Serie-A": "ITA",
}


def build_queue(catalog: Path) -> list:
    rows = []
    for name, code in LEAGUES.items():
        for season in range(2020, 2026):
            data = json.loads((catalog / f"{name}_{season}-{season + 1}.json").read_text())
            items = data if isinstance(data, list) else data.get("fixtures") or list(data.values())
            rows += [dict(row, league=code, season=season) for row in items]
    random.Random(19).shuffle(rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=2.5)
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    rows = build_queue(args.catalog)
    QUEUE.write_text(json.dumps(rows))
    todo = [r for r in rows if not (RAW / f"{r['game_id']}.json.gz").exists()]
    print(f"{len(rows)} matches, {len(todo)} to fetch", flush=True)
    ok = bad = refused = 0
    started = time.time()
    for i, row in enumerate(todo, 1):
        t0 = time.time()
        try:
            r = requests.get(
                f"https://www.whoscored.com/Matches/{row['game_id']}/Live",
                headers=HEADERS, impersonate="chrome136", timeout=45,
            )
            if r.status_code in (403, 429, 503):
                refused += 1
                print(f"refused {r.status_code} ({refused} in a row)", flush=True)
                if refused >= 4:
                    print("STOPPED: site is refusing requests", flush=True)
                    return 2
                time.sleep(120 * refused)
                continue
            refused = 0
            data = extract_match_json(r.text)
            target = RAW / f"{row['game_id']}.json.gz"
            tmp = target.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as handle:
                json.dump(data, handle)
            tmp.rename(target)
            ok += 1
        except Exception as exc:
            bad += 1
            print(f"failed {row['game_id']} {row['date']}: {str(exc)[:120]}", flush=True)
        if i % 50 == 0:
            rate = (time.time() - started) / i
            print(f"[{i}/{len(todo)}] ok={ok} failed={bad} eta={(len(todo) - i) * rate / 3600:.1f}h", flush=True)
        time.sleep(max(0.0, args.interval + random.uniform(-0.4, 0.6) - (time.time() - t0)))
    print(f"done ok={ok} failed={bad}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
