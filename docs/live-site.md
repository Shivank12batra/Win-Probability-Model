# Win Chance: the live site

Live win / draw / loss chances for every Premier League match, updated every minute.

    ESPN (clock, score, cards) ───┐
                                  ├─> poller on the Mac ──> Cloudflare Worker + D1 ──> visitors
    WhoScored (passes, for xT) ───┘

| Part | Where |
|---|---|
| Ratings (Elo to end of 2025/26, then this season's results) | `src/wpm/live/ratings.py`, `config/live/` |
| Reading the feeds | `src/wpm/live/feeds.py` |
| Forecast from any moment of a match | `src/wpm/live/forecast.py` |
| The once-a-minute job | `src/wpm/live/poller.py` |
| Website | `site/` |

## Run it

    scripts/install_poller.sh                              # start, and restart after a crash or login
    scripts/install_poller.sh remove                       # stop
    PYTHONPATH=src python3 -m wpm.live.poller pause        # hide live numbers on the site
    PYTHONPATH=src python3 -m wpm.live.poller resume
    tail -f logs/poller.log

The Mac must be on, plugged in and online during matches. If it isn't, the site says how old its numbers are.

Local copy of the site: `cd site && npm install && npx wrangler d1 execute win-chance --local --file schema.sql && npx wrangler dev`.
Look at a replayed match in it: `PYTHONPATH=src:scripts python3 scripts/demo_site.py <file> <home> <away> <half> <minute>`.

`data/live/site.json` holds `{"url", "secret_file"}`. The secret file lives outside the repo and must match the Worker's `INGEST_SECRET`.

## Rules it follows

- ESPN: one request a minute for all matches. WhoScored: one a minute per match, one at a time. FotMob: the fixture and result list only, because its pages can be ten minutes old. After three refusals it waits longer each time. No proxies.
- ESPN is the main feed. WhoScored takes over if ESPN fails, or its clock stops for four minutes.
- No pass events for four minutes: it switches to `models/formula_no_xt.json` and the page says "xT missing".
- A match in play never shows 0% or 100%.
- An unknown club name stops the update instead of guessing.
- `data/live/forecasts.jsonl` records every forecast with the time it was made. Points filled in after a gap are marked "filled in later".
- Betting odds are not used. 2026/27 results update ratings only; they are not for model development.

## Known gaps

- `formula_no_xt.json` is approximate: its weights were recovered to four decimals from a printed comparison, and its window terms come from the xT model. Refit it once the training data is rebuilt.
- One-goal leads are still slightly overrated.

## New season

Add the promoted clubs to `config/live/clubs.json`, rebuild `elo_end_*.json` with `scripts/build_live_ratings.py`, and raise `SERVING_SEASON` in `features/clock.py`.
