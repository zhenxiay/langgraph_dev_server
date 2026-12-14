---
name: spielplan-wochenende-tsg-wiesloch
description: Look up TSG Wiesloch basketball club fixtures (all teams/age groups) from basketball-bund.net and filter them to a given weekend (Saturday+Sunday). Use when asked about "TSG Wiesloch Spielplan", "basketball matches this weekend", "wann spielt TSG Wiesloch", or to check/refresh which leagues (liga_id) a club plays in on basketball-bund.net.
---

# Spielplan Wochenende TSG Wiesloch

Query basketball-bund.net (the German Basketball Federation's public results
site) for TSG Wiesloch's fixtures across all its teams/age groups, and filter
to a specific weekend.

## How the site works

basketball-bund.net has no public JSON API; everything is server-rendered
JSP with `Action=` query params on `index.jsp`:

- `Action=100&Verband=<id>` — league list for a Verband (regional federation;
  Baden-Württemberg = `1`). Supports a POST `search` field that filters by
  district/region (searching a city name like "Wiesloch" returns all leagues
  in that Bezirk, e.g. Rhein/Neckar), plus Spielklasse/Altersklasse/etc.
  filters. Paginated 10 rows/page.
- `Action=101&liga_id=<id>` — a league's full schedule. Default view (no
  extra params, GET) shows only the "nächste Spiele" (next ~10 upcoming
  games across the whole league, sorted soonest first) — cheap, one request.
  POST with `cbSpieltagFilter=-1&cbMannschaftenFilter=-1` returns the full
  season, paginated 10 rows/page (page count is in `Seite X/Y (N Treffer)`).

A club (e.g. "TSG Wiesloch") fields one team per age group/gender, each in a
**different league/liga_id**. There is no direct "search by club" endpoint —
you must find every league containing a team whose name matches the club,
which is what `discover` below does.

**Reliability note:** the server resets the very first request on a brand
new TCP connection but accepts the retry. `scripts/bb_spielplan.py` handles
this automatically (persistent `requests.Session` + warm-up GET + retries
with backoff). Always route requests through that script rather than
one-off `curl`/`requests` calls.

## Usage

### 1. Get this weekend's matches (common case)

```bash
python scripts/bb_spielplan.py matches --leagues references/leagues.json --club "TSG Wiesloch"
```

Defaults to the upcoming (or current, if today is Sat/Sun) weekend. For a
specific weekend, pass any date inside it:

```bash
python scripts/bb_spielplan.py matches --leagues references/leagues.json \
    --club "TSG Wiesloch" --weekend 2026-10-03
```

The default view only sees each league's next ~10 games, which covers the
next few weeks for most leagues. If a query for a weekend further out
returns nothing, retry with `--all` to paginate the full season schedule
(slower — one POST request per ~10 games per league):

```bash
python scripts/bb_spielplan.py matches --leagues references/leagues.json \
    --club "TSG Wiesloch" --weekend 2026-12-05 --all
```

Output lists each match's date/time, home vs away team, and venue
(hall name + city); `[VERLEGT]` flags rescheduled games.

### 2. Refresh the league list (only if `matches` finds nothing at all, or once each new season)

`references/leagues.json` is a cached list of the 10 `liga_id`s TSG Wiesloch
currently plays in (all ages/genders, Baden-Württemberg Verband=1). Leagues
change each season (new liga_ids), so regenerate it if results look stale or
empty:

```bash
python scripts/bb_spielplan.py discover --verband 1 --search Wiesloch \
    --club "TSG Wiesloch" --out references/leagues.json
```

`--search` is a district/region filter term (a city name near the club
works well, e.g. "Wiesloch" pulls in the whole Rhein/Neckar Bezirk); `--club`
is the exact substring to match against team names in each candidate
league's schedule. This takes a couple of minutes (one request per
candidate league, ~1 per league list page) — do not parallelize it.

## Adapting to a different club

This skill's discovery/matching logic is club-agnostic — only
`references/leagues.json` and the `--club`/`--search` values are specific to
TSG Wiesloch. To track a different club, rerun `discover` with a new
`--search` (a nearby city/district name) and `--club` (the club name as it
appears in schedules), and point `--leagues` at a new output file.

## Environment notes (Windows/pyenv)

If `python` (a pyenv-win shim) silently produces no stdout in a given shell,
invoke the interpreter directly, e.g.
`& "$(pyenv which python)" scripts/bb_spielplan.py ...`, or use `py`.
Requires `requests` and `beautifulsoup4` (`pip install requests
beautifulsoup4` if missing).
