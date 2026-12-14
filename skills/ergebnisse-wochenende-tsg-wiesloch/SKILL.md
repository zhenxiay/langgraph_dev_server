---
name: ergebnisse-wochenende-tsg-wiesloch
description: Look up TSG Wiesloch basketball club game *results* (final scores, all teams/age groups) from basketball-bund.net for a given weekend (Saturday+Sunday). Use when asked "wie hat TSG Wiesloch gespielt", "Ergebnisse dieses Wochenende", "basketball results this weekend", "hat TSG Wiesloch gewonnen", or any request for final scores/outcomes rather than just upcoming fixtures. For upcoming fixtures without scores, use spielplan-wochenende-tsg-wiesloch instead.
---

# Ergebnisse Wochenende TSG Wiesloch

Query basketball-bund.net (the German Basketball Federation's public results
site) for TSG Wiesloch's game **results** (final scores) across all its
teams/age groups, filtered to a specific weekend. This is the results
counterpart to the `spielplan-wochenende-tsg-wiesloch` skill, which only
covers upcoming fixtures without scores.

## How the site works

Same underlying site/plumbing as `spielplan-wochenende-tsg-wiesloch` (see
that skill for the full `Action=100`/`Action=101` explanation). The key
difference for results:

- The default "next games" view (`Action=101&liga_id=<id>`, plain GET) only
  shows *upcoming* games, so it never contains scores. To see already-played
  games, you must POST `cbSpieltagFilter=-1&cbMannschaftenFilter=-1` to
  paginate the **full season schedule** — this script always does that.
- A finished game's row gets an extra cell holding the final score (e.g.
  `78:65`); an unplayed game's row has no such cell. `scripts/bb_ergebnisse.py`
  classifies each row's cells by content (date/time pattern, `NN:NN` score
  pattern, venue tooltip, nested referee table) rather than by fixed column
  position, since the column count varies between leagues/seasons.

**Reliability note:** same as the sibling skill — the server resets the
very first request on a brand new TCP connection but accepts the retry;
`scripts/bb_ergebnisse.py` handles this automatically (persistent
`requests.Session` + warm-up GET + retries with backoff). Always route
requests through that script rather than one-off `curl`/`requests` calls.

## Usage

### 1. Get this weekend's results (common case)

```bash
python scripts/bb_ergebnisse.py results --leagues references/leagues.json --club "TSG Wiesloch"
```

Defaults to the upcoming (or current, if today is Sat/Sun) weekend. For a
specific weekend, pass any date inside it:

```bash
python scripts/bb_ergebnisse.py results --leagues references/leagues.json \
    --club "TSG Wiesloch" --weekend 2026-10-03
```

Because results require the full-season paginated fetch, this is always
slower than the sibling fixtures skill (one POST request per ~10 games per
league) — there's no `--all`/default-view shortcut.

Output lists each finished match's date/time, home vs away team with the
final score in the middle (e.g. `TSG Wiesloch 78 : 65 SG Mannheim`), and
venue. Games inside the weekend window that haven't been played yet or have
no score reported are listed separately under "Noch ausstehend".

### 2. Refresh the league list (only if `results` finds nothing at all, or once each new season)

`references/leagues.json` is a cached list of the `liga_id`s TSG Wiesloch
currently plays in (copied from the sibling `spielplan-wochenende-tsg-wiesloch`
skill's cache — both skills track the same set of leagues). Regenerate it if
results look stale or empty:

```bash
python scripts/bb_ergebnisse.py discover --verband 1 --search Wiesloch \
    --club "TSG Wiesloch" --out references/leagues.json
```

`--search` is a district/region filter term (a city name near the club
works well, e.g. "Wiesloch" pulls in the whole Rhein/Neckar Bezirk); `--club`
is the exact substring to match against team names in each candidate
league's schedule. This takes a couple of minutes (one request per
candidate league) — do not parallelize it. (You can also just copy the
current `references/leagues.json` from `spielplan-wochenende-tsg-wiesloch`
if that skill's copy is already fresh.)

## Adapting to a different club

Club-agnostic in the same way as the sibling skill — only
`references/leagues.json` and the `--club`/`--search` values are TSG
Wiesloch-specific. To track a different club, rerun `discover` with a new
`--search` (a nearby city/district name) and `--club` name, and point
`--leagues` at a new output file.

## Environment notes (Windows/pyenv)

If `python` (a pyenv-win shim) silently produces no stdout in a given shell,
invoke the interpreter directly, e.g.
`& "$(pyenv which python)" scripts/bb_ergebnisse.py ...`, or use `py`.
Requires `requests` and `beautifulsoup4` (`pip install requests
beautifulsoup4` if missing).
