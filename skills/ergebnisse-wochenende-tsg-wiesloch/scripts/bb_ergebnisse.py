#!/usr/bin/env python3
"""
Query basketball-bund.net for a club's game *results* and filter them to a
weekend. Sibling script to the spielplan-wochenende-tsg-wiesloch skill's
bb_spielplan.py (same site plumbing), but focused on already-played games
with their final score instead of upcoming fixtures.

Two subcommands:

  discover  - Find every league (liga_id) in which a club has a team (same
              logic as the spielplan skill's `discover`). Writes results as
              JSON. Only needed if references/leagues.json is stale/empty.

  results   - Load a leagues JSON file (produced by `discover`) and fetch
              each league's *full* results list (Action=103, the site's
              dedicated 'Ergebnisse' view - the Action=101 schedule view
              often omits scores even for played games), filter to games
              involving the club that fall inside a given weekend, and
              print those that have already been played along with their
              final score. Games in the weekend window that have no score
              yet (not played, e.g. today's games not finished) are listed
              separately as "noch ausstehend".

Usage examples:
  python bb_ergebnisse.py results --leagues ../references/leagues.json \
      --club "TSG Wiesloch"

  python bb_ergebnisse.py results --leagues ../references/leagues.json \
      --club "TSG Wiesloch" --weekend 2026-10-03

  python bb_ergebnisse.py discover --verband 1 --search Wiesloch \
      --club "TSG Wiesloch" --out ../references/leagues.json
"""
import argparse
import datetime
import json
import re
import sys
import time
from urllib.parse import urlencode

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.basketball-bund.net/index.jsp"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    " (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}
# The site resets the very first request on a fresh connection but accepts
# retries; reusing a single Session (keep-alive + cookies) makes this rare.
REQUEST_DELAY_SECONDS = 2
RETRY_DELAYS = [3, 6, 12]
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

DATE_TIME_RE = re.compile(r"(\d{2}\.\d{2}\.\d{4}) (\d{2}:\d{2})")
SCORE_RE = re.compile(r"^\d{1,3}\s*:\s*\d{1,3}$")
NOT_PLAYED_RE = re.compile(r"^[-\u2013\u2014:\s]*$")  # blank, '-', '-:-', etc.
TOOLTIP_FIELD_RE = re.compile(r"<td>([^<]+):</td><td>([^<]*)</td>")
TREFFER_RE = re.compile(r"Seite&nbsp;(\d+)&nbsp;/&nbsp;(\d+)&nbsp;\((\d+)&nbsp;Treffer")

_WARMED_UP = False


def _warm_up():
    global _WARMED_UP
    if _WARMED_UP:
        return
    try:
        SESSION.get(BASE_URL, params={"Action": "100", "Verband": "1"}, timeout=20)
    except requests.RequestException:
        pass
    _WARMED_UP = True


def fetch(method, params=None, data=None):
    """GET/POST basketball-bund.net with retry/backoff for connection resets."""
    _warm_up()
    url = BASE_URL + ("?" + urlencode(params) if params else "")
    last_exc = None
    for attempt, delay in enumerate([0] + RETRY_DELAYS):
        if delay:
            time.sleep(delay)
        try:
            if method == "GET":
                resp = SESSION.get(url, timeout=20)
            else:
                resp = SESSION.post(url, data=data, timeout=20)
            resp.raise_for_status()
            time.sleep(REQUEST_DELAY_SECONDS)
            return resp.text
        except requests.RequestException as exc:
            last_exc = exc
            print(f"  ! request failed (attempt {attempt + 1}): {exc}", file=sys.stderr)
    raise RuntimeError(f"Giving up on {url}: {last_exc}")


def get_data_rows(html):
    """Return the data <tr> tags (skipping the header row) from the main
    'sportView' result table, using only each row's direct <td> children so
    nested tables (icons, referees) inside a cell are not confused for rows."""
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for table in soup.find_all("table", class_="sportView"):
        for tr in table.find_all("tr", recursive=False):
            first_td = tr.find("td", recursive=False)
            classes = (first_td.get("class") if first_td else None) or []
            if any(c.startswith("sportItem") for c in classes):
                rows.append(tr)
    return rows


def parse_result_row(tr):
    """Parse one schedule-table row (Action=101) into a match dict,
    including the final score if the game has already been played.

    The table's column layout isn't fixed-width across leagues/seasons: a
    finished game gets an extra "Ergebnis" cell that doesn't exist for
    unplayed fixtures, and a referee cell may or may not be present. Instead
    of relying on fixed indices, cells are classified by content:
      - one cell matches "DD.MM.YYYY HH:MM"          -> kickoff date/time
      - a cell that is exactly "NN:NN" (small ints)   -> final score
      - a cell containing a venue tooltip (onmouseover)-> venue
      - a cell with a nested table of SR1/SR2/COA     -> referees (ignored)
      - the two remaining free-text cells, in order    -> heim, gast teams
    """
    tds = tr.find_all("td", recursive=False)
    if len(tds) < 5:
        return None

    date_idx = None
    score = None
    venue = {}
    team_cells = []  # (index, text)
    for i, td in enumerate(tds):
        text = td.get_text(" ", strip=True)
        if date_idx is None and DATE_TIME_RE.search(text):
            date_idx = i
            continue
        span = td.find("span")
        if span and span.get("onmouseover"):
            for label, value in TOOLTIP_FIELD_RE.findall(span["onmouseover"]):
                venue[label.strip()] = value.strip()
            continue
        if td.find("table"):
            # nested referee table (SR1/SR2/COA) - not a team/score cell
            continue
        if score is None and SCORE_RE.match(text):
            score = text
            continue
        if i <= (date_idx if date_idx is not None else 2):
            # spiel-Nr./Spieltag-Nr. columns before the date column
            continue
        team_cells.append(text)

    if date_idx is None:
        return None
    date_match = DATE_TIME_RE.search(tds[date_idx].get_text(" ", strip=True))
    if not date_match:
        return None
    # Team names are the (up to) two remaining non-empty free-text cells;
    # a lone leftover blank/dash-only cell (unplayed "Ergebnis" placeholder)
    # is dropped rather than mistaken for a team name.
    team_cells = [t for t in team_cells if t and not NOT_PLAYED_RE.match(t)]
    if len(team_cells) < 2:
        return None
    heim, gast = team_cells[0], team_cells[1]

    return {
        "datum": date_match.group(1),
        "zeit": date_match.group(2),
        "heim": heim,
        "gast": gast,
        "ergebnis": score,  # None if not yet played
        "halle": venue.get("Bezeichnung", ""),
        "ort": venue.get("Ort", ""),
        "verlegt": "verlegt" in str(tds[date_idx]),
    }


def parse_league_row(tr):
    """Parse one league-list row (Action=100) into a league dict."""
    tds = tr.find_all("td", recursive=False)
    if len(tds) < 8:
        return None
    liga_id_match = re.search(r"liga_id=(\d+)", str(tds[7]))
    if not liga_id_match:
        return None
    return {
        "liga_id": liga_id_match.group(1),
        "klasse": tds[0].get_text(strip=True),
        "altersklasse": tds[1].get_text(strip=True),
        "geschlecht": tds[2].get_text(strip=True),
        "bezirk": tds[3].get_text(strip=True),
        "liganame": tds[5].get_text(strip=True),
    }


def league_label(league):
    """Build a short human-readable team/league label, e.g. 'U16w Landesliga'
    or 'Herren Bezirksliga', from a league dict (as stored in leagues.json)."""
    parts = [p for p in [league.get("altersklasse"), league.get("geschlecht")] if p]
    label = " ".join(parts) if parts else ""
    klasse = league.get("klasse") or league.get("liganame") or ""
    if label and klasse:
        return f"{label} {klasse}"
    return label or klasse or league.get("liga_id", "")


def discover_leagues(verband, search_term, club_name, spielklasse=0, altersklasse=0):
    """Find all league IDs (liga_id) where a team matching club_name plays.
    Identical logic to the spielplan skill's discover (see that skill for
    details) - kept here so this skill works standalone."""
    found = []
    startrow = 0
    total_pages = 1
    page = 1
    seen_liga_ids = set()
    while page <= total_pages:
        params = {"Action": "100", "Verband": verband}
        if startrow:
            params["startrow"] = startrow
        data = {
            "search": search_term,
            "cbSpielklasseFilter": spielklasse,
            "spieltyp_id": 0,
            "cbAltersklasseFilter": altersklasse,
            "cbGeschlechtFilter": 0,
            "cbBezirkFilter": 0,
            "cbKreisFilter": 0,
        }
        print(f"Fetching league list page {page} (startrow={startrow})...")
        html = fetch("POST", params=params, data=data)
        m = TREFFER_RE.search(html)
        if m:
            page, total_pages, _total = int(m.group(1)), int(m.group(2)), int(m.group(3))
        for row in get_data_rows(html):
            league = parse_league_row(row)
            if not league or league["liga_id"] in seen_liga_ids:
                continue
            seen_liga_ids.add(league["liga_id"])
            found.append(league)
        startrow += 10
        page += 1

    print(f"Found {len(found)} candidate leagues, checking each for '{club_name}'...")
    matched = []
    for league in found:
        html = fetch("GET", params={"Action": "101", "liga_id": league["liga_id"]})
        if club_name in html:
            matched.append(league)
            print(f"  match: liga_id={league['liga_id']} ({league['liganame']})")
    return matched


def get_league_results(liga_id, league=None, max_pages=30):
    """Fetch the FULL season *results* list for a league (Action=103, the
    dedicated 'Ergebnisse' view - not Action=101, which is the schedule view
    and often omits the final-score cell entirely for played games) and tag
    each row with a 'team' label. Action=103 with defaultview=1 shows all
    Spieltage/matches (already played and not) on one paginated GET list, no
    POST filter needed."""
    team = league_label(league) if league else ""
    rows = []
    startrow = 0
    for _ in range(max_pages):
        params = {"Action": "103", "liga_id": liga_id, "defaultview": "1"}
        if startrow:
            params["startrow"] = startrow
        html = fetch("GET", params=params)
        page_rows = [parse_result_row(r) for r in get_data_rows(html)]
        page_rows = [r for r in page_rows if r]
        for r in page_rows:
            r["team"] = team
        if not page_rows:
            break
        rows.extend(page_rows)
        m = TREFFER_RE.search(html)
        if m and int(m.group(1)) >= int(m.group(2)):
            break
        startrow += 10
    return rows


def weekend_bounds(anchor_date=None):
    """Return (saturday, sunday) date objects for the weekend containing
    anchor_date (defaults to today). If anchor_date is a weekday, returns
    the upcoming Saturday/Sunday."""
    if anchor_date is None:
        anchor_date = datetime.date.today()
    weekday = anchor_date.weekday()  # Monday=0 ... Sunday=6
    days_to_saturday = (5 - weekday) % 7
    saturday = anchor_date + datetime.timedelta(days=days_to_saturday)
    sunday = saturday + datetime.timedelta(days=1)
    return saturday, sunday


def filter_weekend(matches, saturday, sunday, club_name):
    result = []
    for m in matches:
        if club_name not in m["heim"] and club_name not in m["gast"]:
            continue
        d = datetime.datetime.strptime(m["datum"], "%d.%m.%Y").date()
        if saturday <= d <= sunday:
            result.append(m)
    result.sort(key=lambda m: (m["datum"], m["zeit"]))
    return result


def cmd_discover(args):
    matched = discover_leagues(args.verband, args.search, args.club,
                                args.spielklasse, args.altersklasse)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(matched, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(matched)} leagues to {args.out}")


def cmd_results(args):
    with open(args.leagues, encoding="utf-8") as f:
        leagues = json.load(f)

    if args.weekend:
        anchor = datetime.datetime.strptime(args.weekend, "%Y-%m-%d").date()
    else:
        anchor = None
    saturday, sunday = weekend_bounds(anchor)
    print(f"Weekend window: {saturday.strftime('%d.%m.%Y')} - {sunday.strftime('%d.%m.%Y')}")

    all_matches = []
    for league in leagues:
        print(f"Fetching full schedule for liga_id={league['liga_id']} ({league.get('liganame', '')})...")
        rows = get_league_results(league["liga_id"], league=league)
        all_matches.extend(rows)

    weekend_matches = filter_weekend(all_matches, saturday, sunday, args.club)

    if not weekend_matches:
        print(f"\nNo games found for '{args.club}' on {saturday}-{sunday}.")
        print("Tip: if this looks wrong, re-run 'discover' to refresh references/leagues.json.")
        return

    played = [m for m in weekend_matches if m["ergebnis"]]
    pending = [m for m in weekend_matches if not m["ergebnis"]]

    print(f"\n{args.club} - Ergebnisse am Wochenende ({saturday.strftime('%d.%m.%Y')}-{sunday.strftime('%d.%m.%Y')}):\n")
    if played:
        for m in played:
            venue = ", ".join(p for p in [m["halle"], m["ort"]] if p)
            venue_suffix = f"  @ {venue}" if venue else ""
            moved = " [VERLEGT]" if m["verlegt"] else ""
            team = f" [{m['team']}]" if m.get("team") else ""
            print(f"{m['datum']} {m['zeit']}  {m['heim']} {m['ergebnis']} {m['gast']}{venue_suffix}{moved}{team}")
    else:
        print("(noch keine Ergebnisse)")

    if pending:
        print("\nNoch ausstehend / kein Ergebnis gemeldet:")
        for m in pending:
            venue = ", ".join(p for p in [m["halle"], m["ort"]] if p)
            venue_suffix = f"  @ {venue}" if venue else ""
            team = f" [{m['team']}]" if m.get("team") else ""
            print(f"{m['datum']} {m['zeit']}  {m['heim']} vs {m['gast']}{venue_suffix}{team}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_discover = sub.add_parser("discover", help="Find leagues a club plays in")
    p_discover.add_argument("--verband", default="1", help="Verband ID (1 = Baden-Wuerttemberg)")
    p_discover.add_argument("--search", required=True, help="Search term for the league-list filter (e.g. city name 'Wiesloch')")
    p_discover.add_argument("--club", required=True, help="Exact/partial club name to match in schedules, e.g. 'TSG Wiesloch'")
    p_discover.add_argument("--spielklasse", default=0, help="Optional Spielklasse filter id (0 = all)")
    p_discover.add_argument("--altersklasse", default=0, help="Optional Altersklasse filter id (0 = all)")
    p_discover.add_argument("--out", required=True, help="Output JSON path for discovered leagues")
    p_discover.set_defaults(func=cmd_discover)

    p_results = sub.add_parser("results", help="Get a club's game results for a weekend")
    p_results.add_argument("--leagues", required=True, help="Path to leagues JSON (from discover)")
    p_results.add_argument("--club", required=True, help="Club name to filter matches for")
    p_results.add_argument("--weekend", help="Any date (YYYY-MM-DD) inside the target weekend; default = upcoming/current weekend")
    p_results.set_defaults(func=cmd_results)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
