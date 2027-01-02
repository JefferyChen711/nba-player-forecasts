"""The NBA's official injury report: download, parse and match to box score players.

The league publishes the report as PDF snapshots through the day. For each game we keep the
latest snapshot that came out at least an hour before tip-off, which is what a live run could
have seen.
"""

import logging
import re
import subprocess
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import config

log = logging.getLogger(__name__)

URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{stamp}.pdf"
# File names carried only the hour until this date. Those reports came out at half past.
MINUTES_IN_NAME_FROM = pd.Timestamp("2025-12-22 09:00")
FIRST_REPORT = pd.Timestamp("2021-10-18")
BACKFILL_TIMES = ["11:30", "13:30", "17:30"]  # Eastern
LEAD = pd.Timedelta(hours=1)

STATUS_CODE = {"Out": 0, "Doubtful": 1, "Questionable": 2, "Probable": 3, "Available": 4}
NOT_LISTED = 5
COLUMNS = ["game_date", "team", "player", "status", "category", "report_time"]
SUBMITTED, NOT_SUBMITTED = "(submitted)", "(not submitted)"  # team rows, with no player

_STATUS = re.compile(rf"^(.*?)\s+({'|'.join(STATUS_CODE)})(?:\s{{2,}}(.*))?$")
_DATE = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")
_GAME = re.compile(r"\b[A-Z]{2,3}@[A-Z]{2,3}\b")
_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")

# Report names that differ from the box score by more than spelling.
ALIASES = {
    "carltoncarrington": "bubcarrington",
    "alexandresarr": "alexsarr",
    "kenyonmartin": "kjmartin",
    "jeenathanwilliams": "natewilliams",
    "hansenyang": "yanghansen",
}


def name_key(name: str) -> str:
    """Compare names without accents, punctuation, case or suffixes. Accepts "Last, First"."""
    if "," in name:
        last, first = name.split(",", 1)
        name = f"{first} {last}"
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    name = _SUFFIX.sub(" ", re.sub(r"[.'`]", "", name).replace("-", " "))
    key = re.sub(r"[^a-z]", "", name)
    return ALIASES.get(key, key)


def team_key(name: str) -> str:
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    return {"losangelesclippers": "laclippers"}.get(key, key)


def parse(text: str, report_time: pd.Timestamp) -> pd.DataFrame:
    """Read the text layout of one report. Long reasons wrap, but a status never does."""
    rows, date, team = [], None, None
    for raw in text.splitlines():
        line = raw.strip()
        if found := _DATE.search(line):
            date = pd.to_datetime(found.group(1), format="%m/%d/%Y")
        line = _GAME.sub("  ", re.sub(r"\d{2}:\d{2} \(ET\)", "  ", _DATE.sub("  ", line))).strip()
        if line.endswith("NOT YET SUBMITTED"):
            team = re.split(r"\s{2,}", line)[0]
            rows.append([date, team, NOT_SUBMITTED, None, None])
            continue
        found = _STATUS.match(line)
        if not found or date is None:
            continue
        cells = re.split(r"\s{2,}", found.group(1).strip())
        if "," not in cells[-1]:
            continue
        if len(cells) > 1:
            team = cells[-2]
            rows.append([date, team, SUBMITTED, None, None])
        if team is None:
            continue
        category = "g_league" if (found.group(3) or "").startswith("G League") else "other"
        rows.append([date, team, cells[-1], found.group(2), category])
    out = pd.DataFrame(rows, columns=COLUMNS[:-1]).assign(report_time=report_time)
    return out.drop_duplicates(["game_date", "team", "player"], keep="last")


def _stamp(when: pd.Timestamp) -> str:
    fmt = "%Y-%m-%d_%I_%M%p" if when >= MINUTES_IN_NAME_FROM else "%Y-%m-%d_%I%p"
    return when.strftime(fmt)


def fetch(when: pd.Timestamp) -> pd.DataFrame | None:
    """One report by its Eastern publication time, or None when there is none."""
    path = config.RAW / "injury_reports" / f"{_stamp(when)}.pdf"
    if not path.exists():
        request = urllib.request.Request(
            URL.format(stamp=_stamp(when)), headers={"User-Agent": "Mozilla/5.0"}
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                content = response.read()
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):  # the host answers 403 for a file that does not exist
                return None
            raise
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    text = subprocess.run(
        ["pdftotext", "-layout", str(path), "-"], check=True, capture_output=True, text=True
    ).stdout
    return parse(text, when)


def latest_before_tip(reports: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Keep each team's newest report from at least an hour before its tip-off."""
    tips = pd.concat(
        [games[[f"{side}_display_name", "game_date", "game_date_time"]].set_axis(
            ["team", "game_date", "tip"], axis=1) for side in ("home", "away")]
    )  # fmt: skip
    tips["team_key"] = tips.team.map(team_key)
    tips["tip"] = tips.tip.dt.tz_convert(config.TIMEZONE).dt.tz_localize(None)
    r = reports.assign(team_key=reports.team.map(team_key))
    r = r.merge(tips.drop(columns="team"), on=["team_key", "game_date"])
    r = r[r.report_time <= r.tip - LEAD]
    newest = r.groupby(["team_key", "game_date"]).report_time.transform("max")
    return r[r.report_time == newest][COLUMNS].sort_values(["game_date", "team", "player"])


def load() -> pd.DataFrame:
    files = sorted(config.INJURIES.glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    dates = ["game_date", "report_time"]
    return pd.concat([pd.read_csv(f, parse_dates=dates) for f in files], ignore_index=True)


def save(rows: pd.DataFrame, games: pd.DataFrame) -> None:
    season = rows.game_date.map(games.drop_duplicates("game_date").set_index("game_date").season)
    config.INJURIES.mkdir(parents=True, exist_ok=True)
    for year, part in rows.groupby(season):
        part[COLUMNS].to_csv(config.INJURIES / f"{int(year)}.csv", index=False)


def merge_reports(old: pd.DataFrame, new: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    both = pd.concat([x for x in (old, new) if len(x)], ignore_index=True)
    return latest_before_tip(both, games).drop_duplicates(["game_date", "team", "player"])


def backfill(games: pd.DataFrame, until: pd.Timestamp) -> None:
    """Download three reports for every game date since reports began."""
    dates = games.game_date[games.game_date.between(FIRST_REPORT, until)].unique()
    times = [pd.Timestamp(f"{pd.Timestamp(d):%Y-%m-%d} {t}") for d in dates for t in BACKFILL_TIMES]
    with ThreadPoolExecutor(6) as pool:
        reports = [r for r in pool.map(fetch, times) if r is not None]
    log.info("parsed %d of %d reports", len(reports), len(times))
    save(merge_reports(load(), pd.concat(reports), games), games)


def update(games: pd.DataFrame, now: pd.Timestamp, hours: int = 8) -> bool:
    """Add the newest published report. Returns False when none could be read."""
    local = now.tz_convert(config.TIMEZONE).tz_localize(None).floor("15min")
    for step in range(hours * 4):
        try:
            report = fetch(local - pd.Timedelta(minutes=15 * step))
        except OSError as error:  # the forecast still runs without injury news
            log.warning("injury report not reachable: %s", error)
            return False
        if report is not None and len(report):
            save(merge_reports(load(), report, games), games)
            log.info("injury report from %s", report.report_time.iloc[0])
            return True
    return False
