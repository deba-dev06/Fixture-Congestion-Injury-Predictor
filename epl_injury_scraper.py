"""
Injury-only Transfermarkt scraper for EPL players, 24/25 + 25/26 seasons.

Fixtures, minutes, rest days etc. now come from the transfermarkt-datasets
DuckDB file instead of being scraped here -- this script's only job is to
pull injury spells (date, duration, type) for each player, which is not
covered by that dataset.

Resumable: tracks which players have already been scraped in
scraped_players.txt and appends results to the CSV immediately, so a
crash never loses prior progress -- just rerun the script.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import os

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
BASE_URL = "https://transfermarkt.com"
SEASONS = {2024: "24/25", 2025: "25/26"}
OUTFILE = "epl_injuries_24_25_and_25_26.csv"
PROGRESS_FILE = "scraped_players.txt"

session = requests.Session()
session.headers.update(HEADERS)


# ---------- resilient request layer ----------

def get_soup(url, max_retries=5):
    for attempt in range(max_retries):
        try:
            time.sleep(random.uniform(4, 7))
            resp = session.get(url, timeout=20)
            resp.raise_for_status()
            return BeautifulSoup(resp.text, "html.parser")
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.HTTPError) as e:
            wait = (2 ** attempt) * 5 + random.uniform(0, 3)
            print(f"  [retry {attempt + 1}/{max_retries}] {type(e).__name__}: {e} -- waiting {wait:.0f}s")
            time.sleep(wait)
    print(f"  [SKIP] giving up on {url} after {max_retries} retries")
    return None


# ---------- resumable progress tracking ----------

def load_scraped_players():
    if not os.path.exists(PROGRESS_FILE):
        return set()
    with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def mark_player_scraped(player_key):
    with open(PROGRESS_FILE, "a", encoding="utf-8") as f:
        f.write(player_key + "\n")


def append_records(records):
    if not records:
        return
    df = pd.DataFrame(records)
    write_header = not os.path.exists(OUTFILE)
    df.to_csv(OUTFILE, mode="a", header=write_header, index=False)


# ---------- scraping functions ----------

def get_epl_clubs(season_id):
    url = f"{BASE_URL}/premier-league/startseite/wettbewerb/GB1/plus/?saison_id={season_id}"
    soup = get_soup(url)
    if soup is None:
        return []
    clubs = []
    table = soup.find("table", class_="items")
    if not table:
        return clubs
    for row in table.select("tbody > tr"):
        link = row.select_one("td.hauptlink a")
        if link and "/verein/" in link["href"]:
            parts = link["href"].split("/")
            clubs.append((link.text.strip(), parts[1], parts[4]))
    return list(dict.fromkeys(clubs))


def get_club_players(club_slug, club_id, season_id):
    url = f"{BASE_URL}/{club_slug}/kader/verein/{club_id}/saison_id/{season_id}"
    soup = get_soup(url)
    if soup is None:
        return []
    players = []
    table = soup.find("table", class_="items")
    if not table:
        return players
    for row in table.select("tbody > tr"):
        link = row.select_one("td.hauptlink a")
        if link and "/spieler/" in link["href"]:
            parts = link["href"].split("/")
            # parts[4] is Transfermarkt's player ID -- this is the join key
            # against transfermarkt-datasets' players.player_id column
            players.append((link.text.strip(), parts[1], parts[4]))
    return list(dict.fromkeys(players))


def get_player_injuries(player_slug, player_id, target_season_labels):
    url = f"{BASE_URL}/{player_slug}/verletzungen/spieler/{player_id}/plus/1"
    soup = get_soup(url)
    if soup is None:
        return []
    injuries = []
    table = soup.find("table", class_="items")
    if not table:
        return injuries
    for row in table.select("tbody > tr"):
        cols = [c.text.strip() for c in row.find_all("td")]
        if len(cols) >= 6 and cols[0] in target_season_labels:
            injuries.append({
                "season_label": cols[0], "injury": cols[1],
                "from_date": cols[2], "until_date": cols[3],
                "days_out": cols[4], "games_missed_tm": cols[5],
            })
    return injuries


def main():
    already_done = load_scraped_players()
    print(f"Resuming: {len(already_done)} players already scraped previously.")

    for season_id, season_label in SEASONS.items():
        print(f"\n--- Fetching EPL Clubs for {season_label} ---")
        clubs = get_epl_clubs(season_id)

        for club_name, club_slug, club_id in clubs:  # all 20 clubs
            print(f"Scraping squad: {club_name} ({season_label})")
            players = get_club_players(club_slug, club_id, season_id)

            for player_name, player_slug, player_id in players:
                player_key = f"{season_label}:{player_slug}"
                if player_key in already_done:
                    continue

                injuries = get_player_injuries(player_slug, player_id, {season_label})
                mark_player_scraped(player_key)  # mark done regardless of result

                if not injuries:
                    continue

                records = [{
                    "Season": season_label,
                    "Club": club_name,
                    "Player": player_name,
                    "Transfermarkt_Player_ID": player_id,  # join key into transfermarkt-datasets
                    "Injury": inj["injury"],
                    "Injury_Date": inj["from_date"],
                    "Recovery_Date": inj["until_date"],
                    "Days_Out": inj["days_out"],
                    "TM_Total_Games_Missed": inj["games_missed_tm"],
                } for inj in injuries]

                append_records(records)
                for inj in injuries:
                    print(f"  + {player_name}: {inj['injury']} ({inj['from_date']} -> {inj['until_date']})")

    print(f"\nDone. Output in {OUTFILE}")


if __name__ == "__main__":
    main()