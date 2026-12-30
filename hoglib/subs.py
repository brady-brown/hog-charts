"""Does a season's play-by-play record substitutions?

Everything lineup-based (on/off, on-court rate stats, Lineup Stats, points
responsible) replays substitutions to know who was on the floor. ESPN has none
for 2021-2024 and only from February on in 2025. Without them the five starters
look like they played the whole game, so those numbers come out wrong, not blank.
"""
import json
import os

from hoglib import feeds

MIN_SHARE = 0.90   # share of games that must have substitutions (2026 and 2027: ~100%, 2025: 24%)


def games_with_subs_share(season):
    """Share of the season's regular-season games with any substitution recorded."""
    path = feeds.cache_path(season, "pbp")
    if os.path.exists(path):
        import pandas as pd
        pbp = pd.read_parquet(path, columns=["game_id", "season_type", "type_text"])
    else:
        pbp = feeds.load_pbp(season)
    pbp = pbp[pbp["season_type"] == 2]
    games = pbp["game_id"].nunique()
    if not games:
        return 0.0
    return pbp.loc[pbp["type_text"] == "Substitution", "game_id"].nunique() / games


def has_substitutions(season):
    share = games_with_subs_share(season)
    ok = share >= MIN_SHARE
    print(f"  substitutions recorded in {share:.0%} of {season} games"
          + ("" if ok else " — lineup-based stats skipped"))
    return ok


def update_lineup_seasons(data_dir, season, ok):
    """Add or drop a season in lineup-seasons.json (the seasons Lineup Stats offers)."""
    path = os.path.join(data_dir, "lineup-seasons.json")
    seasons = set()
    if os.path.exists(path):
        with open(path) as handle:
            seasons = set(json.load(handle))
    seasons = (seasons | {season}) if ok else (seasons - {season})
    seasons = sorted(seasons, reverse=True)
    with open(path, "w") as handle:
        json.dump(seasons, handle, separators=(",", ":"))
    return seasons
