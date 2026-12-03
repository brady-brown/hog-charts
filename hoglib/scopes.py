"""Game-scope partitioning — one copy for the whole pipeline.

Splits a season's games into the five scopes the site toggles between. The
subtle rule (duplicated across build_player_stats / build_points_resp /
build_shot_diet before this): conference-TOURNAMENT games are ESPN-tagged
season_type 2 (regular season) but played in March, so they are reclassified
OUT of reg/conf/nonconf and INTO post.

    reg     = season_type 2 games that are NOT conference tournaments
    conf    = reg games flagged conference_competition (league games)
    nonconf = reg games that are NOT conference league games
    post    = season_type 3 (NCAA/NIT/…) PLUS the conference tournaments
    all     = reg ∪ post

A conference tournament is a conference_competition game whose notes_headline
names the event ("SEC Tournament", "ASUN Championship", "America East
Playoffs", …) and is played on or after CONF_TOURNEY_EARLIEST (Feb 15). Early-
season multi-team events are usually non-conference, but not always: the 2027
Players Era 8 final was Kansas vs Houston, two Big 12 teams, so ESPN flagged it
conference_competition and its "Championship" headline matched. The earliest real
conference tournament game 2021-26 was Feb 25 (2021 Horizon League).

ESPN's conference_competition flag also marks early-season EVENT games between two
teams that happen to share a conference (2027: Kansas–West Virginia and the
Houston–Kansas final at the Players Era, TCU–Baylor, Maryland–Oregon; 2025: Battle
4 Atlantis and Maui consolation games). Those count in no conference standings, so
league_game_ids() drops flagged games that are at a neutral site, carry an event
name in notes_headline, and come before EARLY_EVENT_CUTOFF (Dec 15). Real league
games with a headline are home games (Sunflower Showdown, Capital City Classic,
makeups/forfeits) or come later (NBA HBCU Classic, Legacy Classic in February).
"""
from collections import namedtuple

# Derived scopes plus the raw building-block sets (build_player_stats needs the
# conference_competition and conference_tournament sets directly for its masks).
ScopeSets = namedtuple(
    "ScopeSets",
    "reg all post conf nonconf conf_competition conf_tournament type2 type3",
)

_TOURNEY_PATTERN = "Tournament|Championship|Playoffs"
EARLY_EVENT_CUTOFF = (12, 15)         # (month, day) in the calendar year the season starts
CONF_TOURNEY_EARLIEST = (2, 15)       # (month, day) in the calendar year the season ends


def league_game_ids(schedule_df):
    """game_ids ESPN flags conference_competition, minus early-season neutral-site
    event games between same-conference teams (see module docstring). Every builder
    that needs "conference games" should use this rather than the raw flag."""
    import pandas as pd
    sched = schedule_df
    flagged = sched["conference_competition"] == True
    if "notes_headline" in sched and "neutral_site" in sched and "game_date" in sched:
        game_day = pd.to_datetime(sched["game_date"], errors="coerce")
        start_year = int(game_day.dt.year.min())                 # Nov/Dec of the season's first year
        month, day = EARLY_EVENT_CUTOFF
        event = (
            (sched["neutral_site"] == True)
            & sched["notes_headline"].fillna("").astype(str).str.strip().ne("")
            & (game_day < pd.Timestamp(start_year, month, day))
        )
        flagged &= ~event
    return set(sched.loc[flagged, "game_id"].astype(int).unique())


def neutral_game_ids(schedule_df):
    """game_ids played at a neutral site. ESPN's box scores still label one team
    home and the other away in those games; only the schedule knows."""
    sched = schedule_df.dropna(subset=["game_id"])
    return set(sched.loc[sched["neutral_site"].fillna(False).astype(bool), "game_id"].astype(int))


def game_id_sets(schedule_df):
    """Partition a season schedule DataFrame into ScopeSets (all fields are sets of int game_ids)."""
    sched = schedule_df
    conf_competition = league_game_ids(sched)

    notes = sched.get("notes_headline")
    if notes is not None:
        import pandas as pd
        game_day = pd.to_datetime(sched["game_date"], errors="coerce")
        season_end_year = game_day.dt.year.max()      # Nov/Dec games belong to next year's season
        month, day = CONF_TOURNEY_EARLIEST
        is_conf_tourney = (
            sched["game_id"].astype(int).isin(conf_competition)
            & notes.astype(str).str.contains(_TOURNEY_PATTERN, case=False, na=False)
            & (game_day >= pd.Timestamp(int(season_end_year), month, day))
        )
        conf_tournament = set(
            sched.loc[is_conf_tourney, "game_id"].astype(int).unique()
        )
    else:
        conf_tournament = set()

    type2 = set(sched.loc[sched["season_type"] == 2, "game_id"].astype(int).unique())
    type3 = set(sched.loc[sched["season_type"] == 3, "game_id"].astype(int).unique())

    reg = type2 - conf_tournament
    conf = (conf_competition - conf_tournament) & reg
    nonconf = reg - conf
    post = type3 | conf_tournament
    all_games = reg | post

    return ScopeSets(reg, all_games, post, conf, nonconf,
                     conf_competition, conf_tournament, type2, type3)
