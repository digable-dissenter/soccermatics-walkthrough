import json
import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils.wyscout import fix_name

st.set_page_config(page_title="Case study: spreadsheet scouting")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Case study: spreadsheet scouting")

st.markdown(
    """
    In the 2014-15 season, N'Golo Kanté topped the table of successful tackles per game for the whole of Europe, playing for French Ligue 1 side Caen. Sending a scout to check him out was a no-brainer, and lots of clubs did exactly that. It was Steve Walsh at Leicester City who was most insistent with his manager about signing him. Leicester bought Kanté for a reported £5.6 million, won the Premier League, and sold him to Chelsea for £32 million the year after. **The tackle stat was simple, but it didn't lie.**

    One analyst described this as **"spreadsheet scouting"**: a spreadsheet where the columns are tackles made, interceptions, passes, dribbles — sorted by the column you care about most. Row A is the best player by that measure, Row B the second best, and the search starts from there. When Steve Walsh later took over as director of football at Everton, he signed Row B on his own spreadsheet: Idrissa Gueye, from Aston Villa. Gueye also arrived from France in 2015, and in his first Premier League season ranked second only to Kanté in tackles and interceptions.
    """
)

st.markdown("---")
st.header("1. Same method, opposite outcomes")
st.markdown(
    """
    Leicester and Aston Villa followed the *same* recruitment principle that same summer — both went looking for undervalued players in France. Leicester signed Kanté and Riyad Mahrez, and won the league for the first time in their history. Villa signed Gueye and three other players from the French league, and were relegated with their lowest-ever points total.

    The difference wasn't the quality of the spreadsheet. It was what happened after it: Leicester had built a working relationship between coaching staff and analysts, where the stats fed directly into decisions everyone trusted. At Villa, the recruitment staff and manager Tim Sherwood couldn't agree on how the numbers should be used at all. The same starting method, filtered through a broken or a functioning organisation, produced a title and a relegation.
    """
)

st.markdown("---")
st.header("2. Running the same screen on this course's own data")
st.markdown(
    """
    To see the method itself in action — and where it needs a second look — here's the same "sort by tackles and interceptions" screen, run live on the 2017/18 Premier League:
    """
)

DATA_DIR = os.path.join(str(pathlib.Path(__file__).resolve().parent.parent), "data", "Wyscout")


def parse_tag_ids(tags):
    if len(tags) == 0:
        return set()
    out = set()
    for x in str(tags[0]).split(","):
        x = x.strip()
        if x.isdigit():
            out.add(int(x))
    return out


@st.cache_data(show_spinner="Building the defensive-actions spreadsheet (first load only, then cached)...")
def load_defensive_spreadsheet():
    events_path = os.path.join(DATA_DIR, "events_England.parquet")
    matches_path = os.path.join(DATA_DIR, "matches_England.json")
    players_path = os.path.join(DATA_DIR, "players.json")
    teams_path = os.path.join(DATA_DIR, "teams.json")
    if not all(os.path.exists(p) for p in (events_path, matches_path, players_path, teams_path)):
        return None

    events = pd.read_parquet(events_path)
    events["tag_ids"] = events["tags"].apply(parse_tag_ids)

    with open(matches_path, encoding="utf-8") as f:
        matches = json.load(f)
    with open(players_path, encoding="utf-8") as f:
        players = json.load(f)
    with open(teams_path, encoding="utf-8") as f:
        teams = json.load(f)
    name_map = {p["wyId"]: fix_name(p["shortName"]) for p in players}
    team_name_map = {t["wyId"]: t["name"] for t in teams}

    minute_rows = []
    for m in matches:
        for team_id_str, team_data in m["teamsData"].items():
            team_id = int(team_id_str)
            formation = team_data["formation"]
            lineup_ids = {p["playerId"] for p in formation["lineup"]}
            subs = formation.get("substitutions", [])
            subbed_off = {s["playerOut"]: s["minute"] for s in subs if isinstance(s, dict) and "playerOut" in s}
            subbed_on = {s["playerIn"]: s["minute"] for s in subs if isinstance(s, dict) and "playerIn" in s}
            for player_id in lineup_ids:
                minute_rows.append({"playerId": player_id, "teamId": team_id, "minutes": subbed_off.get(player_id, 90)})
            for player_id, minute_in in subbed_on.items():
                if player_id in lineup_ids:
                    continue
                minute_out = subbed_off.get(player_id, 90)
                if minute_out < minute_in:
                    minute_out = 90
                minute_rows.append({"playerId": player_id, "teamId": team_id, "minutes": minute_out - minute_in})
    minutes_df = pd.DataFrame(minute_rows)
    minutes = minutes_df.groupby("playerId")["minutes"].sum()
    main_team = (
        minutes_df.groupby(["playerId", "teamId"])["minutes"]
        .sum()
        .reset_index()
        .sort_values("minutes", ascending=False)
        .drop_duplicates("playerId")
        .set_index("playerId")["teamId"]
    )

    passes = events.loc[events["eventName"] == "Pass"]
    pass_counts = passes.groupby(["matchId", "teamId"]).size().rename("n").reset_index()
    pass_counts["poss"] = pass_counts["n"] / pass_counts.groupby("matchId")["n"].transform("sum") * 100
    team_possession = pass_counts.groupby("teamId")["poss"].mean()
    league_avg_possession = team_possession.mean()

    defending = events.loc[events["subEventName"] == "Ground defending duel"]
    tackles = defending.loc[defending["tag_ids"].apply(lambda s: 703 in s)].groupby("playerId").size()
    interceptions = events.loc[events["tag_ids"].apply(lambda s: 1401 in s)].groupby("playerId").size()

    table = pd.DataFrame({"tackles": tackles, "interceptions": interceptions}).fillna(0)
    table["minutes"] = minutes
    table = table.dropna()
    table = table.loc[table["minutes"] >= 900]
    table["combined"] = table["tackles"] + table["interceptions"]
    table["per90"] = table["combined"] * 90 / table["minutes"]
    table["teamId"] = main_team
    table["team"] = table["teamId"].map(team_name_map)
    table["team_possession"] = table["teamId"].map(team_possession)
    table["padj_per90"] = table["per90"] * (table["team_possession"] / league_avg_possession)
    table["name"] = table.index.map(name_map)
    return table


defensive_table = load_defensive_spreadsheet()

if defensive_table is None:
    st.info("This section needs `data/Wyscout/events_England.parquet`, `matches_England.json`, `players.json` and `teams.json`.")
else:
    raw_sorted = defensive_table.sort_values("per90", ascending=False).reset_index(drop=True)
    raw_sorted.index = raw_sorted.index + 1
    display_raw = raw_sorted[["name", "team", "per90"]].head(10).round({"per90": 2})
    display_raw.columns = ["Player", "Team", "Tackles + interceptions / 90"]
    st.dataframe(display_raw, width="stretch")

    gueye_row = raw_sorted.loc[raw_sorted["name"].str.contains("Gueye", na=False)]
    kante_row = raw_sorted.loc[raw_sorted["name"].str.contains("Kant", na=False)]
    gueye_rank = gueye_row.index[0] if not gueye_row.empty else None
    kante_rank = kante_row.index[0] if not kante_row.empty else None

    st.markdown(
        f"""
        Row A here is Wilfred Ndidi — Kanté's own defensive-midfield successor at Leicester, still following the same template two years on. Idrissa Gueye himself is still in this exact ranking, **#{gueye_rank}** out of {len(raw_sorted)} qualifying players, three seasons after the Villa signing that this case study is about — the original read on him holds up. Kanté is further down, at **#{kante_rank}** — by 2017/18 he'd moved to Chelsea into a more restrained double-pivot role, and the raw volume that made him a discovery in 2014-15 isn't the number that describes his game anymore. The same spreadsheet column can be exactly right for one player years later and simply obsolete for another, depending on what their role became.
        """
    )

    st.subheader("Where the raw sort actually points")
    st.markdown(
        "Sorting by raw counts doesn't just favour good tacklers — it favours anyone whose *team* spends a lot of the match without the ball, which is precisely the Maldini trap: a huge tackle count can mean elite last-ditch defending, or it can mean a team that's permanently under the cosh. Adjusting for each team's share of possession that season:"
    )

    padj_sorted = defensive_table.sort_values("padj_per90", ascending=False).reset_index(drop=True)
    padj_sorted.index = padj_sorted.index + 1
    display_padj = padj_sorted[["name", "team", "team_possession", "padj_per90"]].head(10).round({"team_possession": 1, "padj_per90": 2})
    display_padj.columns = ["Player", "Team", "Team possession %", "Possession-adjusted / 90"]
    st.dataframe(display_padj, width="stretch")

    raw_teams = set(raw_sorted.head(10)["team"])
    padj_teams = set(padj_sorted.head(10)["team"])
    st.markdown(
        f"""
        The raw top 10 is dominated by teams like Everton, Burnley, West Brom and Swansea — sides that spent a lot of the season defending. Adjust for possession and the list shifts hard toward the division's biggest clubs — Arsenal alone place three defenders in the adjusted top 10. Neither list is "correct" on its own: the raw list finds players who rack up defensive actions no matter the cause, while the adjusted list asks who defends at an elite *rate* whenever their team is actually put under pressure. A recruitment spreadsheet built on only one of these columns will systematically miss half of what "good defensively" can mean.
        """
    )

st.markdown("---")
st.header("3. What the spreadsheet can't do")
st.markdown(
    """
    Every professional scout agrees that seeing a player in action still matters — footage helps, but there's no substitute for sitting at the edge of the pitch and watching how a player reacts to the play around him, and how his teammates respond to him. The real question for a club is getting the balance right between statistical screening, scouting networks, video analysis, watching matches live, and using data to double-check decisions. Getting that balance right is genuinely hard, and it's organisational as much as technical — which is exactly what separated Leicester from Villa above.

    Rory Campbell, technical scout and analyst at West Ham, put it this way when discussing how he combines these inputs: *"Whether it's poker, economics, betting or football, it's about using all the information required to make correct decisions under pressure."* His own path there wasn't a straight line — schoolboy football at Arsenal until 16, philosophy, politics and economics at Oxford by day and high-stakes poker by night, then coaching badges and jobs at Barnet and Cardiff before West Ham. Henry Newman, who studied philosophy and economics at LSE before working in recruitment and academy roles at Barnet, Charlton, Brentford and West Ham, described the same kind of indirect influence: *"I can't say I have taken anything directly from my academic education and applied it in football, but it has shaped everything about how I approach the game."*

    Both make the same point from different directions: the value isn't a specific formula carried over from another field, it's a way of thinking under uncertainty, applied by people who also have real football judgement.
    """
)

st.markdown("---")
st.header("4. From reactive to proactive")
st.markdown(
    """
    Campbell also flagged a structural problem with how recruitment often works: *"The whole process of recruitment is the wrong way round at some clubs. Recruitment is often initiated by an agent and the clubs are then simply reacting to that. Of course agents are required, but clubs should work internally to identify players."*

    The usual flow starts with an agent proposing a name, and the club reacting — a debate between data analysts, video analysts, trainers, the manager and the chairman about a player someone else brought to them. West Ham's alternative: decide on a style of play first, then build the scouting system to find players who fit it, using data to generate candidates that get discussed with scouts and agents afterward, in football language, rather than agent-driven names retrofitted to a data justification.

    Lucy Rushton, Head of Technical Recruitment at Atlanta United — a club built from nothing ahead of their 2017 MLS debut — described a version of this with no real separation between the two roles at all: the coaching staff agree on what type of player they want, and from there it runs both directions. Sometimes Rushton runs a statistical search and sends a scout to confirm what the data found; sometimes a scout flags a player first and Rushton builds a video montage of everything that player has done in the specific situation the club cares about. Neither input is treated as a check on the other — they're the same process, run from both ends at once.
    """
)

st.markdown("---")
st.markdown(
    """
    The tackle stat that found Kanté didn't lie. What separated the clubs that turned a good spreadsheet screen into a good outcome from the ones that didn't wasn't better data — Villa had access to the same numbers Leicester did. It was whether the organisation around the spreadsheet actually trusted what to do with what it found.
    """
)

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    if st.button("Back to Radar Plots"):
        st.switch_page("pages/03b_Radar_Plots.py")
with col2:
    if st.button("Next: Other Approaches to Scouting"):
        st.switch_page("pages/03d_Other_Approaches_to_Scouting.py")
