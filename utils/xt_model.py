import os
import pathlib

import numpy as np
import pandas as pd
import streamlit as st

DATA_DIR = os.path.join(str(pathlib.Path(__file__).resolve().parent.parent), "data", "Wyscout")
N_COLS, N_ROWS = 16, 12
N_ITERATIONS = 8
# Wyscout doesn't reliably distinguish a dribble from any other ground duel, so — matching how
# this course's source material handles the same limitation — only these pass subtypes count
# as "moving the ball" for the transition matrix.
MOVE_SUBTYPES = ["Simple pass", "High pass", "Head pass", "Smart pass", "Cross"]


def parse_tag_ids(tags):
    if len(tags) == 0:
        return set()
    out = set()
    for x in str(tags[0]).split(","):
        x = x.strip()
        if x.isdigit():
            out.add(int(x))
    return out


def cellify(x, y):
    """Map Wyscout's 0-100 pitch coordinates onto the N_COLS x N_ROWS grid."""
    col = np.clip((x / 100 * N_COLS).astype(int), 0, N_COLS - 1)
    row = np.clip((y / 100 * N_ROWS).astype(int), 0, N_ROWS - 1)
    return row * N_COLS + col


@st.cache_data(show_spinner="Fitting the position-based xT grid on 2017/18 match data (first load only, then cached)...")
def load_xt_grid():
    """Fit the position-based xT grid live on 2017/18 Premier League event data.

    Returns (xt, xt_history, moves_slim, n_events), or None if the data files are missing.
    xt_history[0] is the all-zero starting grid; xt_history[k] is the grid after k iterations.
    """
    events_path = os.path.join(DATA_DIR, "events_England.parquet")
    players_path = os.path.join(DATA_DIR, "players.json")
    if not (os.path.exists(events_path) and os.path.exists(players_path)):
        return None

    events = pd.read_parquet(events_path)
    events["tag_ids"] = events["tags"].apply(parse_tag_ids)

    events_sorted = events.sort_values(["matchId", "matchPeriod", "eventSec"]).reset_index(drop=True)
    events_sorted["next_subEventName"] = events_sorted.groupby("matchId")["subEventName"].shift(-1)
    moves = events_sorted.loc[events_sorted["subEventName"].isin(MOVE_SUBTYPES)].copy()
    moves = moves.loc[moves["next_subEventName"] != "Ball out of the field"]  # drop passes that ran out of play
    moves = moves.dropna(subset=["origin_x", "origin_y", "dest_x", "dest_y"])
    moves["from_cell"] = cellify(moves["origin_x"].to_numpy(), moves["origin_y"].to_numpy())
    moves["to_cell"] = cellify(moves["dest_x"].to_numpy(), moves["dest_y"].to_numpy())

    n_cells = N_COLS * N_ROWS
    flat_moves = moves["from_cell"].to_numpy() * n_cells + moves["to_cell"].to_numpy()
    move_count = np.bincount(flat_moves, minlength=n_cells * n_cells).reshape(n_cells, n_cells)

    shots = events.loc[events["eventName"] == "Shot"].copy()
    shots["is_goal"] = shots["tag_ids"].apply(lambda s: 101 in s)
    shots["cell"] = cellify(shots["origin_x"].to_numpy(), shots["origin_y"].to_numpy())
    shot_count = np.bincount(shots["cell"].to_numpy(), minlength=n_cells)
    goal_count = np.bincount(shots.loc[shots["is_goal"], "cell"].to_numpy(), minlength=n_cells)

    total_from_cell = move_count.sum(axis=1) + shot_count
    with np.errstate(divide="ignore", invalid="ignore"):
        shot_prob = np.where(total_from_cell > 0, shot_count / total_from_cell, 0)
        move_prob = np.where(total_from_cell > 0, move_count.sum(axis=1) / total_from_cell, 0)
        goal_prob = np.where(shot_count > 0, goal_count / shot_count, 0)
        transition_prob = np.where(
            move_count.sum(axis=1, keepdims=True) > 0, move_count / move_count.sum(axis=1, keepdims=True), 0
        )

    xt = np.zeros(n_cells)
    xt_history = [xt.copy()]
    for _ in range(N_ITERATIONS):
        xt = shot_prob * goal_prob + move_prob * (transition_prob @ xt)
        xt_history.append(xt.copy())

    moves["accurate"] = moves["tag_ids"].apply(lambda s: 1801 in s)
    successful = moves.loc[moves["accurate"]].copy()
    successful["xt_added"] = xt[successful["to_cell"].to_numpy()] - xt[successful["from_cell"].to_numpy()]
    moves_slim = successful[["playerId", "matchId", "xt_added"]].copy()
    return xt, np.array(xt_history), moves_slim, len(events)
