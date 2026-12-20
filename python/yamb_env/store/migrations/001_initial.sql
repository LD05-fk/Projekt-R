-- 001: početna shema (igrači, evaluacije, partije, polja, snimke)
-- PRAGMA naredbe ne idu ovdje; postavlja ih ResultStore (EVAL-01-BE).
-- Tablice za turnire dolaze u 002_tournaments.sql (MP-03-DB).

CREATE TABLE players (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    generation INTEGER,          -- NULL za botove bez generacije
    kind TEXT NOT NULL CHECK (kind IN ('bot', 'agent', 'human')),
    spec TEXT NOT NULL,          -- npr. 'noisy:greedy?skill=0.7'
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
-- NULL nije jednak NULL, pa za generation IS NULL jedinstvenost
-- osigurava get_or_create_player (EVAL-01-BE).
CREATE UNIQUE INDEX ux_players_name_gen ON players(name, generation);

CREATE TABLE runs (
    id INTEGER PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES players(id) ON DELETE CASCADE,
    -- 'human' = solo partija iz `yamb play --save` (D63)
    kind TEXT NOT NULL CHECK (kind IN ('eval', 'live', 'human')),
    label TEXT,
    rules_version TEXT NOT NULL,
    env_version TEXT NOT NULL,
    base_seed INTEGER,           -- NULL za 'live'
    games_requested INTEGER,     -- NULL za 'live'
    sort_dice INTEGER NOT NULL DEFAULT 1 CHECK (sort_dice IN (0, 1)),
    -- > 1 = `yamb eval --vs` (D60, MP-05); partije su tada u matches, ne u games
    num_players INTEGER NOT NULL DEFAULT 1 CHECK (num_players BETWEEN 1 AND 4),
    status TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'finished', 'failed')),
    started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at TEXT
);
CREATE INDEX ix_runs_player ON runs(player_id);

CREATE TABLE games (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    game_index INTEGER NOT NULL,
    seed INTEGER NOT NULL,       -- u64 spremljen kao i64 (pretvorba: u64_u_i64, EVAL-01-BE)
    total INTEGER NOT NULL,
    upper_bonus_count INTEGER,   -- 0–4; NULL ako ploča nije poznata
    zero_count INTEGER,          -- NULL ako ploča nije poznata
    announce_success INTEGER,    -- 0–14; NULL ako ploča nije poznata
    train_step INTEGER,          -- samo za 'live'
    finished_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (run_id, game_index)
);
CREATE INDEX ix_games_run_total ON games(run_id, total);

-- Čita se samo po primarnom ključu i agregira po (col, row), pa nema rowid.
CREATE TABLE game_cells (
    game_id INTEGER NOT NULL REFERENCES games(id) ON DELETE CASCADE,
    col INTEGER NOT NULL CHECK (col BETWEEN 0 AND 3),
    row INTEGER NOT NULL CHECK (row BETWEEN 0 AND 13),
    score INTEGER NOT NULL CHECK (score >= 0),
    turn INTEGER,                -- redni broj poteza 0–55, NULL ako nepoznat
    roll INTEGER,                -- bacanje upisa 1–3, NULL ako nepoznato
    PRIMARY KEY (game_id, col, row)
) WITHOUT ROWID;

CREATE TABLE game_replays (
    game_id INTEGER PRIMARY KEY REFERENCES games(id) ON DELETE CASCADE,
    sort_dice INTEGER NOT NULL CHECK (sort_dice IN (0, 1)),
    actions BLOB NOT NULL        -- 1 bajt po akciji
);
