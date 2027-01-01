-- 002: turniri 1v1 i partije više igrača
-- PRAGMA user_version ne ide ovdje; postavlja ga ResultStore (EVAL-01-BE).
-- Ljestvica se ne sprema, nego se računa iz ovih tablica pri čitanju (D58).

CREATE TABLE tournaments (
    id INTEGER PRIMARY KEY,
    label TEXT,
    format TEXT NOT NULL DEFAULT 'round-robin' CHECK (format IN ('round-robin', 'knockout')),
    games_per_pairing INTEGER NOT NULL,  -- partija po paru, a u knockoutu po meču
    base_seed INTEGER NOT NULL,          -- u64 spremljen kao i64 (u64_u_i64)
    rules_version TEXT NOT NULL,
    seed_mode TEXT NOT NULL DEFAULT 'shared' CHECK (seed_mode IN ('shared', 'independent')),
    status TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'finished', 'failed')),
    started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at TEXT
);

CREATE TABLE matches (
    id INTEGER PRIMARY KEY,
    -- samo turnirske partije ulaze u ljestvicu (D58)
    tournament_id INTEGER REFERENCES tournaments(id) ON DELETE CASCADE,
    run_id INTEGER REFERENCES runs(id) ON DELETE CASCADE,  -- `yamb eval --vs` (D60)
    match_index INTEGER NOT NULL,        -- redni broj u turniru ili runu
    num_players INTEGER NOT NULL CHECK (num_players BETWEEN 2 AND 4),
    round INTEGER,                       -- kolo knockouta od 1; inače NULL
    finished_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    -- oba NULL = partija čovjeka iz `yamb play --vs --save` (D63)
    CHECK (tournament_id IS NULL OR run_id IS NULL)
);
CREATE INDEX ix_matches_tournament ON matches(tournament_id);
CREATE INDEX ix_matches_run ON matches(run_id);

CREATE TABLE match_players (
    match_id INTEGER NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    seat INTEGER NOT NULL CHECK (seat BETWEEN 0 AND 3),
    -- bez kaskade: brisanje igrača ne smije obrisati rezultate protivnika
    player_id INTEGER NOT NULL REFERENCES players(id),
    seed INTEGER NOT NULL,               -- seed kockica sjedala, u64 kao i64
    total INTEGER NOT NULL,
    rank INTEGER NOT NULL,               -- 1 = pobjednik, izjednačeni dijele rang
    PRIMARY KEY (match_id, seat)
);
CREATE INDEX ix_match_players_player ON match_players(player_id);

CREATE TABLE match_replays (
    match_id INTEGER PRIMARY KEY REFERENCES matches(id) ON DELETE CASCADE,
    sort_dice INTEGER NOT NULL CHECK (sort_dice IN (0, 1)),
    actions BLOB NOT NULL                -- akcije svih igrača redom poteza, 1 bajt po akciji
);
