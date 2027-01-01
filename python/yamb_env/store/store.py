"""`ResultStore`: SQLite baza rezultata evaluacija (api/store.md, data-model.md §2)."""

import os
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from yamb_env import _core, scoring
from yamb_env.errors import StoreError
from yamb_env.replay import MultiReplay, Replay

ZADANA_PUTANJA = "results/yamb.db"


@dataclass
class GameRecord:
    """Jedna završena partija za `add_games`; brojači se računaju iz `cells` ako su None."""

    game_index: int
    seed: int
    total: int
    upper_bonus_count: int | None = None
    zero_count: int | None = None
    announce_success: int | None = None
    cells: NDArray[np.int16] | None = None  # int16[4, 14]
    turns: NDArray[np.int8] | None = None  # int8[4, 14], redni broj poteza upisa
    rolls: NDArray[np.int8] | None = None  # int8[4, 14], bacanje upisa 1–3
    actions: bytes | None = None  # snimka, 1 bajt po akciji
    train_step: int | None = None


@dataclass
class MatchRecord:
    """Jedna završena partija 2–4 igrača za `add_matches`; `seats` su redom sjedala."""

    match_index: int
    seats: list[tuple[int, int, int, int]]  # (player_id, seed, total, rank)
    actions: bytes | None = None  # snimka: akcije svih igrača redom poteza
    sort_dice: bool = True
    round: int | None = None  # kolo knockouta od 1; inače None


def u64_u_i64(s: int) -> int:
    """Pretvori u64 u i64 (dvojni komplement), jer je SQLite INTEGER 64-bitni s predznakom."""
    if s >= 2**63:
        return s - 2**64
    return s


def i64_u_u64(s: int) -> int:
    """Obrnuto od `u64_u_i64`."""
    if s < 0:
        return s + 2**64
    return s


class ResultStore:
    """Pisanje i čitanje rezultata; sve greške SQLitea postaju `StoreError`."""

    _db: sqlite3.Connection

    def __init__(self, path: str | Path | None = None) -> None:
        try:
            if path is None:
                path = os.environ.get("YAMB_DB", ZADANA_PUTANJA)
            putanja = Path(path)

            putanja.parent.mkdir(parents=True, exist_ok=True)

            self._db = sqlite3.connect(putanja, isolation_level=None)

            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.execute("PRAGMA busy_timeout=5000")

            try:
                self._migrate()
            except BaseException:
                # Npr. baza novija od koda: ne ostavljaj otvorenu vezu.
                self._db.close()
                raise
        except sqlite3.Error as e:
            raise StoreError(f"ne mogu otvoriti bazu {path}: {e}") from e

    def _sql(self, upit: str, parametri: Sequence[Any] = ()) -> sqlite3.Cursor:
        """Izvrši upit; `sqlite3.Error` pretvori u `StoreError`."""
        try:
            return self._db.execute(upit, parametri)
        except sqlite3.Error as e:
            raise StoreError(f"greška baze: {e}") from e

    def _migrate(self) -> None:
        """Primijeni migracije `migrations/NNN_*.sql` koje još nisu primijenjene."""
        verzija = self._sql("PRAGMA user_version").fetchone()[0]
        mapa = resources.files("yamb_env.store") / "migrations"
        migracije = []
        for datoteka in mapa.iterdir():
            if datoteka.name.endswith(".sql"):
                broj = int(datoteka.name.split("_")[0])
                migracije.append((broj, datoteka))

        migracije.sort(key=lambda par: par[0])

        if migracije:
            najveca = migracije[-1][0]
        else:
            najveca = 0

        if verzija > najveca:
            raise StoreError(
                f"Baza je verzije {verzija}, a kod podržava najviše {najveca}; nadogradi yamb_env"
            )

        for broj, datoteka in migracije:
            if broj <= verzija:
                continue
            sql = datoteka.read_text(encoding="utf-8")
            try:
                self._db.executescript(f"BEGIN;\n{sql}\nPRAGMA user_version = {broj};\nCOMMIT;")
            except sqlite3.Error as e:
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                raise StoreError(f"migracija {datoteka.name} nije uspjela: {e}") from e

    def get_or_create_player(
        self, name: str, *, generation: int | None, kind: str, spec: str
    ) -> int:
        """Id igrača (name, generation); stvara ga ako ne postoji."""
        if kind not in ("bot", "agent", "human"):
            raise ValueError(f"nepoznata vrsta igrača: {kind!r} (bot, agent ili human)")

        redak = self._sql(
            "SELECT id FROM players WHERE name = ? AND generation IS ?",
            (name, generation),
        ).fetchone()

        if redak is not None:
            return int(redak[0])

        kursor = self._sql(
            "INSERT INTO players (name, generation, kind, spec) VALUES (?, ?, ?, ?)",
            (name, generation, kind, spec),
        )
        # Poslije INSERT-a lastrowid uvijek postoji; assert je zbog mypyja (tip je int | None).
        assert kursor.lastrowid is not None
        return kursor.lastrowid

    def start_run(
        self,
        player_id: int,
        *,
        kind: str,
        base_seed: int | None,
        games_requested: int | None,
        sort_dice: bool,
        label: str | None = None,
        num_players: int = 1,
    ) -> int:
        """Novi run (`status='running'`); vraća njegov id."""
        if kind not in ("eval", "live", "human"):
            raise ValueError(f"nepoznata vrsta runa: {kind!r} (eval, live ili human)")
        if num_players < 1 or num_players > 4:
            raise ValueError(f"num_players mora biti od 1 do 4, a ne {num_players}")

        seed_i64 = None
        if base_seed is not None:
            seed_i64 = u64_u_i64(base_seed)

        kursor = self._sql(
            "INSERT INTO runs (player_id, kind, label, base_seed, games_requested,"
            " sort_dice, num_players, rules_version, env_version)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                player_id,
                kind,
                label,
                seed_i64,
                games_requested,
                int(sort_dice),
                num_players,
                _core.RULES_VERSION,
                _core.__version__,
            ),
        )

        # Poslije INSERT-a lastrowid uvijek postoji; assert je zbog mypyja (tip je int | None).
        assert kursor.lastrowid is not None
        return kursor.lastrowid

    def finish_run(self, run_id: int, status: str = "finished") -> None:
        """Završi run: `status` i `finished_at = CURRENT_TIMESTAMP`."""
        if status not in ("finished", "failed"):
            raise ValueError(f"status mora biti finished ili failed, a ne {status!r}")

        self._sql(
            "UPDATE runs SET status = ?, finished_at = CURRENT_TIMESTAMP WHERE id = ?",
            (status, run_id),
        )

    def start_tournament(
        self,
        *,
        format: str,
        games_per_pairing: int,
        base_seed: int,
        label: str | None,
        seed_mode: str = "shared",
    ) -> int:
        """Novi turnir 1v1 (`status='running'`); vraća njegov id."""
        # Neispravan format ili seed_mode odbija CHECK u bazi, a `_sql` to javi kao StoreError.
        kursor = self._sql(
            "INSERT INTO tournaments"
            " (label, format, games_per_pairing, base_seed, seed_mode, rules_version)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                label,
                format,
                games_per_pairing,
                u64_u_i64(base_seed),
                seed_mode,
                _core.RULES_VERSION,
            ),
        )

        # Kao u start_run: assert je samo zbog mypyja.
        assert kursor.lastrowid is not None
        return kursor.lastrowid

    def finish_tournament(self, tournament_id: int, status: str = "finished") -> None:
        """Završi turnir: `status` i `finished_at = CURRENT_TIMESTAMP`."""
        if status not in ("finished", "failed"):
            raise ValueError(f"status mora biti finished ili failed, a ne {status!r}")

        self._sql(
            "UPDATE tournaments SET status = ?, finished_at = CURRENT_TIMESTAMP WHERE id = ?",
            (status, tournament_id),
        )

    def add_matches(
        self,
        matches: Sequence[MatchRecord],
        *,
        tournament_id: int | None = None,
        run_id: int | None = None,
    ) -> None:
        """Upiši partije više igrača, sve u JEDNOJ transakciji.

        `tournament_id` = turnir (ulazi u ljestvicu), `run_id` = `yamb eval --vs`,
        oba None = partija čovjeka.
        """
        if len(matches) == 0:
            return

        self._sql("BEGIN")
        try:
            retci_igraca = []
            retci_snimki = []
            for m in matches:
                # int(): numpy broj bi SQLite inače spremio kao niz bajtova.
                kolo = None
                if m.round is not None:
                    kolo = int(m.round)

                # Partije idu jedna po jedna jer igrači i snimka trebaju njezin id.
                kursor = self._db.execute(
                    "INSERT INTO matches (tournament_id, run_id, match_index, num_players, round)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (tournament_id, run_id, int(m.match_index), len(m.seats), kolo),
                )
                match_id = kursor.lastrowid

                for seat, (player_id, seed, total, rank) in enumerate(m.seats):
                    retci_igraca.append(
                        (
                            match_id,
                            seat,
                            int(player_id),
                            u64_u_i64(int(seed)),
                            int(total),
                            int(rank),
                        )
                    )

                if m.actions is not None:
                    retci_snimki.append((match_id, int(m.sort_dice), m.actions))

            self._db.executemany(
                "INSERT INTO match_players (match_id, seat, player_id, seed, total, rank)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                retci_igraca,
            )
            self._db.executemany(
                "INSERT INTO match_replays (match_id, sort_dice, actions) VALUES (?, ?, ?)",
                retci_snimki,
            )

            self._db.execute("COMMIT")
        except BaseException as e:
            # Kao u add_games: i Ctrl+C mora poništiti transakciju, ali izlazi kakav jest.
            if self._db.in_transaction:
                self._db.execute("ROLLBACK")
            if isinstance(e, Exception):
                raise StoreError(f"upis partija nije uspio: {e}") from e
            raise

    def add_games(self, run_id: int, games: Sequence[GameRecord]) -> None:
        """Upiši partije jednog poziva u JEDNOJ transakciji (brzina: serije ≥ 500)."""
        if len(games) == 0:
            return

        redak = self._sql("SELECT sort_dice FROM runs WHERE id = ?", (run_id,)).fetchone()
        if redak is None:
            raise StoreError(f"run {run_id} ne postoji")
        sort_dice = redak[0]

        self._sql("BEGIN")
        try:
            retci_partija = []
            for g in games:
                upper_bonus_count = g.upper_bonus_count
                zero_count = g.zero_count
                announce_success = g.announce_success

                if g.cells is not None:
                    if upper_bonus_count is None:
                        z = scoring.column_totals(g.cells)
                        upper_bonus_count = int((z[:, 0] >= 60).sum())
                    if zero_count is None:
                        zero_count = int((g.cells == 0).sum())
                    if announce_success is None:
                        announce_success = int((g.cells[3] > 0).sum())

                retci_partija.append(
                    (
                        run_id,
                        int(g.game_index),
                        u64_u_i64(int(g.seed)),
                        int(g.total),
                        upper_bonus_count,
                        zero_count,
                        announce_success,
                        None if g.train_step is None else int(g.train_step),
                    )
                )

            self._db.executemany(
                "INSERT INTO games (run_id, game_index, seed, total, upper_bonus_count,"
                " zero_count, announce_success, train_step) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                retci_partija,
            )

            id_po_indeksu = {}
            upitnici = ", ".join("?" * len(games))
            kursor = self._db.execute(
                f"SELECT game_index, id FROM games WHERE run_id = ? AND game_index IN ({upitnici})",
                (run_id, *[int(g.game_index) for g in games]),
            )
            for game_index, game_id in kursor:
                id_po_indeksu[game_index] = game_id

            retci_polja = []
            retci_snimki = []
            for g in games:
                game_id = id_po_indeksu[int(g.game_index)]

                if g.cells is not None:
                    for col in range(4):
                        for row in range(14):
                            turn = None
                            if g.turns is not None:
                                turn = int(g.turns[col, row])
                            roll = None
                            if g.rolls is not None:
                                roll = int(g.rolls[col, row])
                            retci_polja.append(
                                (game_id, col, row, int(g.cells[col, row]), turn, roll)
                            )

                if g.actions is not None:
                    retci_snimki.append((game_id, sort_dice, g.actions))

            self._db.executemany(
                "INSERT INTO game_cells (game_id, col, row, score, turn, roll)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                retci_polja,
            )
            self._db.executemany(
                "INSERT INTO game_replays (game_id, sort_dice, actions) VALUES (?, ?, ?)",
                retci_snimki,
            )

            self._db.execute("COMMIT")
        except BaseException as e:
            # BaseException hvata i KeyboardInterrupt (Ctrl+C), inače transakcija ostane otvorena.
            if self._db.in_transaction:
                self._db.execute("ROLLBACK")
            # Ctrl+C i izlaz programa propuštamo kakvi jesu; samo prave greške postaju StoreError.
            if isinstance(e, Exception):
                raise StoreError(f"upis partija nije uspio: {e}") from e
            raise

    def players(self) -> pl.DataFrame:
        """Svi stupci tablice `players`."""
        retci = self._sql(
            "SELECT id, name, generation, kind, spec, created_at FROM players ORDER BY id"
        ).fetchall()

        shema = {
            "id": pl.Int64,
            "name": pl.String,
            "generation": pl.Int64,
            "kind": pl.String,
            "spec": pl.String,
            "created_at": pl.String,
        }
        return pl.DataFrame(retci, schema=shema, orient="row")

    def runs(self, *, player_name: str | None = None, kind: str | None = None) -> pl.DataFrame:
        """Runovi s podacima igrača i `games_done`, najnoviji prvi."""
        shema = {
            "run_id": pl.Int64,
            "player_id": pl.Int64,
            "player_name": pl.String,
            "generation": pl.Int64,
            "player_kind": pl.String,
            "kind": pl.String,
            "label": pl.String,
            "status": pl.String,
            "base_seed": pl.UInt64,
            "games_requested": pl.Int64,
            "games_done": pl.Int64,
            "sort_dice": pl.Boolean,
            "num_players": pl.Int64,
            "rules_version": pl.String,
            "started_at": pl.String,
            "finished_at": pl.String,
        }

        uvjeti = []
        parametri = []

        if player_name is not None:
            uvjeti.append("p.name = ?")
            parametri.append(player_name)
        if kind is not None:
            uvjeti.append("r.kind = ?")
            parametri.append(kind)

        where = ""
        if uvjeti:
            where = "WHERE " + " AND ".join(uvjeti)

        upit = f"""
            SELECT r.id, r.player_id, p.name, p.generation, p.kind,
                   r.kind, r.label, r.status, r.base_seed, r.games_requested,
                   COUNT(g.id), r.sort_dice, r.num_players, r.rules_version,
                   r.started_at, r.finished_at
            FROM runs r
            JOIN players p ON p.id = r.player_id
            LEFT JOIN games g ON g.run_id = r.id
            {where}
            GROUP BY r.id
            ORDER BY r.started_at DESC, r.id DESC
        """
        retci = self._sql(upit, parametri).fetchall()

        pretvoreni = []
        for redak in retci:
            redak = list(redak)
            if redak[8] is not None:
                redak[8] = i64_u_u64(redak[8])
            redak[11] = bool(redak[11])
            pretvoreni.append(redak)

        return pl.DataFrame(pretvoreni, schema=shema, orient="row")

    def game_totals(self, run_ids: Sequence[int]) -> pl.DataFrame:
        """Partije zadanih runova, sortirano po `run_id, game_index`; seed kao u64."""
        shema = {
            "game_id": pl.Int64,
            "run_id": pl.Int64,
            "game_index": pl.Int64,
            "seed": pl.UInt64,
            "total": pl.Int64,
            "upper_bonus_count": pl.Int64,
            "zero_count": pl.Int64,
            "announce_success": pl.Int64,
            "train_step": pl.Int64,
            "finished_at": pl.String,
        }

        if len(run_ids) == 0:
            return pl.DataFrame([], schema=shema, orient="row")

        upitnici = ", ".join("?" * len(run_ids))
        retci = self._sql(
            f"SELECT id, run_id, game_index, seed, total, upper_bonus_count, zero_count,"
            f" announce_success, train_step, finished_at"
            f" FROM games WHERE run_id IN ({upitnici})"
            f" ORDER BY run_id, game_index",
            [int(r) for r in run_ids],
        ).fetchall()

        pretvoreni = []
        for redak in retci:
            redak = list(redak)
            redak[3] = i64_u_u64(redak[3])
            pretvoreni.append(redak)

        return pl.DataFrame(pretvoreni, schema=shema, orient="row")

    def cell_stats(self, run_id: int) -> pl.DataFrame:
        """Toplinska mapa: `col, row, mean_score, zero_rate, n` (56 redaka)."""
        retci = self._sql(
            """
            SELECT c.col, c.row,
                   AVG(c.score),
                   AVG(c.score = 0),
                   COUNT(*)
            FROM game_cells c
            JOIN games g ON g.id = c.game_id
            WHERE g.run_id = ?
            GROUP BY c.col, c.row
            ORDER BY c.col, c.row
            """,
            (run_id,),
        ).fetchall()

        shema = {
            "col": pl.Int64,
            "row": pl.Int64,
            "mean_score": pl.Float64,
            "zero_rate": pl.Float64,
            "n": pl.Int64,
        }
        return pl.DataFrame(retci, schema=shema, orient="row")

    def game_cells(self, run_id: int) -> pl.DataFrame:
        """Sva polja svih partija runa: `game_id, col, row, score, turn, roll`."""
        # 1. Polja svih partija zadanog runa.
        retci = self._sql(
            """
            SELECT c.game_id, c.col, c.row, c.score, c.turn, c.roll
            FROM game_cells c
            JOIN games g ON g.id = c.game_id
            WHERE g.run_id = ?
            ORDER BY c.game_id, c.col, c.row
            """,
            (run_id,),
        ).fetchall()

        # 2. DataFrame.
        shema = {
            "game_id": pl.Int64,
            "col": pl.Int64,
            "row": pl.Int64,
            "score": pl.Int64,
            "turn": pl.Int64,
            "roll": pl.Int64,
        }
        return pl.DataFrame(retci, schema=shema, orient="row")

    def tournaments(self) -> pl.DataFrame:
        """Svi turniri s brojem partija (`matches`), najnoviji prvi."""
        shema = {
            "tournament_id": pl.Int64,
            "label": pl.String,
            "format": pl.String,
            "games_per_pairing": pl.Int64,
            "base_seed": pl.UInt64,
            "seed_mode": pl.String,
            "status": pl.String,
            "started_at": pl.String,
            "finished_at": pl.String,
            "matches": pl.Int64,
        }

        # LEFT JOIN zadrži i turnir koji još nema nijednu partiju.
        retci = self._sql(
            """
            SELECT t.id, t.label, t.format, t.games_per_pairing, t.base_seed, t.seed_mode,
                   t.status, t.started_at, t.finished_at, COUNT(m.id)
            FROM tournaments t
            LEFT JOIN matches m ON m.tournament_id = t.id
            GROUP BY t.id
            ORDER BY t.id DESC
            """
        ).fetchall()

        pretvoreni = []
        for redak in retci:
            pretvoreni.append((*redak[:4], i64_u_u64(redak[4]), *redak[5:]))
        return pl.DataFrame(pretvoreni, schema=shema, orient="row")

    def match_results(
        self,
        *,
        tournament_id: int | None = None,
        run_id: int | None = None,
        human: bool = False,
    ) -> pl.DataFrame:
        """Rezultati partija više igrača, jedan redak po sjedalu.

        Bez filtra vraća samo turnirske partije, jer samo one ulaze u ljestvicu (D58).
        """
        broj_filtara = 0
        uvjet = "m.tournament_id IS NOT NULL"
        parametri: tuple[int, ...] = ()
        if tournament_id is not None:
            broj_filtara += 1
            uvjet = "m.tournament_id = ?"
            parametri = (tournament_id,)
        if run_id is not None:
            broj_filtara += 1
            uvjet = "m.run_id = ?"
            parametri = (run_id,)
        if human:
            broj_filtara += 1
            uvjet = "m.tournament_id IS NULL AND m.run_id IS NULL"
            parametri = ()
        if broj_filtara > 1:
            raise ValueError("zadaj najviše jedan filtar: tournament_id, run_id ili human")

        shema = {
            "match_id": pl.Int64,
            "match_index": pl.Int64,
            "round": pl.Int64,
            "tournament_id": pl.Int64,
            "run_id": pl.Int64,
            "seat": pl.Int64,
            "player_id": pl.Int64,
            "player": pl.String,
            "seed": pl.UInt64,
            "total": pl.Int64,
            "rank": pl.Int64,
        }
        retci = self._sql(
            f"""
            SELECT m.id, m.match_index, m.round, m.tournament_id, m.run_id,
                   mp.seat, mp.player_id, p.name, p.generation, mp.seed, mp.total, mp.rank
            FROM matches m
            JOIN match_players mp ON mp.match_id = m.id
            JOIN players p ON p.id = mp.player_id
            WHERE {uvjet}
            ORDER BY m.id, mp.seat
            """,
            parametri,
        ).fetchall()

        pretvoreni = []
        for redak in retci:
            ime, generacija, seed, total, rank = redak[7:]
            if generacija is not None:
                ime = f"{ime}#{generacija}"
            pretvoreni.append((*redak[:7], ime, i64_u_u64(seed), total, rank))
        return pl.DataFrame(pretvoreni, schema=shema, orient="row")

    def match_replay(self, match_id: int) -> MultiReplay:
        """Snimka partije više igrača `match_id`."""
        retci = self._sql(
            "SELECT seed FROM match_players WHERE match_id = ? ORDER BY seat", (match_id,)
        ).fetchall()
        if len(retci) == 0:
            raise StoreError(f"Partija {match_id} ne postoji")

        snimka = self._sql(
            "SELECT sort_dice, actions FROM match_replays WHERE match_id = ?", (match_id,)
        ).fetchone()
        if snimka is None:
            raise StoreError(f"Partija {match_id} nema snimku")

        seedovi = []
        for redak in retci:
            seedovi.append(i64_u_u64(redak[0]))
        sort_dice, actions = snimka
        return MultiReplay(seeds=seedovi, sort_dice=bool(sort_dice), actions=actions)

    def replay(self, game_id: int) -> Replay:
        """Snimka partije `game_id`."""
        partija = self._sql("SELECT seed FROM games WHERE id = ?", (game_id,)).fetchone()
        if partija is None:
            raise StoreError(f"Partija {game_id} ne postoji")

        snimka = self._sql(
            "SELECT sort_dice, actions FROM game_replays WHERE game_id = ?", (game_id,)
        ).fetchone()
        if snimka is None:
            # Partija postoji, ali je spremljena bez snimke (npr. yamb eval --no-replays).
            raise StoreError(f"Partija {game_id} nema snimku")

        sort_dice, actions = snimka
        return Replay(seed=i64_u_u64(partija[0]), sort_dice=bool(sort_dice), actions=actions)

    def live_games_since(self, run_id: int, after_game_index: int) -> pl.DataFrame:
        """Partije s `game_index > after_game_index`, po redu (za uživo praćenje)."""
        # 1. Stupci rezultata.
        shema = {
            "game_id": pl.Int64,
            "game_index": pl.Int64,
            "total": pl.Int64,
            "upper_bonus_count": pl.Int64,
            "zero_count": pl.Int64,
            "announce_success": pl.Int64,
            "train_step": pl.Int64,
            "finished_at": pl.String,
        }

        # 2. Partije novije od zadnje pročitane, po redu.
        retci = self._sql(
            """
            SELECT id, game_index, total, upper_bonus_count, zero_count,
                   announce_success, train_step, finished_at
            FROM games
            WHERE run_id = ? AND game_index > ?
            ORDER BY game_index
            """,
            (run_id, after_game_index),
        ).fetchall()

        # 3. DataFrame.
        return pl.DataFrame(retci, schema=shema, orient="row")

    def close(self) -> None:
        """Zatvori vezu s bazom."""
        self._db.close()

    def __enter__(self) -> "ResultStore":
        return self

    def __exit__(
        self,
        tip: type[BaseException] | None,
        greska: BaseException | None,
        trag: TracebackType | None,
    ) -> None:
        self.close()
