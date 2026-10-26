"""Unit testovi naredbe `yamb play`: parser, objašnjenja, prikaz i petlja igre (CLI-01-FE).

Poruke o greškama provjeravaju se slovo po slovo prema CLI-01-DES
(`dokumentacija/07-dashboard-i-terminal.md` §Poruke o greškama), a ekrani prema stanjima iz
iste datoteke. Izlaz naredbe hvata se bez boja i u širini 100 (`NO_COLOR=1`, `COLUMNS=100`).
Stanja nastaju igranjem pravog `YambEnv` (bez mockova); ručno složena opažanja koriste se
samo za stanja do kojih je igranjem teško doći (pun stupac, popunjena najava).
"""

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from hypothesis import given, note
from hypothesis import strategies as st
from numpy.typing import NDArray
from rich.console import Console, RenderableType
from typer.testing import CliRunner

from yamb_env.actions import announce, reroll, write
from yamb_env.cli import app, play
from yamb_env.cli.play import CommandError, action_to_command, explain_illegal, parse_command
from yamb_env.cli.render import board_view, column_summary, dice_text, hints
from yamb_env.env import YambEnv
from yamb_env.render import render_state

Obs = dict[str, Any]
RUNNER = CliRunner(env={"NO_COLOR": "1", "COLUMNS": "100"})


def pocetak(seed: int = 42) -> tuple[YambEnv, Obs, NDArray[np.bool_]]:
    """Nova partija; vraća env, opažanje i masku početnog stanja."""
    env = YambEnv()
    obs, info = env.reset(seed=seed)
    return env, obs, info["action_mask"]


def korak(env: YambEnv, akcija: int) -> tuple[Obs, NDArray[np.bool_]]:
    """Odigra dopuštenu akciju; vraća novo opažanje i masku."""
    obs, _, _, _, info = env.step(akcija)
    return obs, info["action_mask"]


def rucno_stanje(board: NDArray[np.int16] | None = None, roll: int = 1, announced: int = -1) -> Obs:
    """Ručno složeno opažanje istog oblika kao `YambEnv` (`obs_mode="dict"`)."""
    if board is None:
        board = np.full((4, 14), -1, dtype=np.int16)
    return {
        "board": board,
        "dice": np.array([1, 2, 3, 4, 5], dtype=np.uint8),
        "roll": np.int8(roll),
        "announced": np.int8(announced),
        "turn": np.int16((board != -1).sum()),
    }


def greska(text: str, obs: Obs, mask: NDArray[np.bool_]) -> str:
    """Poruka `CommandError` koju parser baca za `text`."""
    with pytest.raises(CommandError) as info:
        parse_command(text, obs, mask)
    return str(info.value)


def do_prisilne_najave(seed: int = 0) -> tuple[Obs, NDArray[np.bool_]]:
    """Igra odmah upisuje u dolje, gore ili slobodnu dok ne ostane samo stupac najava."""
    env, obs, mask = pocetak(seed)
    for _ in range(42):  # 3 stupca × 14 redaka
        # prvi dopušteni upis u stupce 0–2 (akcije 32–73)
        for a in range(32, 32 + 3 * 14):
            if mask[a]:
                obs, mask = korak(env, a)
                break
    return obs, mask


# --- parser: ispravne naredbe ---


@pytest.mark.parametrize(
    ("text", "akcija"),
    [
        ("b 1 5", reroll(0b10001)),
        ("B  1   5 ", reroll(0b10001)),
        ("b 1 1 5", reroll(0b10001)),
        ("z 2 3 4", reroll(0b10001)),
        ("b 1 2 3 4 5", reroll(31)),
        ("u d", write(0, 0)),
        ("u dolje 1", write(0, 0)),
        ("u g", write(1, 13)),
        ("u gore yamb", write(1, 13)),
        ("u s tris", write(2, 9)),
        ("u slobodna t", write(2, 9)),
        ("u s 2p", write(2, 8)),
        ("u s dva-para", write(2, 8)),
        ("u s dva para", write(2, 8)),
        ("u s sk", write(2, 10)),
        ("n tris", announce(9)),
        ("N YAMB", announce(13)),
        ("n max", announce(6)),
    ],
)
def test_parser_ispravne_naredbe(text: str, akcija: int) -> None:
    _, obs, mask = pocetak()
    assert parse_command(text, obs, mask) == akcija


def test_parser_u_bez_stupca_uz_najavu() -> None:
    env, obs, mask = pocetak()
    obs, mask = korak(env, announce(9))
    assert parse_command("u", obs, mask) == write(3, 9)
    assert parse_command("u n tris", obs, mask) == write(3, 9)


# --- parser: poruke iz CLI-01-DES ---


@pytest.mark.parametrize(
    ("text", "poruka"),
    [
        ("x", "Nepoznata naredba „x”. Upiši ? za pomoć."),
        ("baci 1", "Nepoznata naredba „baci”. Upiši ? za pomoć."),
        ("", "Nepoznata naredba „”. Upiši ? za pomoć."),
        ("b 0", "Pozicije kockica su 1–5."),
        ("b 6", "Pozicije kockica su 1–5."),
        ("z a", "Pozicije kockica su 1–5."),
        ("b -1", "Pozicije kockica su 1–5."),
        ("b ²", "Pozicije kockica su 1–5."),
        ("b", "Odaberi barem jednu kockicu za bacanje."),
        ("z 1 2 3 4 5", "Odaberi barem jednu kockicu za bacanje."),
        (
            "u x tris",
            "Nepoznat stupac „x”. Stupci: dolje (d), gore (g), slobodna (s), najava (n).",
        ),
        (
            "u s x",
            "Nepoznat redak „x”. Redci: 1–6, max, min, 2p, tris, skala, full, poker, yamb.",
        ),
        (
            "n x",
            "Nepoznat redak „x”. Redci: 1–6, max, min, 2p, tris, skala, full, poker, yamb.",
        ),
        (
            "u",
            "U stupac najava upisuje se samo najavljeno polje — najprije n <redak>.",
        ),
        (
            "u n tris",
            "U stupac najava upisuje se samo najavljeno polje — najprije n <redak>.",
        ),
        (
            "u d tris",
            "U stupcu dolje sljedeće je polje 1 (stupac se puni redom odozgo).",
        ),
        (
            "u g 1",
            "U stupcu gore sljedeće je polje yamb (stupac se puni redom odozdo).",
        ),
        (
            "u s",
            "Nepoznat redak „”. Redci: 1–6, max, min, 2p, tris, skala, full, poker, yamb.",
        ),
    ],
)
def test_poruke_na_pocetku_partije(text: str, poruka: str) -> None:
    _, obs, mask = pocetak()
    assert greska(text, obs, mask) == poruka


def test_nema_vise_bacanja() -> None:
    env, obs, mask = pocetak()
    obs, mask = korak(env, reroll(1))
    obs, mask = korak(env, reroll(1))
    assert int(obs["roll"]) == 3
    assert greska("b 1", obs, mask) == "Nema više bacanja (već 3/3) — upiši rezultat."


def test_najava_kasno() -> None:
    env, obs, mask = pocetak()
    obs, mask = korak(env, reroll(1))
    assert greska("n tris", obs, mask) == "Najava je moguća samo odmah nakon 1. bacanja."


def test_vec_najavljeno_imenuje_najavljeni_redak() -> None:
    env, obs, mask = pocetak()
    obs, mask = korak(env, announce(9))
    assert greska("n poker", obs, mask) == "Već si najavio tris."


@pytest.mark.parametrize("text", ["u s 1", "u d", "u n poker"])
def test_upis_mimo_najave(text: str) -> None:
    env, obs, mask = pocetak()
    obs, mask = korak(env, announce(9))
    poruka = "Najavio si tris — moraš upisati u najava · tris (naredba: u)."
    assert greska(text, obs, mask) == poruka


def test_popunjeno_polje() -> None:
    env, obs, mask = pocetak()
    obs, mask = korak(env, write(2, 9))
    vrijednost = int(obs["board"][2, 9])
    poruka = f"Polje slobodna · tris je već popunjeno ({vrijednost})."
    assert greska("u s tris", obs, mask) == poruka


def test_popunjeno_polje_najave() -> None:
    board = np.full((4, 14), -1, dtype=np.int16)
    board[3, 12] = 40
    obs = rucno_stanje(board)
    assert explain_illegal(announce(12), obs) == "Polje najava · poker je već popunjeno (40)."


def test_prisilna_najava() -> None:
    obs, mask = do_prisilne_najave()
    poruka = "Ostao je samo stupac najava: najprije najavi polje (npr. n tris)."
    assert greska("u n tris", obs, mask) == poruka
    assert greska("b 1", obs, mask) == poruka
    # najava je i dalje dopuštena
    assert parse_command("n tris", obs, mask) == announce(9)


@pytest.mark.parametrize(
    ("stupac", "poruka"),
    [
        ("d", "Polje dolje · yamb je već popunjeno (1)."),
        ("g", "Polje gore · 1 je već popunjeno (1)."),
    ],
)
def test_u_dolje_gore_pun_stupac(stupac: str, poruka: str) -> None:
    # pun stupac: poruka o popunjenom zadnjem polju tog stupca
    board = np.full((4, 14), -1, dtype=np.int16)
    board[0] = 1
    board[1] = 1
    mask = np.zeros(102, dtype=np.bool_)
    assert greska(f"u {stupac}", rucno_stanje(board), mask) == poruka


def test_akcija_nula() -> None:
    assert explain_illegal(0, rucno_stanje()) == "Odaberi barem jednu kockicu za bacanje."


def test_opca_poruka_kad_se_pravila_razidu() -> None:
    # upis u prazno polje slobodne je zapravo dopušten; poruka ipak ne smije biti prazna
    poruka = explain_illegal(write(2, 0), rucno_stanje())
    assert poruka == "Potez „upiši 1 u slobodni” sada nije dopušten."


# --- action_to_command ---


@pytest.mark.parametrize(
    ("akcija", "naredba"),
    [
        (reroll(0b10001), "b 1 5"),
        (reroll(31), "b 1 2 3 4 5"),
        (write(0, 0), "u d 1"),
        (write(2, 8), "u s 2p"),
        (write(3, 13), "u n yamb"),
        (announce(10), "n skala"),
    ],
)
def test_action_to_command(akcija: int, naredba: str) -> None:
    assert action_to_command(akcija, rucno_stanje()) == naredba


# --- svojstva nad nasumičnim stanjima ---


@dataclass(frozen=True)
class Igranje:
    """Ulaz koji generira `hypothesis`; ispisuje se kao minimalni primjer pri padu."""

    seed: int
    sort_dice: bool
    indeksi: list[int]


def igranja() -> st.SearchStrategy[Igranje]:
    # duljina se bira posebno, da nastanu i stanja kasno u partiji (prisilna najava)
    indeksi = st.integers(0, 300).flatmap(
        lambda n: st.lists(st.integers(0, 101), min_size=n, max_size=n)
    )
    return st.builds(
        Igranje, seed=st.integers(0, 2**64 - 1), sort_dice=st.booleans(), indeksi=indeksi
    )


def odigraj(p: Igranje) -> tuple[Obs, NDArray[np.bool_]]:
    """Igra `p` do kraja indeksa ili do zadnjeg poteza prije kraja partije."""
    env = YambEnv(sort_dice=p.sort_dice)
    obs, info = env.reset(seed=p.seed)
    akcije = []
    for i in p.indeksi:
        dopustene = np.flatnonzero(info["action_mask"])
        a = int(dopustene[i % len(dopustene)])
        novi_obs, _, gotovo, _, novi_info = env.step(a)
        if gotovo:
            break  # nakon kraja nema dopuštenih akcija; ostaje stanje prije zadnjeg upisa
        obs, info = novi_obs, novi_info
        akcije.append(a)
    note(f"odigrane akcije ({len(akcije)}): {akcije}")
    return obs, info["action_mask"]


@given(igranja())
def test_svojstvo_parser_i_action_to_command(p: Igranje) -> None:
    obs, mask = odigraj(p)
    for a in np.flatnonzero(mask).tolist():
        assert parse_command(action_to_command(a, obs), obs, mask) == a


@given(igranja())
def test_svojstvo_nedopustena_akcija_ima_objasnjenje(p: Igranje) -> None:
    obs, mask = odigraj(p)
    for a in np.flatnonzero(~mask).tolist():
        poruka = explain_illegal(a, obs)
        assert poruka.strip() != ""
        assert not poruka.startswith("Potez „"), f"opća poruka za akciju {a}: {poruka}"
        if a != 0:
            # parser baca istu poruku, pa petlja igre nikad ne pozove env.step
            assert greska(action_to_command(a, obs), obs, mask) == poruka


# --- petlja igre (`yamb play`) ---


def pokreni_play(ulaz: str, *argumenti: str) -> Any:
    return RUNNER.invoke(app, ["play", "--seed", "42", *argumenti], input=ulaz)


def naredbe_cijele_partije(seed: int) -> tuple[list[str], int]:
    """Naredbe nasumičnog igrača za cijelu partiju i njezin konačni rezultat."""
    env = YambEnv()
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    naredbe = []
    gotovo = False
    while not gotovo:
        a = int(rng.choice(np.flatnonzero(info["action_mask"])))
        naredbe.append(action_to_command(a, obs))
        obs, _, gotovo, _, info = env.step(a)
    return naredbe, int(info["episode"]["total"])


def test_cijela_partija() -> None:
    naredbe, ukupno = naredbe_cijele_partije(7)
    rez = RUNNER.invoke(app, ["play", "--seed", "7"], input="\n".join(naredbe) + "\n")
    assert rez.exit_code == 0
    assert "Yamb · seed 7 · potez 56/56 · kraj" in rez.output
    assert f"Kraj partije! Konačni rezultat: {ukupno}" in rez.output
    assert "Istu partiju ponovi s: yamb play --seed 7" in rez.output


def test_zaglavlje_i_dopusteno() -> None:
    rez = pokreni_play("q\n")
    assert "Yamb · seed 42 · potez 1/56 · bacanje 1/3 · najava: —" in rez.output
    assert "Dopušteno:" in rez.output
    assert "Kockice:  [1]" in rez.output


def test_najava_u_zaglavlju() -> None:
    rez = pokreni_play("n tris\nq\n")
    assert "najava: tris" in rez.output
    assert "Najavio si tris — upiši ga sad (u) ili baci ponovno." in rez.output


def test_prekid_q() -> None:
    rez = pokreni_play("q\n")
    assert rez.exit_code == 0
    assert "Partija prekinuta (seed 42)." in rez.output


def test_prekid_eof() -> None:
    rez = pokreni_play("")
    assert rez.exit_code == 1
    assert "Partija prekinuta (seed 42)." in rez.output


def test_pomoc_zamjenjuje_plocu() -> None:
    rez = pokreni_play("?\n\nq\n")
    pomoc, ploca = rez.output.split("Prazan redak (Enter) vraća ploču")
    assert "Pomoć — naredbe  (velika i mala slova nisu bitna)" in pomoc
    assert "Stupci: d dolje · g gore · s slobodna · n najava" in pomoc
    assert "Dopušteno:" not in pomoc.split("Pomoć — naredbe")[1]
    # Enter vraća ploču
    assert "Dopušteno:" in ploca


def test_unsorted() -> None:
    rez = pokreni_play("q\n", "--unsorted")
    assert rez.exit_code == 0


def test_bez_seeda_ispisuje_stvarni_seed() -> None:
    rez = RUNNER.invoke(app, ["play"], input="q\n")
    assert rez.exit_code == 0
    assert "Partija prekinuta (seed " in rez.output


def test_kriv_seed_je_yamb_greska() -> None:
    rez = RUNNER.invoke(app, ["play", "--seed", "-1"])
    assert rez.exit_code == 1
    assert "seed mora biti" in rez.stderr


class BrojiKorake(YambEnv):
    """Pravi `YambEnv` koji broji pozive `step`."""

    koraci = 0

    def step(self, action: int) -> Any:
        BrojiKorake.koraci += 1
        return super().step(action)


def test_greska_unosa_ne_mijenja_stanje(monkeypatch: pytest.MonkeyPatch) -> None:
    BrojiKorake.koraci = 0
    monkeypatch.setattr(play, "YambEnv", BrojiKorake)
    rez = pokreni_play("x\nb 7\nu d tris\n\nq\n")
    assert rez.exit_code == 0
    assert BrojiKorake.koraci == 0
    assert "✗ Nepoznata naredba „x”. Upiši ? za pomoć." in rez.output
    assert "✗ Pozicije kockica su 1–5." in rez.output
    assert "✗ U stupcu dolje sljedeće je polje 1 (stupac se puni redom odozgo)." in rez.output
    # ekran se iscrta nakon svakog unosa (početni, 3 greške, Enter), a poruka ostaje samo
    # do sljedećeg unosa
    assert rez.output.count("Dopušteno:") == 5
    assert rez.output.count("✗ ") == 3


def test_illegal_action_iz_env_step(monkeypatch: pytest.MonkeyPatch) -> None:
    # parser koji (greškom) propusti nedopuštenu akciju 0; env.step baci IllegalActionError
    def kriv_parser(text: str, obs: Obs, mask: NDArray[np.bool_]) -> int:
        return 0

    monkeypatch.setattr(play, "parse_command", kriv_parser)
    rez = pokreni_play("b 1\nq\n")
    assert rez.exit_code == 0
    assert "✗ Odaberi barem jednu kockicu za bacanje." in rez.output


# --- prikaz (`yamb_env.cli.render`) ---


def ispis(objekt: RenderableType) -> str:
    """Tekst koji Rich ispiše za `objekt` u terminalu širine 100, bez boja."""
    console = Console(file=io.StringIO(), width=100, no_color=True)
    console.print(objekt)
    return console.file.getvalue()  # type: ignore[attr-defined]


def test_board_view_je_tekst_render_state() -> None:
    env, obs, _ = pocetak()
    obs, _ = korak(env, write(2, 9))
    t = board_view(obs["board"], obs["dice"], 1, 9, last_written=(2, 9), next_cells={(0, 0)})
    ocekivano = render_state(obs["board"], obs["dice"], 1, 9, highlight=(2, 9), status=False)
    assert t.plain == ocekivano


def test_column_summary_i_kockice() -> None:
    board = np.full((4, 14), -1, dtype=np.int16)
    board[2, 13] = 80
    assert column_summary(board).plain == "UKUPNO: 80"
    kockice = np.array([2, 5, 5, 5, 6], dtype=np.uint8)
    assert dice_text(kockice, 2).plain == "Kockice:  [1] 2   [2] 5   [3] 5   [4] 5   [5] 6"


def test_hints_pocetak_partije() -> None:
    _, obs, mask = pocetak()
    tekst = ispis(hints(obs, mask))
    assert "  bacanje: još 2 (npr. b 1 5 ili z 2 3 4)" in tekst
    assert "  upis:    dolje 1 → " in tekst
    assert "  najava:  n <redak> — slobodno: sva polja" in tekst
    assert max(len(redak) for redak in tekst.splitlines()) <= 100


def test_hints_nakon_treceg_bacanja() -> None:
    env, obs, mask = pocetak()
    obs, mask = korak(env, reroll(1))
    obs, mask = korak(env, reroll(1))
    tekst = ispis(hints(obs, mask))
    assert "  bacanje: nema više (3/3) — upiši rezultat" in tekst
    assert "  najava:  nije moguća (samo odmah nakon 1. bacanja)" in tekst


def test_hints_slobodno_u_najavi() -> None:
    env, obs, mask = pocetak()
    obs, mask = korak(env, announce(9))
    obs, mask = korak(env, write(3, 9))
    tekst = ispis(hints(obs, mask))
    assert "  najava:  n <redak> — slobodno: 1, 2, 3, 4, 5, 6, max, min, dva para, skala" in tekst


def test_hints_najava_aktivna() -> None:
    env, obs, mask = pocetak()
    obs, mask = korak(env, announce(9))
    tekst = ispis(hints(obs, mask))
    assert "  upis:    najava tris → " in tekst
    assert "  Najavio si tris — upiši ga sad (u) ili baci ponovno." in tekst
    assert "slobodna:" not in tekst


def test_hints_prisilna_najava() -> None:
    obs, mask = do_prisilne_najave()
    tekst = ispis(hints(obs, mask))
    assert "  Ostao je samo stupac najava: najprije najavi polje (n <redak>)." in tekst
    assert "  najava:  1, 2, 3" in tekst
    # maska ne dopušta ni bacanje ni upis (P21), pa ih nema ni u popisu
    assert "bacanje:" not in tekst
    assert "upis:" not in tekst


def test_hints_samo_slobodna_i_pun_stupac_najava() -> None:
    board = np.full((4, 14), -1, dtype=np.int16)
    board[0] = 1
    board[1] = 1
    board[3] = 1
    mask = np.zeros(102, dtype=np.bool_)
    mask[write(2, 0)] = True
    tekst = ispis(hints(rucno_stanje(board), mask))
    # bez dolje i gore redak slobodne nosi oznaku „upis:”
    assert "  upis:    slobodna: 1 → 1" in tekst
    assert "  najava:  stupac najava je pun" in tekst
