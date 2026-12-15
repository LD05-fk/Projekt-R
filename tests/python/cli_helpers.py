"""Pomoćne funkcije za testove naredbi `yamb` (CLI-01, a kasnije i CLI-02 i CLI-03)."""

from typing import Any

from yamb_env.actions import decode
from yamb_env.env import YambEnv
from yamb_env.players import load_player

# kodovi koje ispisuje action_to_command (indeks = stupac odnosno redak)
KOD_STUPCA = ("d", "g", "s", "n")
KOD_RETKA = (
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "max",
    "min",
    "2p",
    "tris",
    "skala",
    "full",
    "poker",
    "yamb",
)


def action_to_command(action: int, obs: dict[str, Any]) -> str:
    """Obrnuto od `parse_command`: akcija -> naredba koju bi igrač upisao."""
    d = decode(action)

    if d.kind == "reroll":
        assert d.mask is not None
        pozicije = []
        for i in range(5):
            # bit i postavljen -> kockica na poziciji i + 1 se baca
            if d.mask & (1 << i):
                pozicije.append(str(i + 1))
        return "b " + " ".join(pozicije)

    assert d.row is not None
    if d.kind == "write":
        assert d.col is not None
        return f"u {KOD_STUPCA[d.col]} {KOD_RETKA[d.row]}"
    return f"n {KOD_RETKA[d.row]}"


def odigraj_bota(spec: str, seed_partije: int, **kwargs: Any) -> tuple[list[int], int]:
    """Odigraj cijelu partiju igrača `spec` kroz YambEnv: vrati akcije i konačni rezultat."""
    igrac = load_player(spec, **kwargs)
    igrac.reset()
    env = YambEnv()
    obs, info = env.reset(seed=seed_partije)
    akcije = []
    gotovo = False
    while not gotovo:
        akcija = igrac.act(obs, info["action_mask"])
        akcije.append(akcija)
        obs, _, gotovo, _, info = env.step(akcija)
    return akcije, int(info["episode"]["total"])


class LosBot:
    """Igrač koji uvijek vraća akciju 0 (nedopuštenu u prvom potezu)."""

    name = "los"
    generation = None

    def reset(self) -> None:
        pass

    def act(self, obs: dict[str, Any], action_mask: Any) -> int:
        return 0
