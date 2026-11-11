"""Model gledanja partije: igrač (bot ili agent) igra, a sučelje v2 pokazuje odluke."""

from yamb_env.actions import decode
from yamb_env.cli.tui.model import Igra, Upis
from yamb_env.errors import IllegalActionError
from yamb_env.players import Player, obs_mode_of

GLEDANJE = "Gledaš partiju: Enter ili Space za sljedeću odluku."


class Gledanje(Igra):
    """Model `Igra` (CLI-01-FE2) u kojem akcije bira igrač, a ne čovjek."""

    def __init__(self, igrac: Player, ime: str, seed: int | None) -> None:
        super().__init__(seed, False)
        self.igrac = igrac
        self.ime = ime
        self.igrac.reset()

    def korak_bota(self) -> Upis | None:
        """Jedna odluka igrača: bacanje, najava ili upis (Upis na upisu, inače None)."""
        oblik = obs_mode_of(self.igrac)
        opazanje = self.env.observe_as(oblik)
        maska = self.info["action_mask"]
        akcija = self.igrac.act(opazanje, maska)

        if not maska[akcija]:
            potez = int(self.obs["turn"]) + 1
            raise IllegalActionError(
                f"Igrač {self.ime} vratio je nedopuštenu akciju {akcija} u potezu {potez}."
            )

        d = decode(akcija)
        if d.kind == "write":
            assert d.col is not None
            assert d.row is not None
            self.kursor = (d.col, d.row)
        elif d.kind == "announce":
            assert d.row is not None
            self.kursor = (3, d.row)

        return self._korak(akcija)

    def zadrzi(self, i: int) -> str | None:
        return GLEDANJE

    def baci(self) -> str | None:
        return GLEDANJE

    def primarna(self) -> Upis | str | None:
        return GLEDANJE

    def najavi(self) -> str | None:
        return GLEDANJE

    def naredba(self, tekst: str) -> Upis | str | None:
        return GLEDANJE
