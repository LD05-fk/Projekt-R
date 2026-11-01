"""Widget kućice: objašnjenje polja pod kursorom (§Kućica)."""

from rich.text import Text
from textual.widgets import Static

from yamb_env.cli.tui import boje
from yamb_env.cli.tui.model import OpisPolja

OZNAKE = {
    "dopušteno": ("DOPUŠTENO", boje.SLOBODNA),
    "najava": ("MOŽEŠ NAJAVITI", boje.BODOVI),
    "popunjeno": ("POPUNJENO", boje.PRIGUSENO),
    "nije dopušteno": ("NIJE DOPUŠTENO", boje.GRESKA),
}


class Kucica(Static):
    def prikazi(self, opis: OpisPolja, boja_stupca: str) -> None:
        """Ispuni kućicu za jedno polje."""
        self.border_title = opis.naslov
        self.styles.border_title_color = boja_stupca

        self.styles.border = ("round", boje.OKVIR)

        tekst = Text()
        oznaka, boja_oznake = OZNAKE[opis.stanje]
        tekst.append(f" {oznaka} ", style=f"bold {boje.TINTA} on {boja_oznake}")

        if opis.stanje == "dopušteno":
            tekst.append(" upis donosi ")
            tekst.append(str(opis.bodovi), style=boje.BODOVI)
        elif opis.stanje == "popunjeno":
            tekst.append(" upisano: ")
            tekst.append(str(opis.bodovi), style=boje.BODOVI)

        tekst.append("\n\n")
        tekst.append(opis.pravilo)

        if opis.izracun is not None:
            tekst.append("\n\n")
            tekst.append("Sad: ")
            tekst.append(opis.izracun, style=boje.BODOVI)

        if opis.razlog is not None:
            tekst.append("\n\n")
            tekst.append(opis.razlog, style=boje.GRESKA)

        tekst.append("\n\n")
        tekst.append(opis.napomena, style=boje.PRIGUSENO)
        tekst.append("\n\n")
        tekst.append(opis.tipke, style=boje.PRIGUSENO)

        self.update(tekst)
