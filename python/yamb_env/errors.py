"""Hijerarhija grešaka okružja Yamb."""


class YambError(Exception):
    """Osnovna klasa svih grešaka okružja."""

    code: str


class IllegalActionError(YambError):
    """Akcija nije dopuštena u trenutnom stanju igre."""

    code = "ILLEGAL_ACTION"

    def __init__(self, poruka: str, index: int | None = None) -> None:
        super().__init__(poruka)
        self.index = index


class InvalidActionError(YambError):
    code = "INVALID_ACTION"


class GameOverError(YambError):
    code = "GAME_OVER"


class InvalidConfigError(YambError):
    code = "INVALID_CONFIG"


class PlayerSpecError(YambError):
    code = "PLAYER_SPEC"


class StoreError(YambError):
    code = "STORE_ERROR"


class ReplayError(YambError):
    code = "REPLAY_MISMATCH"
