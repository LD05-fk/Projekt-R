"""Seedovi partija, isti kao u Rust jezgri (yamb-core/src/rng.rs)."""

MASKA = 2**64 - 1


def splitmix64(x: int) -> int:
    """Standardni splitmix64: od jednog broja napravi "nasumičan" drugi broj."""
    z = (x + 0x9E3779B97F4A7C15) & MASKA
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASKA
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASKA
    return z ^ (z >> 31)


def game_seed(base_seed: int, i: int) -> int:
    return splitmix64(base_seed ^ i)
