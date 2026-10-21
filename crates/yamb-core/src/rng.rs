//! Seedovi partija i generator kockica

use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;

/// Standardni splitmix64: od jednog broja napravi "nasumičan" drugi broj
pub fn splitmix64(broj: u64) -> u64 {
    let mut z = broj.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn game_seed(base_seed: u64, i: u64) -> u64 {
    splitmix64(base_seed ^ i)
}

pub(crate) fn new_rng(seed: u64) -> Pcg64Mcg {
    Pcg64Mcg::seed_from_u64(seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_splitmix64() {
        assert_eq!(splitmix64(0), 0xE220A8397B1DCDAF);
        assert_eq!(game_seed(20261019, 0), 5956274182541815163);
        assert_eq!(game_seed(20261019, 1), 12714201419439376771);
    }
}
