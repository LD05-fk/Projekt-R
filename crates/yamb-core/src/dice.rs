//! Bacanje kockica

use rand::RngExt;
use rand_pcg::Pcg64Mcg;

pub(crate) fn roll_all(dice: &mut [u8; 5], rng: &mut Pcg64Mcg) {
    for d in dice.iter_mut() {
        *d = rng.random_range(1..=6);
    }
}

#[allow(dead_code)]
pub(crate) fn reroll(dice: &mut [u8; 5], positions: u8, rng: &mut Pcg64Mcg) {
    for (i, d) in dice.iter_mut().enumerate() {
        if positions >> i & 1 == 1 {
            *d = rng.random_range(1..=6);
        }
    }
}

pub(crate) fn sorted(dice: [u8; 5]) -> [u8; 5] {
    let mut d = dice;
    d.sort();
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::new_rng;

    #[test]
    fn reroll_maska_0_ne_mijenja_nista() {
        let mut rng = new_rng(42);
        let mut dice = [1, 2, 3, 4, 5];
        let rng_prije = rng.clone();

        reroll(&mut dice, 0, &mut rng);

        assert_eq!(dice, [1, 2, 3, 4, 5]);
        assert_eq!(rng, rng_prije);
    }

    #[test]
    fn sorted_radi() {
        assert_eq!(sorted([5, 4, 3, 2, 1]), [1, 2, 3, 4, 5]);
    }

    #[test]
    fn roll_all_kockice_u_rasponu() {
        let mut rng = new_rng(42);
        let mut dice = [0; 5];

        roll_all(&mut dice, &mut rng);

        for d in dice {
            assert!((1..=6).contains(&d));
        }
    }

    #[test]
    fn reroll_baca_samo_odabrane_kockice() {
        let mut rng = new_rng(42);
        let mut dice = [1, 2, 3, 4, 5];

        reroll(&mut dice, 0b00001, &mut rng);

        assert_eq!(dice[1..], [2, 3, 4, 5]);
        assert!((1..=6).contains(&dice[0]));
    }
}
