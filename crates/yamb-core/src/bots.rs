//! Jednostavni botovi

use crate::{Action, N_ACTIONS};
use rand::{Rng, RngExt};

/// Jednoliko nasumična dopuštena akcija; troši točno jedno izvlačenje iz `rng`.
pub fn random_action(mask: &[bool; N_ACTIONS], rng: &mut impl Rng) -> Action {
    let mut k = 0;
    for &el in mask.iter() {
        if el {
            k += 1;
        }
    }

    if k == 0 {
        panic!("random_action: nema dopuštenih akcija");
    }

    let j = rng.random_range(0..k);
    let mut count = 0;
    for (i, &el) in mask.iter().enumerate() {
        if el {
            if count == j {
                return Action(i as u8);
            }
            count += 1;
        }
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::new_rng;

    #[test]
    fn jedina_dopustena_akcija_uvijek_vraca_nju() {
        let mut mask = [false; N_ACTIONS];
        mask[97] = true;
        let mut rng = new_rng(1);
        for _ in 0..100 {
            assert_eq!(random_action(&mask, &mut rng), Action(97));
        }
    }

    #[test]
    #[should_panic(expected = "random_action: nema dopuštenih akcija")]
    fn prazna_maska_izaziva_panic() {
        random_action(&[false; N_ACTIONS], &mut new_rng(1));
    }
}
