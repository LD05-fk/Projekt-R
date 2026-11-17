//! `Batch::step` ne alocira na heapu (ENV-04-BE).
//!
//! Zasebna datoteka jer `#[global_allocator]` vrijedi za cijeli test-program:
//! ovdje je jedini test, pa brojač ne broji tuđe alokacije.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use yamb_core::{Batch, BatchOut, Config, FLAT_OBS_DIM, N_CELLS, ObsOut};

/// Sistemski alokator koji broji pozive `alloc` (sa svih dretvi).
struct Brojac;

static ALOKACIJE: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Brojac {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALOKACIJE.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALOKATOR: Brojac = Brojac;

#[test]
fn step_ne_alocira() {
    let n = 64;
    let mut b = Batch::new(n, 1, Config::default(), 4).unwrap();

    let mut obs = vec![0.0; n * FLAT_OBS_DIM];
    let mut final_obs = vec![0.0; n * FLAT_OBS_DIM];
    let mut rewards = vec![0.0; n];
    let mut terminated = vec![false; n];
    let mut final_totals = vec![0; n];
    let mut final_board = vec![0; n * N_CELLS];
    let mut bonus = vec![0; n];
    let mut nule = vec![0; n];
    let mut najave = vec![0; n];
    let mut final_seed = vec![0; n];
    let mut akcije = vec![0; n];

    let mut korak = |b: &mut Batch, akcije: &mut [u8]| {
        b.sample_legal(akcije);
        let mut out = BatchOut {
            obs: ObsOut::Flat(&mut obs),
            final_obs: ObsOut::Flat(&mut final_obs),
            rewards: &mut rewards,
            terminated: &mut terminated,
            final_totals: &mut final_totals,
            final_board: &mut final_board,
            final_upper_bonus_count: &mut bonus,
            final_zero_count: &mut nule,
            final_announce_success: &mut najave,
            final_seed: &mut final_seed,
        };
        b.step(akcije, &mut out).unwrap();
    };

    // Zagrijavanje: rayon pri prvom poslu pokrene dretve i alocira svoje strukture
    for _ in 0..10 {
        korak(&mut b, &mut akcije);
    }

    // 500 koraka po 64 partije: sigurno uključuje i završene partije (autoreset)
    let koraka = 500;
    let prije = ALOKACIJE.load(Ordering::Relaxed);
    for _ in 0..koraka {
        korak(&mut b, &mut akcije);
    }
    let alokacije = ALOKACIJE.load(Ordering::Relaxed) - prije;

    // Jedina dopuštena alokacija je rayonova, ne naša: red poslova (crossbeam Injector)
    // alocira novi blok na svakih 63 poziva `install` izvan bazena dretvi. Petlja zove
    // install 3 puta po koraku (sample_legal, provjeri, step). Alokacija po koraku ili
    // po partiji dala bi barem 500, odnosno 32 000 alokacija.
    let dopusteno = (koraka * 3_usize).div_ceil(63);
    assert!(
        alokacije <= dopusteno,
        "step je alocirao {alokacije} puta (dopušteno {dopusteno}, samo rayonov red poslova)"
    );
}
