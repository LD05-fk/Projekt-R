//! Criterion benchmarki koraka igre: `cargo bench -p yamb-core --bench step`.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;
use yamb_core::{
    Batch, BatchOut, Config, FLAT_OBS_DIM, GameState, N_CELLS, ObsOut, Row, bots, scoring,
};

/// Jedna partija: nasumična dopuštena akcija pa `step`; nova partija kad završi.
fn bench_game_step(c: &mut Criterion) {
    let mut seed: u64 = 1;
    let mut state = GameState::new(seed, Config::default());
    let mut rng = Pcg64Mcg::seed_from_u64(7);

    c.bench_function("game_step", |b| {
        b.iter(|| {
            let mask = state.legal_mask();
            let a = bots::random_action(&mask, &mut rng);
            state
                .step(black_box(a))
                .expect("dopuštena akcija mora proći");

            if state.is_over() {
                seed += 1;
                state = GameState::new(seed, Config::default());
            }
        })
    });
}

/// `legal_mask` nad stanjem iz sredine partije.
fn bench_legal_mask(c: &mut Criterion) {
    let mut seed: u64 = 1;
    let mut state = GameState::new(seed, Config::default());
    let mut rng = Pcg64Mcg::seed_from_u64(7);

    for _ in 0..100 {
        let mask = state.legal_mask();
        let a = bots::random_action(&mask, &mut rng);
        state.step(a).expect("dopuštena akcija mora proći");

        if state.is_over() {
            seed += 1;
            state = GameState::new(seed, Config::default());
        }
    }

    c.bench_function("legal_mask", |b| b.iter(|| black_box(&state).legal_mask()));
}

/// `scoring::score` za sve retke nad nekoliko fiksnih bacanja.
fn bench_score(c: &mut Criterion) {
    let rolls: [[u8; 5]; 5] = [
        [1, 2, 3, 4, 5],
        [6, 6, 6, 6, 6],
        [2, 2, 3, 3, 3],
        [1, 3, 4, 4, 6],
        [2, 5, 5, 6, 1],
    ];

    c.bench_function("score", |b| {
        b.iter(|| {
            let mut total: i32 = 0;
            for dice in black_box(&rolls) {
                for &row in Row::ALL.iter() {
                    total += scoring::score(row, dice) as i32;
                }
            }
            total
        })
    });
}

/// `Batch::sample_legal` pa `Batch::step` za n ∈ {1024, 4096, 16384}.
fn bench_batch_step(c: &mut Criterion) {
    let mut g = c.benchmark_group("batch_step");

    for n in [1024usize, 4096, 16384] {
        let mut batch = Batch::new(n, 1, Config::default(), 0).expect("ispravna konfiguracija");

        let mut obs = vec![0.0f32; n * FLAT_OBS_DIM];
        let mut final_obs = vec![0.0f32; n * FLAT_OBS_DIM];
        let mut rewards = vec![0.0f32; n];
        let mut terminated = vec![false; n];
        let mut final_totals = vec![0i32; n];
        let mut final_board = vec![0i16; n * N_CELLS];
        let mut bonus = vec![0i8; n];
        let mut nule = vec![0i8; n];
        let mut najave = vec![0i8; n];
        let mut final_seed = vec![0u64; n];
        let mut akcije = vec![0u8; n];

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

        g.throughput(Throughput::Elements(n as u64));

        g.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                batch.sample_legal(&mut akcije);
                batch
                    .step(black_box(&akcije), &mut out)
                    .expect("dopuštene akcije");
            })
        });
    }

    g.finish();
}

criterion_group!(
    benches,
    bench_game_step,
    bench_legal_mask,
    bench_score,
    bench_batch_step
);
criterion_main!(benches);
