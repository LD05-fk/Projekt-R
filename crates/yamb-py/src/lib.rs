//! PyO3 most između `yamb-core` i Python paketa `yamb_env` (modul `yamb_env._core`).

use numpy::ndarray::{Array2, Array3, arr0};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadwriteArray1, PyReadwriteArray2, PyReadwriteArray3,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use yamb_core::{
    Action, BatchOut, Config, FLAT_OBS_DIM, GameState, MULTI_FLAT_OBS_DIM, MultiObsDictMut,
    N_ACTIONS, N_CELLS, N_COLS, N_DICE, N_ROWS, ObsDictMut, ObsOut, Replay, RewardMode, Row,
    scoring,
};

/// Napravi instancu klase `ime_klase` iz `yamb_env.errors` kao `PyErr`.
fn python_greska(py: Python<'_>, ime_klase: &str, poruka: String) -> PyErr {
    let napravi = || -> PyResult<PyErr> {
        let klasa = py.import("yamb_env.errors")?.getattr(ime_klase)?;
        let objekt = klasa.call1((poruka,))?;
        Ok(PyErr::from_value(objekt))
    };
    napravi().unwrap_or_else(|e| e)
}

/// Pretvori grešku iz `yamb-core` u odgovarajuću Python iznimku.
fn u_python(py: Python<'_>, e: yamb_core::Error) -> PyErr {
    use yamb_core::Error;
    let ime = match e {
        Error::IllegalAction(_) => "IllegalActionError",
        Error::InvalidAction(_) => "InvalidActionError",
        Error::GameOver => "GameOverError",
        Error::InvalidConfig(_) => "InvalidConfigError",
    };
    python_greska(py, ime, e.to_string())
}

/// Tekst `reward_mode` iz Pythona u `RewardMode`; dijele ga `Game` i `Batch`.
fn procitaj_reward_mode(py: Python<'_>, reward_mode: &str) -> PyResult<RewardMode> {
    match reward_mode {
        "dense" => Ok(RewardMode::Dense),
        "sparse" => Ok(RewardMode::Sparse),
        ostalo => Err(python_greska(
            py,
            "InvalidConfigError",
            format!("neispravan reward_mode '{ostalo}' (dopušteno 'dense' ili 'sparse')"),
        )),
    }
}

/// Akcija iz Pythona; krivi tip ili broj izvan `u8` je `InvalidActionError`.
fn procitaj_akciju(py: Python<'_>, a: &Bound<'_, PyAny>) -> PyResult<u8> {
    a.extract().map_err(|_| {
        python_greska(
            py,
            "InvalidActionError",
            format!("neispravna akcija {a} (dopušteno 0-101)"),
        )
    })
}

/// Kopija ploče kao NumPy polje `int16[4, 14]`.
fn ploca_u_numpy<'py>(py: Python<'py>, ploca: &[[i16; 14]; 4]) -> Bound<'py, PyArray2<i16>> {
    let polja: Vec<i16> = ploca.iter().flatten().copied().collect();
    Array2::from_shape_vec((N_COLS, N_ROWS), polja)
        .expect("ploča ima točno 4 * 14 polja")
        .into_pyarray(py)
}

#[pyclass]
pub struct Game {
    stanje: GameState,
}

#[pymethods]
impl Game {
    #[new]
    fn new(
        py: Python<'_>,
        seed: &Bound<'_, PyAny>,
        sort_dice: bool,
        reward_mode: &str,
    ) -> PyResult<Game> {
        let seed: u64 = seed.extract().map_err(|_| {
            python_greska(
                py,
                "InvalidConfigError",
                format!("neispravan seed {seed} (dopušteno 0 do 2^64-1)"),
            )
        })?;

        let reward_mode = procitaj_reward_mode(py, reward_mode)?;

        Ok(Game {
            stanje: GameState::new(
                seed,
                Config {
                    sort_dice,
                    reward_mode,
                },
            ),
        })
    }

    /// Odigraj akciju; vraća `(reward, done)`.
    fn step(&mut self, py: Python<'_>, a: &Bound<'_, PyAny>) -> PyResult<(i32, bool)> {
        let a = procitaj_akciju(py, a)?;
        let ishod = self.stanje.step(Action(a)).map_err(|e| u_python(py, e))?;
        Ok((ishod.reward, ishod.done))
    }

    fn total(&self) -> i32 {
        self.stanje.total()
    }

    /// Maska dopuštenih akcija, `bool[102]`.
    fn legal_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        PyArray1::from_slice(py, &self.stanje.legal_mask())
    }

    /// Kopija ploče, `int16[4, 14]`; `-1` je prazno polje.
    fn board<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i16>> {
        ploca_u_numpy(py, self.stanje.board())
    }

    /// Zbrojevi po stupcu, `int32[4, 5]`: upper, bonus, middle, lower, total.
    fn column_totals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i32>> {
        let v: Vec<i32> = self
            .stanje
            .column_totals()
            .iter()
            .flat_map(|c| [c.upper, c.bonus, c.middle, c.lower, c.total])
            .collect();
        Array2::from_shape_vec((4, 5), v)
            .expect("4 stupca * 5 zbrojeva")
            .into_pyarray(py)
    }

    /// Opažanje kao rječnik NumPy polja, preko `write_obs_dict`; svaki poziv
    /// vraća nove kopije, pa izmjena opažanja ne dira stanje igre.
    fn obs_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut board = [0i16; N_CELLS];
        let mut dice = [0u8; N_DICE];
        let (mut roll, mut announced, mut turn) = (0i8, 0i8, 0i16);
        self.stanje.write_obs_dict(ObsDictMut {
            board: &mut board,
            dice: &mut dice,
            roll: &mut roll,
            announced: &mut announced,
            turn: &mut turn,
        });

        let board = Array2::from_shape_vec((N_COLS, N_ROWS), board.to_vec())
            .expect("ploča ima točno 4 * 14 polja");

        let d = PyDict::new(py);
        d.set_item("board", board.into_pyarray(py))?;
        d.set_item("dice", PyArray1::from_slice(py, &dice))?;
        d.set_item("roll", arr0(roll).into_pyarray(py))?;
        d.set_item("announced", arr0(announced).into_pyarray(py))?;
        d.set_item("turn", arr0(turn).into_pyarray(py))?;
        Ok(d)
    }

    /// Opažanje kao `float32[164]` (raspored: data-model.md §Opažanje), preko
    /// `write_obs_flat`; svaki poziv vraća novo polje.
    fn obs_flat<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        let mut v: Vec<f32> = vec![0.0; FLAT_OBS_DIM];
        self.stanje.write_obs_flat(&mut v);
        v.into_pyarray(py)
    }
}

/// NumPy bufferi opažanja za svih n partija; alociraju se jednom, u `Batch::new`.
enum ObsBufferi {
    Dict {
        board: Py<PyArray3<i16>>,    // (n, 4, 14)
        dice: Py<PyArray2<u8>>,      // (n, 5)
        roll: Py<PyArray1<i8>>,      // (n,)
        announced: Py<PyArray1<i8>>, // (n,)
        turn: Py<PyArray1<i16>>,     // (n,)
    },
    Flat(Py<PyArray2<f32>>), // (n, 164)
}

/// Pisivi pogledi na `ObsBufferi` dok traje jedan poziv u Rust.
/// Dok pogled postoji, numpy ne dopušta drugi pisivi pogled na isto polje.
enum ObsPogledi<'py> {
    Dict {
        board: PyReadwriteArray3<'py, i16>,
        dice: PyReadwriteArray2<'py, u8>,
        roll: PyReadwriteArray1<'py, i8>,
        announced: PyReadwriteArray1<'py, i8>,
        turn: PyReadwriteArray1<'py, i16>,
    },
    Flat(PyReadwriteArray2<'py, f32>),
}

impl ObsBufferi {
    /// Nulti bufferi za n partija u načinu `obs_mode` ("dict" ili "flat").
    fn novi(py: Python<'_>, n: usize, obs_mode: &str) -> PyResult<ObsBufferi> {
        match obs_mode {
            "dict" => Ok(ObsBufferi::Dict {
                board: PyArray3::zeros(py, [n, N_COLS, N_ROWS], false).unbind(),
                dice: PyArray2::zeros(py, [n, N_DICE], false).unbind(),
                roll: PyArray1::zeros(py, n, false).unbind(),
                announced: PyArray1::zeros(py, n, false).unbind(),
                turn: PyArray1::zeros(py, n, false).unbind(),
            }),
            "flat" => Ok(ObsBufferi::Flat(
                PyArray2::zeros(py, [n, FLAT_OBS_DIM], false).unbind(),
            )),
            ostalo => Err(python_greska(
                py,
                "InvalidConfigError",
                format!("neispravan obs_mode '{ostalo}' (dopušteno 'dict' ili 'flat')"),
            )),
        }
    }

    /// Pisivi pogledi na sve buffere.
    fn pogledi<'py>(&self, py: Python<'py>) -> ObsPogledi<'py> {
        match self {
            ObsBufferi::Dict {
                board,
                dice,
                roll,
                announced,
                turn,
            } => ObsPogledi::Dict {
                board: board.bind(py).readwrite(),
                dice: dice.bind(py).readwrite(),
                roll: roll.bind(py).readwrite(),
                announced: announced.bind(py).readwrite(),
                turn: turn.bind(py).readwrite(),
            },
            ObsBufferi::Flat(v) => ObsPogledi::Flat(v.bind(py).readwrite()),
        }
    }

    /// Buffere kao Python objekt: rječnik polja ("dict") ili jedno polje ("flat").
    /// Vraća ISTE NumPy objekte, ne kopije (`clone` kopira samo referencu).
    fn u_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            ObsBufferi::Dict {
                board,
                dice,
                roll,
                announced,
                turn,
            } => {
                let d = PyDict::new(py);
                d.set_item("board", board.bind(py).clone())?;
                d.set_item("dice", dice.bind(py).clone())?;
                d.set_item("roll", roll.bind(py).clone())?;
                d.set_item("announced", announced.bind(py).clone())?;
                d.set_item("turn", turn.bind(py).clone())?;
                Ok(d.into_any())
            }
            ObsBufferi::Flat(v) => Ok(v.bind(py).clone().into_any()),
        }
    }
}

impl ObsPogledi<'_> {
    /// Slice-ovi za `yamb_core::ObsOut`, posuđeni iz pogleda.
    fn kao_obs_out(&mut self) -> PyResult<ObsOut<'_>> {
        match self {
            ObsPogledi::Dict {
                board,
                dice,
                roll,
                announced,
                turn,
            } => Ok(ObsOut::Dict {
                board: board.as_slice_mut()?,
                dice: dice.as_slice_mut()?,
                roll: roll.as_slice_mut()?,
                announced: announced.as_slice_mut()?,
                turn: turn.as_slice_mut()?,
            }),
            ObsPogledi::Flat(v) => Ok(ObsOut::Flat(v.as_slice_mut()?)),
        }
    }
}

/// n partija odjednom (`yamb_core::Batch`) s NumPy bufferima koje Python čita bez kopiranja.
#[pyclass]
pub struct Batch {
    jezgra: yamb_core::Batch,
    /// Vlastita kopija akcija koraka. Python dretva smije mijenjati korisnikovo polje
    /// dok je GIL otpušten, pa bi se akcija mogla promijeniti između provjere i koraka.
    akcije: Vec<u8>,
    obs: ObsBufferi,
    final_obs: ObsBufferi,
    #[pyo3(get)]
    rewards: Py<PyArray1<f32>>,
    #[pyo3(get)]
    terminated: Py<PyArray1<bool>>,
    #[pyo3(get)]
    final_totals: Py<PyArray1<i32>>,
    #[pyo3(get)]
    final_board: Py<PyArray3<i16>>, // (n, 4, 14)
    #[pyo3(get)]
    final_upper_bonus_count: Py<PyArray1<i8>>,
    #[pyo3(get)]
    final_zero_count: Py<PyArray1<i8>>,
    #[pyo3(get)]
    final_announce_success: Py<PyArray1<i8>>,
    #[pyo3(get)]
    final_seed: Py<PyArray1<u64>>,
}

#[pymethods]
impl Batch {
    #[new]
    fn new(
        py: Python<'_>,
        n: usize,
        base_seed: u64,
        sort_dice: bool,
        reward_mode: &str,
        obs_mode: &str,
        num_threads: usize,
    ) -> PyResult<Batch> {
        let config = Config {
            sort_dice,
            reward_mode: procitaj_reward_mode(py, reward_mode)?,
        };
        let jezgra = yamb_core::Batch::new(n, base_seed, config, num_threads)
            .map_err(|e| u_python(py, e))?;
        let obs = ObsBufferi::novi(py, n, obs_mode)?;
        let final_obs = ObsBufferi::novi(py, n, obs_mode)?;

        // Početna opažanja, da obs_buffers() vrijedi i prije prvog koraka
        {
            let mut pogledi = obs.pogledi(py);
            let mut obs_out = pogledi.kao_obs_out()?;
            jezgra.write_obs(&mut obs_out);
        }

        Ok(Batch {
            jezgra,
            akcije: vec![0; n],
            obs,
            final_obs,
            rewards: PyArray1::zeros(py, n, false).unbind(),
            terminated: PyArray1::zeros(py, n, false).unbind(),
            final_totals: PyArray1::zeros(py, n, false).unbind(),
            final_board: PyArray3::zeros(py, [n, N_COLS, N_ROWS], false).unbind(),
            final_upper_bonus_count: PyArray1::zeros(py, n, false).unbind(),
            final_zero_count: PyArray1::zeros(py, n, false).unbind(),
            final_announce_success: PyArray1::zeros(py, n, false).unbind(),
            final_seed: PyArray1::zeros(py, n, false).unbind(),
        })
    }

    /// Bufferi opažanja nakon zadnjeg koraka (isti objekti pri svakom pozivu).
    fn obs_buffers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.obs.u_python(py)
    }

    /// Završna opažanja partija koje su završile u zadnjem koraku (nule za ostale).
    fn final_obs_buffers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.final_obs.u_python(py)
    }

    /// Jedan korak svih partija; rezultat se piše u buffere (bez novih polja), bez GIL-a.
    ///
    /// Dok korak traje, objekt je posuđen za pisanje: poziv bilo koje njegove metode
    /// iz druge Python dretve (npr. `obs_buffers`) tada baca `RuntimeError: Already
    /// mutably borrowed`. Jedan `Batch` smije koristiti samo jedna dretva.
    fn step_into(&mut self, py: Python<'_>, actions: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.jezgra.num_envs();
        let neispravno = || {
            python_greska(
                py,
                "InvalidActionError",
                format!("akcije moraju biti NumPy polje uint8 oblika ({n},)"),
            )
        };
        let akcije: PyReadonlyArray1<u8> = actions.extract().map_err(|_| neispravno())?;
        let akcije = akcije.as_slice().map_err(|_| neispravno())?;
        if akcije.len() != n {
            return Err(neispravno());
        }
        // Kopija dok još držimo GIL; bez GIL-a se koristi samo self.akcije
        self.akcije.copy_from_slice(akcije);

        // Pisivi pogledi moraju nastati prije detach: bez GIL-a se ne smiju dirati Python objekti
        let mut obs = self.obs.pogledi(py);
        let mut final_obs = self.final_obs.pogledi(py);
        let mut rewards = self.rewards.bind(py).readwrite();
        let mut terminated = self.terminated.bind(py).readwrite();
        let mut final_totals = self.final_totals.bind(py).readwrite();
        let mut final_board = self.final_board.bind(py).readwrite();
        let mut bonus = self.final_upper_bonus_count.bind(py).readwrite();
        let mut nule = self.final_zero_count.bind(py).readwrite();
        let mut najave = self.final_announce_success.bind(py).readwrite();
        let mut final_seed = self.final_seed.bind(py).readwrite();

        let mut izlaz = BatchOut {
            obs: obs.kao_obs_out()?,
            final_obs: final_obs.kao_obs_out()?,
            rewards: rewards.as_slice_mut()?,
            terminated: terminated.as_slice_mut()?,
            final_totals: final_totals.as_slice_mut()?,
            final_board: final_board.as_slice_mut()?,
            final_upper_bonus_count: bonus.as_slice_mut()?,
            final_zero_count: nule.as_slice_mut()?,
            final_announce_success: najave.as_slice_mut()?,
            final_seed: final_seed.as_slice_mut()?,
        };

        let jezgra = &mut self.jezgra;
        let akcije = &self.akcije;
        let ishod = py.detach(|| jezgra.step(akcije, &mut izlaz));

        match ishod {
            Ok(()) => Ok(()),
            Err(greska) => {
                let ime = match greska.error {
                    yamb_core::Error::IllegalAction(_) => "IllegalActionError",
                    _ => "InvalidActionError",
                };
                let poruka = format!("partija {}: {}", greska.index, greska.error);
                let iznimka = python_greska(py, ime, poruka);
                iznimka.value(py).setattr("index", greska.index)?;
                Err(iznimka)
            }
        }
    }

    /// Maske dopuštenih akcija u `out` (bool[n, 102]), bez GIL-a.
    fn legal_masks_into(&self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.jezgra.num_envs();
        let neispravno =
            || PyValueError::new_err(format!("out mora biti NumPy polje bool oblika ({n}, 102)"));
        let mut out: PyReadwriteArray2<bool> = out.extract().map_err(|_| neispravno())?;
        if out.as_array().shape() != [n, N_ACTIONS] {
            return Err(neispravno());
        }
        let slice = out.as_slice_mut().map_err(|_| neispravno())?;

        let jezgra = &self.jezgra;
        py.detach(|| jezgra.legal_masks(slice));
        Ok(())
    }

    /// Nasumična dopuštena akcija po partiji u `out` (uint8[n]), bez GIL-a.
    fn sample_legal_into(&mut self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.jezgra.num_envs();
        let neispravno =
            || PyValueError::new_err(format!("out mora biti NumPy polje uint8 oblika ({n},)"));
        let mut out: PyReadwriteArray1<u8> = out.extract().map_err(|_| neispravno())?;
        if out.as_array().len() != n {
            return Err(neispravno());
        }
        let slice = out.as_slice_mut().map_err(|_| neispravno())?;

        let jezgra = &mut self.jezgra;
        py.detach(|| jezgra.sample_legal(slice));
        Ok(())
    }
}

/// Partija 2–4 igrača; nagrada je uvijek dense.
#[pyclass]
pub struct MultiGame {
    jezgra: yamb_core::MultiGame,
    n: u8, // broj igrača
}

impl MultiGame {
    /// Broj sjedala iz Pythona; sjedalo koje ne postoji je `InvalidConfigError`.
    fn procitaj_sjedalo(&self, py: Python<'_>, seat: &Bound<'_, PyAny>) -> PyResult<u8> {
        if let Ok(sjedalo) = seat.extract::<u8>()
            && sjedalo < self.n
        {
            return Ok(sjedalo);
        }
        let zadnje = self.n - 1;
        Err(python_greska(
            py,
            "InvalidConfigError",
            format!("sjedalo {seat} ne postoji (dopušteno 0-{zadnje})"),
        ))
    }
}

#[pymethods]
impl MultiGame {
    #[new]
    fn new(
        py: Python<'_>,
        num_players: &Bound<'_, PyAny>,
        seeds: &Bound<'_, PyAny>,
        sort_dice: bool,
    ) -> PyResult<MultiGame> {
        let n: u8 = num_players.extract().map_err(|_| {
            python_greska(
                py,
                "InvalidConfigError",
                format!("num_players mora biti 2–4, dobiveno {num_players}"),
            )
        })?;
        let seeds: Vec<u64> = seeds.extract().map_err(|_| {
            python_greska(
                py,
                "InvalidConfigError",
                format!("neispravni seedovi {seeds} (dopušten je popis brojeva 0 do 2^64-1)"),
            )
        })?;

        let config = Config {
            sort_dice,
            reward_mode: RewardMode::Dense,
        };
        let jezgra = yamb_core::MultiGame::new(n, &seeds, config).map_err(|e| u_python(py, e))?;
        Ok(MultiGame { jezgra, n })
    }

    fn current_seat(&self) -> u8 {
        self.jezgra.current_seat()
    }

    fn is_over(&self) -> bool {
        self.jezgra.is_over()
    }

    /// Maska sjedala na potezu, `bool[102]`.
    fn legal_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        PyArray1::from_slice(py, &self.jezgra.legal_mask())
    }

    /// Odigraj akciju sjedala na potezu; vraća `(seat, reward, done)`.
    fn step(&mut self, py: Python<'_>, a: &Bound<'_, PyAny>) -> PyResult<(u8, i32, bool)> {
        let a = procitaj_akciju(py, a)?;
        let ishod = self.jezgra.step(Action(a)).map_err(|e| u_python(py, e))?;
        Ok((ishod.seat, ishod.reward, ishod.done))
    }

    /// Opažanje sjedala `seat` kao rječnik NumPy polja (nove kopije pri svakom pozivu).
    fn obs_dict<'py>(
        &self,
        py: Python<'py>,
        seat: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sjedalo = self.procitaj_sjedalo(py, seat)?;
        let mut board = [0i16; N_CELLS];
        let mut dice = [0u8; N_DICE];
        let (mut roll, mut announced, mut turn) = (0i8, 0i8, 0i16);
        let (mut totals, mut filled) = ([0i16; 4], [0i16; 4]);
        let (mut seat, mut num_players) = (0i8, 0i8);
        self.jezgra.write_obs_dict(
            sjedalo,
            MultiObsDictMut {
                board: &mut board,
                dice: &mut dice,
                roll: &mut roll,
                announced: &mut announced,
                turn: &mut turn,
                totals: &mut totals,
                filled: &mut filled,
                seat: &mut seat,
                num_players: &mut num_players,
            },
        );

        let board = Array2::from_shape_vec((N_COLS, N_ROWS), board.to_vec())
            .expect("ploča ima točno 4 * 14 polja");

        let d = PyDict::new(py);
        d.set_item("board", board.into_pyarray(py))?;
        d.set_item("dice", PyArray1::from_slice(py, &dice))?;
        d.set_item("roll", arr0(roll).into_pyarray(py))?;
        d.set_item("announced", arr0(announced).into_pyarray(py))?;
        d.set_item("turn", arr0(turn).into_pyarray(py))?;
        d.set_item("totals", PyArray1::from_slice(py, &totals))?;
        d.set_item("filled", PyArray1::from_slice(py, &filled))?;
        d.set_item("seat", arr0(seat).into_pyarray(py))?;
        d.set_item("num_players", arr0(num_players).into_pyarray(py))?;
        Ok(d)
    }

    /// Opažanje sjedala `seat` kao vektor `float32[174]`.
    fn obs_flat<'py>(
        &self,
        py: Python<'py>,
        seat: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let sjedalo = self.procitaj_sjedalo(py, seat)?;
        let mut v: Vec<f32> = vec![0.0; MULTI_FLAT_OBS_DIM];
        self.jezgra.write_obs_flat(sjedalo, &mut v);
        Ok(v.into_pyarray(py))
    }

    /// Ploča sjedala `seat`, `int16[4, 14]`.
    fn board<'py>(
        &self,
        py: Python<'py>,
        seat: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<i16>>> {
        let sjedalo = self.procitaj_sjedalo(py, seat)?;
        Ok(ploca_u_numpy(py, self.jezgra.board(sjedalo)))
    }

    /// Rezultati po sjedalu, `int32[4]` (-1 za nepostojeća).
    fn totals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        PyArray1::from_slice(py, &self.jezgra.totals())
    }

    /// Rangovi po sjedalu nakon kraja, `uint8[4]`, inače `None`.
    fn ranks<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<u8>>> {
        self.jezgra.ranks().map(|r| PyArray1::from_slice(py, &r))
    }
}

/// Bodovi za upis kockica `dice` u redak `row`.
#[pyfunction]
fn score(row: &Bound<'_, PyAny>, dice: Vec<Bound<'_, PyAny>>) -> PyResult<i16> {
    let redak = row
        .extract::<u8>()
        .ok()
        .and_then(|r| Row::try_from(r).ok())
        .ok_or_else(|| PyValueError::new_err(format!("neispravan redak {row} (dopušteno 0-13)")))?;

    if dice.len() != 5 {
        return Err(PyValueError::new_err(format!(
            "treba točno 5 kockica, dobiveno {}",
            dice.len()
        )));
    }
    let mut kockice = [0u8; 5];
    for (k, d) in kockice.iter_mut().zip(&dice) {
        *k = d
            .extract::<u8>()
            .ok()
            .filter(|v| (1..=6).contains(v))
            .ok_or_else(|| PyValueError::new_err(format!("kockica {d} izvan 1-6")))?;
    }

    Ok(scoring::score(redak, &kockice))
}

/// Zbrojevi po stupcu za proizvoljnu ploču `int16[4, 14]`; vraća `int32[4, 5]`.
#[pyfunction]
fn column_totals<'py>(
    py: Python<'py>,
    board: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    // krivi tip, dtype ili broj dimenzija -> ValueError, kao i krivi oblik ispod
    let board: PyReadonlyArray2<'py, i16> = board.extract().map_err(|_| {
        PyValueError::new_err("ploča mora biti 2D NumPy polje dtype int16 oblika (4, 14)")
    })?;
    let ploca = board.as_array();
    if ploca.shape() != [4, 14] {
        return Err(PyValueError::new_err(format!(
            "ploča mora biti oblika (4, 14), dobiveno {:?}",
            ploca.shape()
        )));
    }

    let mut v = Vec::with_capacity(4 * 5);
    for i in 0..4 {
        let stupac: [i16; 14] = std::array::from_fn(|j| ploca[[i, j]]);
        let c = scoring::column_totals(&stupac);
        v.extend([c.upper, c.bonus, c.middle, c.lower, c.total]);
    }
    Ok(Array2::from_shape_vec((4, 5), v)
        .expect("4 stupca * 5 zbrojeva")
        .into_pyarray(py))
}

/// Pohlepni potez za jednu partiju (broj akcije 32–101).
#[pyfunction]
fn greedy_action(py: Python<'_>, game: &Game) -> PyResult<u8> {
    if game.stanje.is_over() {
        return Err(u_python(py, yamb_core::Error::GameOver));
    }
    Ok(yamb_core::bots::greedy_action(&game.stanje).0)
}

/// Pohlepni potez za svaku partiju batcha u `out` (uint8[n]), bez GIL-a.
#[pyfunction]
fn batch_greedy_into(py: Python<'_>, batch: &Batch, out: &Bound<'_, PyAny>) -> PyResult<()> {
    let n = batch.jezgra.num_envs();
    let neispravno = || {
        python_greska(
            py,
            "InvalidActionError",
            format!("out mora biti pisivo, kontinuirano NumPy polje uint8 oblika ({n},)"),
        )
    };
    let mut out: PyReadwriteArray1<u8> = out.extract().map_err(|_| neispravno())?;
    if out.as_array().len() != n {
        return Err(neispravno());
    }
    let slice = out.as_slice_mut().map_err(|_| neispravno())?;
    let jezgra = &batch.jezgra;
    py.detach(|| jezgra.greedy_into(slice));
    Ok(())
}

/// Indeks prve akcije snimke koja ne prolazi; `None` ako prolaze sve.
fn indeks_greske(snimka: &Replay) -> Option<usize> {
    let config = Config {
        sort_dice: snimka.sort_dice,
        reward_mode: RewardMode::Dense,
    };
    let mut stanje = GameState::new(snimka.seed, config);
    for (i, &akcija) in snimka.actions.iter().enumerate() {
        if stanje.step(Action(akcija)).is_err() {
            return Some(i);
        }
    }
    None
}

/// Reprodukcija snimke: popis okvira (početni + jedan po akciji) kao rječnici.
#[pyfunction]
fn replay_frames<'py>(
    py: Python<'py>,
    seed: u64,
    actions: &[u8],
    sort_dice: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let snimka = Replay {
        seed,
        sort_dice,
        actions: actions.to_vec(),
    };

    let okviri = match yamb_core::replay_frames(&snimka) {
        Ok(okviri) => okviri,
        // Bajt izvan 0-101 nije akcija ni u jednom stanju igre.
        Err(e @ yamb_core::Error::InvalidAction(_)) => return Err(u_python(py, e)),
        Err(e) => {
            // Jezgra ne javlja koja je akcija pukla, pa snimku odigramo još jednom i brojimo.
            let indeks = indeks_greske(&snimka).expect("ista snimka mora opet puknuti");
            let poruka = format!("{e} na indeksu {indeks}");
            return Err(python_greska(py, "ReplayError", poruka));
        }
    };

    let mut rjecnici = Vec::with_capacity(okviri.len());
    for okvir in okviri {
        let polja: Vec<i16> = okvir.board.iter().flatten().copied().collect();
        let board =
            Array2::from_shape_vec((N_COLS, N_ROWS), polja).expect("ploča ima točno 4 * 14 polja");
        let announced: i8 = match okvir.announced {
            Some(redak) => redak as i8,
            None => -1,
        };

        let d = PyDict::new(py);
        d.set_item("step", okvir.step)?;
        d.set_item("action", okvir.action)?; // Rust None postaje Python None
        d.set_item("board", board.into_pyarray(py))?;
        d.set_item("dice", PyArray1::from_slice(py, &okvir.dice))?;
        d.set_item("roll", okvir.roll)?;
        d.set_item("announced", announced)?;
        d.set_item("reward", okvir.reward)?;
        d.set_item("total", okvir.total)?;
        rjecnici.push(d);
    }
    Ok(rjecnici)
}

/// Indeks prve akcije snimke partije više igrača koja ne prolazi; `None` ako prolaze sve.
fn indeks_greske_partije(seeds: &[u64], sort_dice: bool, actions: &[u8]) -> Option<usize> {
    let config = Config {
        sort_dice,
        reward_mode: RewardMode::Dense,
    };
    let mut partija = yamb_core::MultiGame::new(seeds.len() as u8, seeds, config).ok()?;
    for (i, &akcija) in actions.iter().enumerate() {
        if partija.step(Action(akcija)).is_err() {
            return Some(i);
        }
    }
    None
}

/// Reprodukcija snimke partije više igrača: popis okvira (početni + jedan po akciji).
#[pyfunction]
fn replay_match_frames<'py>(
    py: Python<'py>,
    seeds: Vec<u64>,
    actions: &[u8],
    sort_dice: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    use yamb_core::Error;
    let okviri = match yamb_core::replay_match_frames(&seeds, sort_dice, actions) {
        Ok(okviri) => okviri,
        // Krivi broj igrača ili bajt izvan 0-101 nije pogreška u tijeku partije.
        Err(e @ (Error::InvalidConfig(_) | Error::InvalidAction(_))) => {
            return Err(u_python(py, e));
        }
        Err(e) => {
            // Jezgra ne javlja koja je akcija pukla, pa snimku odigramo još jednom i brojimo.
            let indeks = indeks_greske_partije(&seeds, sort_dice, actions)
                .expect("ista snimka mora opet puknuti");
            let poruka = format!("{e} na indeksu {indeks}");
            return Err(python_greska(py, "ReplayError", poruka));
        }
    };

    let n = seeds.len();
    let mut rjecnici = Vec::with_capacity(okviri.len());
    for okvir in okviri {
        let polja: Vec<i16> = okvir.boards[..n]
            .iter()
            .flatten()
            .flatten()
            .copied()
            .collect();
        let boards = Array3::from_shape_vec((n, N_COLS, N_ROWS), polja)
            .expect("svaka ploča ima točno 4 * 14 polja");
        let announced: i8 = match okvir.announced {
            Some(redak) => redak as i8,
            None => -1,
        };

        let d = PyDict::new(py);
        d.set_item("step", okvir.step)?;
        d.set_item("seat", okvir.seat)?;
        d.set_item("action", okvir.action)?; // Rust None postaje Python None
        d.set_item("boards", boards.into_pyarray(py))?;
        d.set_item("dice", PyArray1::from_slice(py, &okvir.dice))?;
        d.set_item("roll", okvir.roll)?;
        d.set_item("announced", announced)?;
        d.set_item("reward", okvir.reward)?;
        d.set_item("totals", PyArray1::from_slice(py, &okvir.totals[..n]))?;
        rjecnici.push(d);
    }
    Ok(rjecnici)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("RULES_VERSION", yamb_core::RULES_VERSION)?;
    m.add_class::<Game>()?;
    m.add_class::<Batch>()?;
    m.add_class::<MultiGame>()?;
    m.add_function(wrap_pyfunction!(score, m)?)?;
    m.add_function(wrap_pyfunction!(column_totals, m)?)?;
    m.add_function(wrap_pyfunction!(greedy_action, m)?)?;
    m.add_function(wrap_pyfunction!(batch_greedy_into, m)?)?;
    m.add_function(wrap_pyfunction!(replay_frames, m)?)?;
    m.add_function(wrap_pyfunction!(replay_match_frames, m)?)?;
    Ok(())
}
