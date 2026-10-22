//! PyO3 most između `yamb-core` i Python paketa `yamb_env` (modul `yamb_env._core`).

use numpy::ndarray::{Array2, arr0};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use yamb_core::{
    Action, Config, FLAT_OBS_DIM, GameState, N_CELLS, N_COLS, N_DICE, N_ROWS, ObsDictMut,
    RewardMode, Row, scoring,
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

        let reward_mode = match reward_mode {
            "dense" => RewardMode::Dense,
            "sparse" => RewardMode::Sparse,
            ostalo => {
                return Err(python_greska(
                    py,
                    "InvalidConfigError",
                    format!("neispravan reward_mode '{ostalo}' (dopušteno 'dense' ili 'sparse')"),
                ));
            }
        };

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
        // bilo koji Python int (i izvan int64) ili krivi tip -> InvalidActionError
        let a: u8 = a.extract().map_err(|_| {
            python_greska(
                py,
                "InvalidActionError",
                format!("neispravna akcija {a} (dopušteno 0-101)"),
            )
        })?;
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
        let v: Vec<i16> = self.stanje.board().iter().flatten().copied().collect();
        Array2::from_shape_vec((4, 14), v)
            .expect("ploča ima točno 4 * 14 polja")
            .into_pyarray(py)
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

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("RULES_VERSION", yamb_core::RULES_VERSION)?;
    m.add_class::<Game>()?;
    m.add_function(wrap_pyfunction!(score, m)?)?;
    m.add_function(wrap_pyfunction!(column_totals, m)?)?;
    Ok(())
}
