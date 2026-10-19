//! PyO3 most između `yamb-core` i Python paketa `yamb_env` (modul `yamb_env._core`).

use pyo3::prelude::*;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("RULES_VERSION", yamb_core::RULES_VERSION)?;
    Ok(())
}
