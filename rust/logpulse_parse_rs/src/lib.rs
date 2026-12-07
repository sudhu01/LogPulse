pub mod drain;
pub mod masking;
pub mod pipeline;

#[cfg(feature = "python")]
mod py_bindings {
    use std::collections::HashMap;
    use std::path::PathBuf;

    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    use crate::drain::{
        extract_params as rust_extract_params, variable_positions as rust_variable_positions,
        CachedDrainParser,
    };
    use crate::masking::Masker as RustMasker;
    use crate::pipeline::parse_parquet_dataset;

    #[pyclass(name = "Masker")]
    pub struct PyMasker {
        inner: RustMasker,
    }

    #[pymethods]
    impl PyMasker {
        #[new]
        #[pyo3(signature = (rules=None))]
        fn new(rules: Option<Vec<(String, String)>>) -> PyResult<Self> {
            let inner = match rules {
                None => RustMasker::default_masks(),
                Some(r) => RustMasker::from_rules(&r).map_err(PyValueError::new_err)?,
            };
            Ok(Self { inner })
        }

        fn __call__(&self, message: &str) -> String {
            self.inner.mask(message).into_owned()
        }

        fn mask_batch(&self, py: Python<'_>, messages: Vec<String>) -> Vec<String> {
            use rayon::prelude::*;
            let masker = &self.inner;
            py.allow_threads(|| {
                messages
                    .par_iter()
                    .map(|m| masker.mask(m).into_owned())
                    .collect()
            })
        }
    }

    #[pyclass(name = "DrainParser")]
    pub struct PyDrainParser {
        inner: CachedDrainParser,
    }

    #[pymethods]
    impl PyDrainParser {
        #[new]
        #[pyo3(signature = (depth=4, sim_th=0.7, max_children=100, rules=None))]
        fn new(
            depth: usize,
            sim_th: f64,
            max_children: usize,
            rules: Option<Vec<(String, String)>>,
        ) -> PyResult<Self> {
            let masker = match rules {
                None => RustMasker::default_masks(),
                Some(r) => RustMasker::from_rules(&r).map_err(PyValueError::new_err)?,
            };
            let inner = CachedDrainParser::new(depth, sim_th, max_children, masker)
                .map_err(PyValueError::new_err)?;
            Ok(Self { inner })
        }

        fn add(&mut self, message: &str) -> i32 {
            self.inner.add(message)
        }

        fn add_batch(&mut self, py: Python<'_>, messages: Vec<String>) -> Vec<i32> {
            use rayon::prelude::*;
            let masker = self.inner.masker.clone();
            let masked: Vec<String> = py.allow_threads(|| {
                messages
                    .par_iter()
                    .map(|m| {
                        let cow = masker.mask(m);
                        let trimmed = cow.trim();
                        if trimmed.is_empty() {
                            crate::drain::EMPTY_MESSAGE.to_string()
                        } else {
                            trimmed.to_string()
                        }
                    })
                    .collect()
            });
            let mut ids = Vec::with_capacity(masked.len());
            for key in &masked {
                ids.push(self.inner.add_premasked(key));
            }
            ids
        }

        #[getter]
        fn hits(&self) -> u64 {
            self.inner.hits
        }

        #[getter]
        fn lookups(&self) -> u64 {
            self.inner.lookups
        }

        #[getter]
        fn sim_th(&self) -> f64 {
            self.inner.drain.sim_th
        }

        #[getter]
        fn cache_hit_rate(&self) -> f64 {
            self.inner.cache_hit_rate()
        }

        #[getter]
        fn distinct_masked_messages(&self) -> usize {
            self.inner.masked_cache.len()
        }

        #[getter]
        fn cache(&self) -> HashMap<String, i32> {
            self.inner
                .masked_cache
                .iter()
                .map(|(k, &v)| (k.clone(), v))
                .collect()
        }

        fn templates(&self) -> HashMap<i32, String> {
            self.inner.drain.templates()
        }

        fn save(&self, path: PathBuf) -> PyResult<()> {
            self.inner
                .drain
                .save_state(&path)
                .map_err(PyValueError::new_err)
        }
    }

    #[pyfunction]
    fn variable_positions(template: &str) -> Vec<usize> {
        rust_variable_positions(template)
    }

    #[pyfunction]
    fn extract_params(message: &str, positions: Vec<usize>) -> Vec<String> {
        rust_extract_params(message, &positions)
    }

    #[pyfunction]
    #[pyo3(signature = (dataset, source_path, events_path, templates_path, state_path, depth=4, sim_th=0.7, max_children=100, batch_size=200000, rules=None))]
    #[allow(clippy::too_many_arguments)]
    fn parse_dataset_parquet<'py>(
        py: Python<'py>,
        dataset: &str,
        source_path: PathBuf,
        events_path: PathBuf,
        templates_path: PathBuf,
        state_path: PathBuf,
        depth: usize,
        sim_th: f64,
        max_children: usize,
        batch_size: usize,
        rules: Option<Vec<(String, String)>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let masker = match rules {
            None => RustMasker::default_masks(),
            Some(r) => RustMasker::from_rules(&r).map_err(PyValueError::new_err)?,
        };
        let ds = dataset.to_string();
        let stats = py
            .allow_threads(|| {
                parse_parquet_dataset(
                    &ds,
                    &source_path,
                    &events_path,
                    &templates_path,
                    &state_path,
                    depth,
                    sim_th,
                    max_children,
                    batch_size,
                    masker,
                )
            })
            .map_err(PyValueError::new_err)?;

        let dict = PyDict::new(py);
        dict.set_item("dataset", stats.dataset)?;
        dict.set_item("events", stats.events)?;
        dict.set_item("templates", stats.templates)?;
        dict.set_item("distinct_masked_messages", stats.distinct_masked_messages)?;
        dict.set_item("cache_hit_rate", stats.cache_hit_rate)?;
        dict.set_item("mine_seconds", stats.mine_seconds)?;
        dict.set_item("seconds", stats.seconds)?;
        Ok(dict)
    }

    #[pymodule]
    pub fn logpulse_parse_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyMasker>()?;
        m.add_class::<PyDrainParser>()?;
        m.add_function(wrap_pyfunction!(variable_positions, m)?)?;
        m.add_function(wrap_pyfunction!(extract_params, m)?)?;
        m.add_function(wrap_pyfunction!(parse_dataset_parquet, m)?)?;
        Ok(())
    }
}
