//! Esqueleto de una librería Python implementada en Rust (PyO3 + maturin).
//! El experimento puntúa el texto generado. No compila ni descarga dependencias.

use std::fs;
use std::path::Path;

use crate::research::{check_rounds, keep_winner_loop, render_tsv, Outcome};

pub(crate) const DEFAULT_ROUNDS: usize = 4;

const EXPORTED: [&str; 3] = ["add", "scale", "clip_probability"];

const RESERVED: &[&str] = &[
    "abstract", "as", "async", "await", "become", "box", "break", "const", "continue", "crate",
    "do", "dyn", "else", "enum", "extern", "false", "final", "fn", "for", "if", "impl", "in",
    "let", "loop", "macro", "match", "mod", "move", "mut", "override", "priv", "pub", "ref",
    "return", "self", "static", "struct", "super", "trait", "true", "try", "type", "typeof",
    "unsafe", "unsized", "use", "virtual", "where", "while", "yield", "and", "assert", "class",
    "def", "del", "elif", "except", "finally", "from", "global", "import", "is", "lambda",
    "nonlocal", "not", "or", "pass", "raise", "with",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LibrarySpec {
    pub name: String,
    pub functions: Vec<String>,
}

struct ScaffoldFiles {
    cargo: String,
    pyproject: String,
    lib: String,
    init: String,
}

pub(crate) fn search(name: &str, rounds: usize) -> Result<Outcome<LibrarySpec, u32>, String> {
    check_rounds(rounds)?;
    validate_name(name)?;
    let baseline = LibrarySpec {
        name: name.to_string(),
        functions: Vec::new(),
    };
    Ok(keep_winner_loop(
        baseline,
        "esqueleto vacío",
        rounds,
        propose,
        score_scaffold,
        |candidate, best| candidate > best,
    ))
}

pub(crate) fn write(dir: &Path, outcome: &Outcome<LibrarySpec, u32>) -> Result<(), String> {
    let files = render(&outcome.winner);
    let package = dir.join("python").join(&outcome.winner.name);
    ensure_dir(&dir.join("src"))?;
    ensure_dir(&package)?;
    write_file(&dir.join("Cargo.toml"), &files.cargo)?;
    write_file(&dir.join("pyproject.toml"), &files.pyproject)?;
    write_file(&dir.join("src").join("lib.rs"), &files.lib)?;
    write_file(&package.join("__init__.py"), &files.init)?;
    write_file(&dir.join("experiments.tsv"), &render_tsv(&outcome.trials))?;
    Ok(())
}

pub(crate) fn summary(dir: &Path, outcome: &Outcome<LibrarySpec, u32>) -> String {
    let functions = if outcome.winner.functions.is_empty() {
        "(ninguna)".to_string()
    } else {
        outcome.winner.functions.join(", ")
    };
    format!(
        "librería Python en Rust\n  paquete: {name}\n  puntuación: {score}\n  funciones: {functions}\n  directorio: {dir}\n",
        name = outcome.winner.name,
        score = outcome.metric,
        dir = dir.display()
    )
}

fn propose(round: usize, current: &LibrarySpec) -> (LibrarySpec, String) {
    if round <= EXPORTED.len() {
        let function = EXPORTED[round - 1];
        let mut next = current.clone();
        next.functions.push(function.to_string());
        (next, format!("añade {function}"))
    } else {
        let mut next = current.clone();
        next.functions.clear();
        (next, "quita las funciones".into())
    }
}

fn score_scaffold(spec: &LibrarySpec) -> u32 {
    if validate_name(&spec.name).is_err() {
        return 0;
    }
    let files = render(spec);
    let mut score = 0;
    if files.cargo.contains("crate-type = [\"cdylib\"]") && files.cargo.contains("pyo3") {
        score += 1;
    }
    if files.pyproject.contains("build-backend = \"maturin\"") {
        score += 1;
    }
    if files.lib.contains("#[pymodule]") && files.lib.contains(&format!("fn {}(", spec.name)) {
        score += 1;
    }
    for function in unique_functions(&spec.functions) {
        if files.lib.contains(&format!("fn {function}(")) && files.init.contains(function) {
            score += 2;
        }
    }
    score
}

fn render(spec: &LibrarySpec) -> ScaffoldFiles {
    let functions = unique_functions(&spec.functions);
    ScaffoldFiles {
        cargo: render_cargo(&spec.name),
        pyproject: render_pyproject(&spec.name),
        lib: render_lib(&spec.name, &functions),
        init: render_init(&spec.name, &functions),
    }
}

fn render_cargo(name: &str) -> String {
    format!(
        r#"[package]
name = "{name}"
version = "0.1.0"
edition = "2021"
license = "MIT"
publish = false

[lib]
name = "{name}"
crate-type = ["cdylib"]

[dependencies]
pyo3 = {{ version = "0.30", features = ["extension-module"] }}
"#
    )
}

fn render_pyproject(name: &str) -> String {
    format!(
        r#"[build-system]
requires = ["maturin>=1.7,<2"]
build-backend = "maturin"

[project]
name = "{name}"
version = "0.1.0"
description = "Librería Python con la implementación en Rust"
requires-python = ">=3.8"

[tool.maturin]
python-source = "python"
module-name = "{name}"
"#
    )
}

fn render_lib(name: &str, functions: &[&str]) -> String {
    let mut source = String::from("use pyo3::prelude::*;\n\n");
    for function in functions {
        source.push_str(function_block(function));
        source.push('\n');
    }
    source.push_str(&format!(
        "#[pymodule]\nfn {name}(module: &Bound<'_, PyModule>) -> PyResult<()> {{\n"
    ));
    for function in functions {
        source.push_str(&format!(
            "    module.add_function(wrap_pyfunction!({function}, module)?)?;\n"
        ));
    }
    source.push_str("    Ok(())\n}\n");
    source
}

fn function_block(name: &str) -> &'static str {
    match name {
        "add" => "#[pyfunction]\nfn add(left: f64, right: f64) -> f64 {\n    left + right\n}\n",
        "scale" => {
            "#[pyfunction]\nfn scale(value: f64, factor: f64) -> f64 {\n    value * factor\n}\n"
        }
        "clip_probability" => "#[pyfunction]\nfn clip_probability(probability: f64) -> f64 {\n    probability.clamp(0.0, 1.0)\n}\n",
        _ => "",
    }
}

fn render_init(package: &str, functions: &[&str]) -> String {
    if functions.is_empty() {
        return format!("\"\"\"Paquete {package}. La implementación está en Rust.\"\"\"\n");
    }
    let names = functions.join(", ");
    let exported = functions
        .iter()
        .map(|name| format!("\"{name}\""))
        .collect::<Vec<_>>()
        .join(", ");
    format!("from .{package} import {names}\n\n__all__ = [{exported}]\n")
}

fn unique_functions(functions: &[String]) -> Vec<&str> {
    let mut unique = Vec::new();
    for name in functions {
        if EXPORTED.contains(&name.as_str()) && !unique.contains(&name.as_str()) {
            unique.push(name.as_str());
        }
    }
    unique
}

fn validate_name(name: &str) -> Result<(), String> {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return Err("falta el nombre del paquete".into());
    };
    if !first.is_ascii_lowercase()
        || !name.chars().all(|character| {
            character.is_ascii_lowercase() || character.is_ascii_digit() || character == '_'
        })
        || name.len() > 40
    {
        return Err(
            "el nombre debe ser un identificador en minúsculas (letras, números y `_`)".into(),
        );
    }
    if RESERVED.contains(&name) || EXPORTED.contains(&name) {
        return Err(format!("el nombre `{name}` está reservado"));
    }
    Ok(())
}

fn ensure_dir(path: &Path) -> Result<(), String> {
    fs::create_dir_all(path).map_err(|err| format!("no se pudo crear {}: {err}", path.display()))
}

fn write_file(path: &Path, contents: &str) -> Result<(), String> {
    fs::write(path, contents)
        .map_err(|err| format!("no se pudo escribir {}: {err}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_richer_scaffold_and_discards_wipe() {
        let outcome = search("mi_lib", 4).unwrap();
        assert_eq!(
            outcome
                .winner
                .functions
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["add", "scale", "clip_probability"]
        );
        assert!(outcome.metric > outcome.trials[0].metric);
        assert!(!outcome.trials[4].kept);
        assert_eq!(outcome.trials[4].metric, outcome.trials[0].metric);

        let files = render(&outcome.winner);
        assert!(files.lib.contains("#[pyfunction]"));
        assert!(files.lib.contains("fn mi_lib("));
        assert!(files.pyproject.contains("build-backend = \"maturin\""));
        assert!(files.cargo.contains("extension-module"));
        assert!(files
            .init
            .contains("from .mi_lib import add, scale, clip_probability"));
    }

    #[test]
    fn rejects_invalid_package_names() {
        for name in ["", "Foo", "1lib", "fn", "add", "mi-lib"] {
            assert!(search(name, 1).is_err(), "{name}");
        }
    }
}
