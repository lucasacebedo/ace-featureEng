use std::path::PathBuf;

use crate::credit::{self, CreditConfig};
use crate::python_lib;

const USAGE: &str = "\
uso: factory python-lib <nombre> [--out DIR] [--rounds N]
     factory credit-risk [--out DIR] [--rounds N] [--rows N] [--seed N]";

pub fn dispatch(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("-h" | "--help" | "help") => {
            println!("{USAGE}");
            Ok(())
        }
        Some("python-lib") => python_command(&args[1..]).map_err(annotate),
        Some("credit-risk") => credit_command(&args[1..]).map_err(annotate),
        Some(other) => Err(annotate(format!("comando desconocido: {other}"))),
        None => Err(USAGE.into()),
    }
}

fn python_command(args: &[String]) -> Result<(), String> {
    let options = parse_options(args)?;
    if options.rows.is_some() || options.seed.is_some() {
        return Err("--rows y --seed solo aplican a credit-risk".into());
    }
    let name = options
        .name
        .ok_or_else(|| "falta el nombre del paquete".to_string())?;
    let rounds = options.rounds.unwrap_or(python_lib::DEFAULT_ROUNDS);
    let out = output_dir(options.out, PathBuf::from("out").join(&name))?;
    let outcome = python_lib::search(&name, rounds)?;
    python_lib::write(&out, &outcome)?;
    print!("{}", python_lib::summary(&out, &outcome));
    Ok(())
}

fn credit_command(args: &[String]) -> Result<(), String> {
    let options = parse_options(args)?;
    if options.name.is_some() {
        return Err("credit-risk no lleva nombre de paquete".into());
    }
    let config = CreditConfig {
        rows: options.rows.unwrap_or(credit::DEFAULT_ROWS),
        seed: options.seed.unwrap_or(credit::DEFAULT_SEED),
        rounds: options.rounds.unwrap_or(credit::DEFAULT_ROUNDS),
    };
    let out = output_dir(options.out, PathBuf::from("out").join("credit-risk"))?;
    let run = credit::search(&config)?;
    credit::write(&out, &run)?;
    print!("{}", credit::summary(&out, &run));
    Ok(())
}

struct Options {
    name: Option<String>,
    out: Option<PathBuf>,
    rounds: Option<usize>,
    rows: Option<usize>,
    seed: Option<u64>,
}

fn parse_options(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        name: None,
        out: None,
        rounds: None,
        rows: None,
        seed: None,
    };
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        match arg.as_str() {
            "--out" => {
                options.out = Some(PathBuf::from(required(args, &mut index, "--out")?));
            }
            "--rounds" => {
                let value = required(args, &mut index, "--rounds")?;
                options.rounds = Some(parse_usize(value, "--rounds")?);
            }
            "--rows" => {
                let value = required(args, &mut index, "--rows")?;
                options.rows = Some(parse_usize(value, "--rows")?);
            }
            "--seed" => {
                let value = required(args, &mut index, "--seed")?;
                options.seed = Some(parse_u64(value)?);
            }
            other if other.starts_with('-') => {
                return Err(format!("opción desconocida: {other}"));
            }
            other => {
                if options.name.is_some() {
                    return Err("sobra un argumento".into());
                }
                options.name = Some(other.to_string());
            }
        }
        index += 1;
    }
    Ok(options)
}

fn required<'a>(args: &'a [String], index: &mut usize, flag: &str) -> Result<&'a str, String> {
    *index += 1;
    args.get(*index)
        .map(String::as_str)
        .ok_or_else(|| format!("falta el valor de {flag}"))
}

fn parse_usize(value: &str, flag: &str) -> Result<usize, String> {
    value
        .parse()
        .map_err(|_| format!("valor inválido para {flag}"))
}

fn parse_u64(value: &str) -> Result<u64, String> {
    value.parse().map_err(|_| "semilla inválida".to_string())
}

fn output_dir(path: Option<PathBuf>, default: PathBuf) -> Result<PathBuf, String> {
    let path = path.unwrap_or(default);
    if path.as_os_str().is_empty() {
        return Err("el directorio de salida está vacío".into());
    }
    Ok(path)
}

fn annotate(message: String) -> String {
    format!("{message}\n{USAGE}")
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::process;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn scratch(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("ace-factory-{label}-{}-{nanos}", process::id()))
    }

    #[test]
    fn python_lib_command_writes_layout() {
        let dir = scratch("py");
        let args = vec![
            "python-lib".into(),
            "mi_lib".into(),
            "--out".into(),
            dir.display().to_string(),
            "--rounds".into(),
            "4".into(),
        ];
        dispatch(&args).unwrap();
        let lib = fs::read_to_string(dir.join("src/lib.rs")).unwrap();
        assert!(lib.contains("#[pymodule]"));
        assert!(lib.contains("fn add("));
        let pyproject = fs::read_to_string(dir.join("pyproject.toml")).unwrap();
        assert!(pyproject.contains("maturin"));
        let init = fs::read_to_string(dir.join("python/mi_lib/__init__.py")).unwrap();
        assert!(init.contains("clip_probability"));
        let log = fs::read_to_string(dir.join("experiments.tsv")).unwrap();
        assert!(log.contains("discard"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn credit_risk_command_keeps_model_above_baseline() {
        let dir = scratch("risk");
        let args = vec![
            "credit-risk".into(),
            "--out".into(),
            dir.display().to_string(),
            "--rows".into(),
            "600".into(),
            "--seed".into(),
            "7".into(),
        ];
        dispatch(&args).unwrap();
        let model = fs::read_to_string(dir.join("model.json")).unwrap();
        assert!(model.contains("\"beats_baseline\": true"), "{model}");
        let csv = fs::read_to_string(dir.join("applicants.csv")).unwrap();
        assert!(csv.lines().count() > 100);
        assert!(csv.starts_with(
            "age,annual_income,debt_to_income,credit_history_months,delinquencies_24m,defaulted\n"
        ));
        let log = fs::read_to_string(dir.join("experiments.tsv")).unwrap();
        assert!(log.contains("discard"));
        assert!(log.contains("keep"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn unknown_command_is_an_error() {
        let error = dispatch(&["nope".into()]).unwrap_err();
        assert!(error.contains("python-lib"));
        assert!(error.contains("credit-risk"));
    }

    #[test]
    fn help_succeeds() {
        dispatch(&["--help".into()]).unwrap();
    }
}
