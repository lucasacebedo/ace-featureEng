# Fábrica

Fábrica de software mínima, escrita solo en Rust. De [autoresearch-macos](https://github.com/miolini/autoresearch-macos) se queda una sola idea: proponer un cambio, ejecutar el experimento y conservar el resultado solo si mejora.

No hay interfaz gráfica, ni claves de API, ni llamadas de red al ejecutarla.

## Requisitos

Rust 1.70 o superior.

## Librería Python en Rust

```bash
cargo run --manifest-path factory/Cargo.toml -- python-lib mi_lib --out /tmp/mi_lib
```

Escribe un esqueleto PyO3 + maturin:

- `Cargo.toml`
- `src/lib.rs`
- `pyproject.toml`
- `python/mi_lib/__init__.py`
- `experiments.tsv` (rondas `keep` o `discard`)

El bucle empieza con un módulo vacío y prueba a añadir `add`, `scale` y `clip_probability`. Se queda con el esqueleto de mayor puntuación. Una ronda que vacía el módulo se descarta.

Compilar ese esqueleto con maturin es aparte y sí necesita red para descargar PyO3. Este comando no lo hace.

## Riesgo crediticio

```bash
cargo run --manifest-path factory/Cargo.toml -- credit-risk --out /tmp/riesgo
```

Genera solicitantes sintéticos (sin datos reales de clientes) y recorre cinco etapas: ingerir, partir entrenamiento y evaluación, crear variables, entrenar y evaluar. El modelo es una regresión logística. Se conserva solo si su AUC supera a la línea base ingenua, que predice para todos la tasa de impago del entrenamiento (AUC 0.5).

El 70 % de las filas entrena y el 30 % evalúa.

Artefactos:

- `applicants.csv`
- `model.json`
- `experiments.tsv`

## Pruebas

```bash
cargo test --manifest-path factory/Cargo.toml
```

## Opciones

- `--out DIR` — directorio de salida. Por defecto `out/<nombre>` o `out/credit-risk`.
- `--rounds N` — rondas del bucle. Por defecto 4 en `python-lib` y 3 en `credit-risk`. Máximo 32.
- `--rows N` — filas sintéticas de `credit-risk`. Por defecto 600. Entre 40 y 20000.
- `--seed N` — semilla del generador. Por defecto 7.
