---
name: test
description: Corre la suite del proyecto e informa el resultado.
schedule: "After execute stages complete, to verify changes"
---

# Test

Corre la suite contra el cambio de la etapa anterior. Lee `brain/principles.md`.

## Pasos

1. Confirma que execute terminó en este worktree.
2. Corre `ACE_STRICT_CI=1 python scripts/debug_repo.py`. Eso lanza pytest, compileall, ruff, cargo fmt, clippy y cargo test.
3. Informa pass o fail con el comando que falló y la causa.
4. Si falla, no sigas. Las etapas posteriores no deben correr.
