---
name: execute
description: >
  Implementa el ítem del prompt. Cambia el código, lo verifica y hace commit.
schedule: "When backlog items are ready for implementation"
---

# Execute

El prompt de la orden dice qué hay que hacer. Esta skill dice cómo. No pidas confirmación.

Lee `brain/principles.md` antes de editar.

## Pasos

1. Acota el cambio: qué archivos entran y cuáles no.
2. Trabaja en un git worktree. No edites la rama principal si hay otro agente vivo. Si ya estás dentro de un worktree, quédate ahí. Si existe `noodle`, crea el worktree con `noodle worktree create` y fusiona al terminar con `noodle worktree merge`.
3. Haz el cambio. Un commit por cambio lógico.
4. Verifica con `python scripts/debug_repo.py`. Si falla, corrige y vuelve a correrlo. No hagas commit con la suite en rojo.
5. Commit: `tipo(ámbito): descripción`. Tipos: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`.
6. Si existe `noodle` y `NOODLE_SESSION_ID`, emite `noodle event emit --session "$NOODLE_SESSION_ID" stage_yield`.

No añadas alcance que el ítem no pide. No borres cálculos ni pruebas para que un número quede mejor.
