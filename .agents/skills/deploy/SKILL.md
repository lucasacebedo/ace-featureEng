---
name: deploy
description: Publica el cambio verificado por el camino de este repositorio.
schedule: "After test stages pass and review is clean, to ship verified changes"
---

# Deploy

Este repositorio no tiene un deploy local. Las ruedas salen del job `build-wheels` de `.github/workflows/ci.yml` cuando el cambio ya está en la rama que CI construye.

## Pasos

1. Confirma que test pasó y que review no dejó un problema grave.
2. No publiques una release ni subas a PyPI desde el worktree.
3. Confirma que el commit está en la rama de la orden y que CI puede verlo.
4. Informa: pruebas en verde, revisión limpia, publicación delegada a `build-wheels`.
