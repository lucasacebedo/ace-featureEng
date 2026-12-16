---
name: ruminate
description: >
  Mina sesiones pasadas en busca de conocimiento que reflect no anotó.
schedule: "Standalone order only when a human asks to mine past sessions"
---

# Ruminate

Reflect mira la sesión actual. Esta skill mira el archivo de sesiones anteriores y llena huecos.

## Pasos

1. Lee `brain/index.md` para no repetir lo ya anotado.
2. Busca transcripciones de sesiones de este repositorio (logs del agente, `brain/audits/`, historial que el entorno deje a mano).
3. Extrae solo patrones, no anécdotas de una sola vez: correcciones repetidas, una decisión de diseño que nadie escribió, un hecho que el brain tiene mal.
4. Escribe o actualiza la nota en `brain/`. Prefiere ampliar una nota existente.
5. Actualiza `brain/index.md`.
6. Resume qué se añadió y de qué sesión salió.

Descarta lo que pasó una vez y no corrige un hecho. Tres hallazgos claros valen más que una lista larga.
