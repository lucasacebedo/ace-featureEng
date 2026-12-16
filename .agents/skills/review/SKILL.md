---
name: review
description: >
  Revisa el cambio por corrección y casos límite. No edita el código.
schedule: "After test stages pass, before deploy"
---

# Review

La revisión es el entregable. No cambies el código.

Lee `brain/principles.md` fresco, no de memoria.

## Pasos

1. Mira el diff de la orden.
2. Recorre, en este orden: arquitectura, calidad, pruebas, rendimiento.
3. Numera cada problema. Da archivo y línea. Recomienda una acción.
4. Escribe el informe en `brain/audits/review-<fecha>-<id>.md`.
5. Si el problema es grave, añade un ítem sin marcar en `brain/todos.md` y sube `next-id`.
6. Haz commit solo del informe.

Un cambio que quita variables para mejorar un tiempo, o que afirma una velocidad sin medición, es un problema grave.
