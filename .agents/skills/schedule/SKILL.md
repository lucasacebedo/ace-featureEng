---
name: schedule
description: >
  Lee el backlog y escribe órdenes de varias etapas para el bucle.
  Enruta cada etapa al modelo que le corresponde.
schedule: "When orders are empty, after backlog changes, or when session history suggests re-evaluation"
---

# Schedule

Lee `.noodle/mise.json`. Escribe `.noodle/orders-next.json`. El bucle promueve ese archivo a `orders.json`. No escribas `orders.json`.

No pidas confirmación. Si no hay trabajo, escribe `{"orders":[]}`.

## Una orden por ítem

Cada ítem sin marcar en `brain/todos.md` (o en `backlog` dentro de mise) es una orden. El `id` es el id del ítem. Las etapas van en secuencia. Si una falla, las siguientes no corren.

Etapas de un cambio de código:

1. `execute`
2. `test`
3. `review`
4. `deploy`
5. `reflect`

`meditate` es una orden aparte, de una sola etapa, cuando hay tres o más notas en `brain/reflections/` desde la última meditación. `ruminate` solo cuando el humano pide minar sesiones pasadas.

## Enrutado

El default de `.noodle.toml` es Claude Opus. Cada etapa lo pisa:

| Etapa | provider | model | Cuándo |
|---|---|---|---|
| execute | codex | gpt-5.4 | implementación de varios archivos |
| execute | claude | claude-sonnet-4-6 | cambio mecánico de un solo sitio |
| execute | claude | claude-opus-4-6 | diseño, fórmulas o arquitectura |
| test | claude | claude-sonnet-4-6 | siempre |
| review | claude | claude-opus-4-6 | siempre |
| deploy | claude | claude-sonnet-4-6 | siempre |
| reflect | claude | claude-sonnet-4-6 | siempre |
| meditate | claude | claude-opus-4-6 | siempre |
| ruminate | claude | claude-opus-4-6 | siempre |

`runtime` es siempre `process`.

## Forma

```json
{
  "orders": [
    {
      "id": "1",
      "title": "título del ítem",
      "rationale": "qué principio lo pone en la cola",
      "status": "active",
      "stages": [
        {
          "task_key": "execute",
          "skill": "execute",
          "provider": "codex",
          "model": "gpt-5.4",
          "runtime": "process",
          "status": "pending",
          "prompt": "el ítem, sin inventar alcance"
        },
        {
          "task_key": "test",
          "skill": "test",
          "provider": "claude",
          "model": "claude-sonnet-4-6",
          "runtime": "process",
          "status": "pending"
        },
        {
          "task_key": "review",
          "skill": "review",
          "provider": "claude",
          "model": "claude-opus-4-6",
          "runtime": "process",
          "status": "pending"
        },
        {
          "task_key": "deploy",
          "skill": "deploy",
          "provider": "claude",
          "model": "claude-sonnet-4-6",
          "runtime": "process",
          "status": "pending"
        },
        {
          "task_key": "reflect",
          "skill": "reflect",
          "provider": "claude",
          "model": "claude-sonnet-4-6",
          "runtime": "process",
          "status": "pending"
        }
      ]
    }
  ]
}
```

Si un ítem falló dos veces en `recent_history`, no lo repitas igual: pártalo o déjalo fuera y dilo en `rationale`.
