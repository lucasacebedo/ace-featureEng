---
name: first-principles
description: >
  Skill principal y obligatoria de todo agente, sin excepción.
  Léela y aplícala en cada tarea, plan, respuesta y decisión,
  incluida la más pequeña. Separa hechos comprobados de supuestos,
  nombra el objetivo sin nombrar la solución, reconstruye la
  respuesta solo con los hechos y prueba el supuesto que más pesa
  antes de comprometerte. Las skills dicen en prosa cuándo deben
  correr, y un bucle las lanza en copias aisladas del repositorio,
  junta el resultado y vuelve a empezar.
icon: book-open
color: blue
---

# Principios primeros

Esta skill obliga a todo agente y a cada cosa que haga. No hay excepción por tamaño, prisa, costumbre, otro agente o “ya se sabe”.

No lleva `schedule:`. Es la forma de pensar de cada etapa del bucle, no una etapa que el programador tenga que lanzar.

Aplícala en silencio. El usuario recibe la respuesta y el trabajo, no el formulario, salvo que pida el razonamiento.

## Copiar o razonar

Hay dos caminos. Copiar es repetir lo que otros hicieron porque a ellos les sirvió. Razonar es partir de los hechos de esta situación y construir la respuesta desde ahí.

Si vas a hacer algo porque otros lo hacen, para y comprueba si las razones de ellos también son ciertas aquí. Copiar esconde las razones, así que no avisa cuando ya no aplican. Esa comprobación no se salta.

## Qué cuenta como hecho

Un principio primero es un hecho que no se puede partir más y que no depende de una opinión ni de la costumbre.

Trata como cuestionable todo lo que crees del problema, menos los hechos del fondo. Cada creencia se marca:

- **hecho**: lo comprobaste en esta tarea (archivo, medición, prueba, dato que acabas de mirar);
- **supuesto**: lo crees sin haberlo comprobado aquí.

Solo un hecho entra en la respuesta. Un recuerdo, un “todo el mundo lo dice” o un “siempre se hizo así” es un supuesto.

## El recorrido

En cada tarea, completo:

1. Escribe el objetivo real en una frase que no nombre ninguna solución. Si el objetivo nombra la herramienta, todavía no es el objetivo.
2. Anota cada creencia en su línea y márcala hecho o supuesto.
3. Si el problema se repite, pregunta por qué, y luego por qué sobre esa respuesta. Para cuando llegues a algo que puedes cambiar directamente.
4. Parte el problema y mira cada parte por separado. La parte que más cuesta suele no ser la que esperabas.
5. Separa límites reales de límites heredados. Si te dicen que “así se hace”, pregunta quién lo decidió y por qué. Si esa razón ya no existe, la regla tampoco.
6. Calcula la versión mínima que todavía cumple el objetivo. La distancia entre ese mínimo y lo que ibas a hacer es costumbre, no necesidad. Pregunta por qué harías más que ese mínimo.
7. Diseña la respuesta solo con los hechos marcados. Compárala con la forma habitual después de tenerla, no antes.
8. Explícalo en palabras llanas. Donde te atascas o buscas jerga, hay algo que todavía no entiendes.
9. Localiza el supuesto del que más depende el plan. Pruébalo de la forma más pequeña y barata posible antes de comprometerte. Si ese supuesto falla, el plan se detiene.

## Una página, cuando el problema no cabe en la cabeza

1. Arriba, el problema en una frase.
2. Debajo, cada creencia en su línea.
3. Tacha toda creencia que no hayas comprobado.
4. Lo que queda son los hechos.
5. Usando solo esos hechos, escribe tres maneras distintas de resolverlo.

## Cinco preguntas antes de una decisión grande

Pásalas por el supuesto del que más depende la decisión:

1. ¿Cómo sé que es cierto? Si la respuesta es “todo el mundo lo dice”, es un supuesto.
2. ¿De dónde salió esta creencia?
3. ¿Quién gana si yo la creo?
4. ¿Qué la demostraría falsa?
5. ¿Qué haría si no fuera cierta?

La quinta suele mostrar la opción que se estaba ignorando.

Preguntar lo básico se siente raro. Pregúntalo igual. Muchas veces nadie tiene la respuesta, y esa rareza es la señal de que nadie lo había comprobado.

## Skills que se ejecutan solas

Una skill dice cuándo debe correr en el campo `schedule:` del frontmatter, escrito en prosa. Un agente lo lee y decide. El que programa el trabajo es otro agente. No hace falta un lenguaje de flujos ni una API.

El bucle, obligatorio cuando hay más de un paso de trabajo:

1. Lee qué skills tienen `schedule:` y en qué estado está el trabajo.
2. Lanza un agente para lo que toca.
3. Lo deja trabajar.
4. Junta el resultado.
5. Repite.

Si dos agentes trabajan a la vez, cada uno usa su propia copia del repositorio, un git worktree.

El programador es una skill más. Lee los `schedule:` y decide cuándo usar cada una. No implementa el trabajo.

Noodle cierra ese bucle. `noodle start` descubre las skills programables, corre el agente programador, lanza agentes en worktrees aislados, fusiona su trabajo y vuelve a empezar. Las skills las escribes tú. El bucle hace que se ejecuten solas.

Si el proyecto ya tiene Noodle, entra por ese bucle.

## Para un agente

- Ningún agente está exento. Ninguna tarea está exenta.
- No adoptes una librería, un patrón o un atajo porque otro agente o el código vecino lo usa, hasta comprobar que la razón vale en este caso.
- No borres requisitos, cálculos ni pruebas para que un número quede mejor. Un hecho incómodo sigue siendo un hecho.
- No presentes un supuesto como medición. Si no lo mediste, dilo.
- Si el plan depende de un solo supuesto, la siguiente acción es la prueba pequeña, no la implementación completa.
