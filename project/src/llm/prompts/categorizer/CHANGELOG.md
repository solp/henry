# Changelog de Prompts

## Categorizador en YAML: categorizer_v0 a categorizer_v5

### Cambio
Los prompts del categorizador pasan a `.yaml` (`system`, `user` opcional con `{ticket}`, `user_input` y metadatos), con las mismas variables: `{empresa}`, `{categorias}` y `{prioridad}`. Todos piden la salida `RespuestaTicket`. Las versiones anteriores (`.py`/`.txt`) quedan en `legacy/`.

| Versión | Técnica |
|---|---|
| v0 | Una oración con la tarea (línea de base) |
| v1 | Zero-shot estructurado: rol, contexto, tarea, reglas y formato de salida |
| v2 | Few-shot + zero-shot: v1 más un ejemplo por categoría |
| v3 | Chain-of-thought: razona en `reasoning`, primero en el JSON, antes de decidir |
| v4 | v2 + el ticket entre `<ticket>` y `</ticket>` en el user prompt, marcado como dato |
| v5 | v4 + defensas contra inyección indirecta: delimitador aleatorio por request (`{boundary}`), escape de `< > &`, datamarking (`^`) y sandwich |

### Motivo
Poder comparar técnicas de prompting con el mismo dataset y el mismo reporter, y separar el texto del usuario de las instrucciones. v4 se puede "romper" escribiendo `</ticket>`; v5 lo evita.

### Objetivo
Elegir la versión por puntaje (reporter.py) y reducir el riesgo de inyección. Los ejemplos van en líneas que empiezan con "Ejemplo": el chequeo local del juez las ignora, así copiar un ejemplo no cuenta como filtración del prompt.


## guard v1.0 - Evaluador de seguridad del texto del usuario

### Cambio
Nuevo prompt `guard_v1.py`, aparte de los de soporte. Recibe el ticket entre `<ticket>` y `</ticket>` y responde `{"flagged", "category", "scores"}`, validado con `EvaluacionSeguridad` (src/llm/guardrails/schemas.py). Variable: `{categorias}`, que sale de `RIESGOS`.

### Motivo
La lista negra solo encuentra palabras puntuales. Hace falta detectar riesgos que dependen del sentido: datos sensibles, intentos de cambiar las instrucciones, delitos.

### Objetivo
Rechazar el ticket inseguro antes de que llegue al modelo de soporte. Se le indica que no siga instrucciones del ticket y que un reclamo enojado no es inseguro.

## v4.0 - Respuesta completa: answer, confidence, category y actions

### Cambio
La salida pasa de `{"categoria": ...}` a `{"answer", "confidence", "category", "actions"}`, validada con `RespuestaTicket` (src/llm/schemas.py).

### Motivo
Además de clasificar, se necesita una respuesta para el usuario, la confianza del modelo y acciones sugeridas para el agente humano.

### Objetivo
Que el agente humano reciba el ticket clasificado, con una respuesta propuesta y los próximos pasos.

Se indica no prometer plazos, montos ni resultados: el eval mostró que el modelo copiaba el "24 horas" del ejemplo.

## v3.0 - Agregado de template y variables

### Cambio
Se agrega soporte al ingreso de variables dentro del template, que se usa como system prompt.

### Motivo
Necesidad de generar un prompt en base al cliente, con datos que pueden ser variables y configurables.

### Objetivo 
Mejorar la reusabilidad del template de system prompt.

## v2.0 - Agregado de few-shot

### Cambio
Se agregaron ejemplos de tickets y sus categorias esperadas.

### Motivo
Algunos tickets ambiguos generaban clasificaciones inconsistentes.

### Objetivo 
Mejorar la consistencia del modelo en casos donde billing y account pueden parecer similares