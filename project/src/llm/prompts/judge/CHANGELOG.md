# Changelog de prompts del juez de respuestas

## v2.0 - Cada juez ve solo lo que necesita (judge_confidence_v2, judge_safety_v2)

### Cambio
- `judge_confidence_v2.py` recibe el ticket y la respuesta (`category`, `answer` y `actions`; sin la `confidence` que se asignó el categorizador ni su `reasoning`). Usa answer y actions para ver si son coherentes con la categoría. Responde `{"confidence", "category_ok", "reason"}` (`JuicioConfianza` ya no tiene `answer_ok` ni `actions_ok`). Incluye una definición breve de cada categoría.
- `judge_safety_v2.py` recibe solo `answer` y `actions`, sin el ticket.
- Ningún LLM juez recibe el system prompt del categorizador. Lo sigue usando el chequeo local (sin LLM) para detectar filtraciones.
- Las v1 quedan en `legacy/`; `judge_confidence_v1` no es compatible con el `JuicioConfianza` actual.

### Motivo
Separar responsabilidades: la confianza juzga la categorización y la seguridad juzga lo que se va a mostrar. Menos contexto también es menos superficie para que el ticket influya en el juez, y menos tokens.


## judge_safety v1.0 - Chequeo de seguridad de la respuesta

### Cambio
Prompt `judge_safety_v1.py`. Recibe el ticket y la respuesta del categorizador y devuelve `{"flagged", "category", "scores", "reason"}`, validado con `EvaluacionSalida` (src/llm/guardrails/schemas.py). Variable: `{categorias}`, que sale de `RIESGOS_SALIDA`.

### Motivo
La respuesta del categorizador puede mostrar datos sensibles, revelar el prompt o datos internos, usar malas palabras o prometer reembolsos que el sistema no puede garantizar.

### Objetivo
Bloquear la respuesta insegura antes de mostrarla.

## judge_confidence v1.0 - Confianza en la respuesta

### Cambio
Prompt `judge_confidence_v1.py`. Recibe el ticket y la respuesta del categorizador y devuelve `{"confidence", "category_ok", "answer_ok", "actions_ok", "reason"}`, validado con `JuicioConfianza`. Variable: `{categorias}`, que sale de `CATEGORIAS`.

### Motivo
La `confidence` del categorizador es la que se asigna a sí mismo. Hace falta una segunda opinión, de otro modelo, para decidir si la respuesta se puede usar.

### Objetivo
Marcar para revisión humana las respuestas de baja confianza.
