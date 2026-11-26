# Changelog de Prompts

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