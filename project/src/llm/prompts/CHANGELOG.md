# Changelog de Prompts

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