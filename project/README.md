# Conector LLM multi-proveedor

Conector para llamar a modelos de lenguaje (OpenAI, Anthropic, ...) a través de una interfaz única.
El código que lo usa no sabe qué proveedor responde: el conector se encarga de

- **reintentos** con backoff exponencial y jitter ante errores transitorios (5xx, 529, timeout, red);
- **rate limit (429)**: pasa al otro proveedor y solo espera si ninguno está disponible;
- **circuit breaker**: deja de llamar por un tiempo al proveedor que sigue fallando (5xx, timeout, red);
- **fallback**: si un proveedor falla, pasa de primario a secundario y, si está configurado, al opcional;
- **control de costo**: límite por request y presupuesto total, chequeados *antes* de llamar;
- **latencia y métricas**: mide cada llamada y resume tokens, costo y latencias por proveedor.

## Estructura

```
project/
├── README.md
├── requirements.txt
├── src/
│   ├── main.py                    CLI: lee el .env y arma el cliente
│   ├── config/
│   │   ├── config.py              load_env_file() y DEFAULT_ENV_FILE
│   │   ├── .env.example           plantilla de configuración
│   │   └── .env                   tu configuración (no se sube a git)
│   └── llm/                       el conector (recibe la configuración como dict)
│       ├── errors.py              errores normalizados + map_sdk_error()
│       ├── provider.py            LLMProvider, RawCompletion, Usage, Price, registro, modelos y precios por defecto
│       ├── client.py              LLMClient (reintentos, fallback, costo, métricas) y LLMResponse
│       ├── circuit_breaker.py     CircuitBreaker por proveedor (5xx, timeouts y red)
│       ├── openai_provider.py     OpenAIProvider
│       ├── anthropic_provider.py  AnthropicProvider
│       ├── metrics.py             JsonlMetricsWriter: escribe data/metrics.jsonl
│       ├── prompt_template.py     PromptTemplate: valida el template y arma el system final
│       ├── schemas.py             modelos pydantic de la respuesta (RespuestaTicket)
│       └── prompts/               templates de sistema versionados (LLM_SYSTEM_PROMPT_FILE)
├── evals/
│   ├── dataset.jsonl              tickets etiquetados (categoría + referencia de answer y actions)
│   └── runner.py                  corre el eval con modelos reales y muestra los scores
├── data/
│   └── metrics.jsonl              una línea por request (se genera solo, no se sube a git)
└── tests/
    ├── test_llm_conector.py
    └── test_evals.py              tests del runner, con proveedores falsos
```

## Instalación

```bash
pip install -r project/requirements.txt
cp project/src/config/.env.example project/src/config/.env   # y completar las API keys
```

---

## 1. Cómo llamarlo

### Desde la terminal

```bash
python3 project/src/main.py "Me cobraron dos veces" --var prioridad=alta
python3 project/src/main.py "Me cobraron dos veces" --var prioridad=alta --var empresa=TicketFlow
python3 project/src/main.py "La app no abre" --var prioridad=media --max-tokens 300
python3 project/src/main.py "La app no abre" --var prioridad=media --provider openai   # sin fallback
python3 project/src/main.py "La app no abre" --var prioridad=media --stream            # texto a medida que llega
python3 project/src/main.py "La app no abre" --var prioridad=media --env-file otra/ruta/.env
```

| Variable del template | De dónde sale |
|---|---|
| `{empresa}` | `EMPRESA_SOL` por defecto; se cambia con `--var empresa=...` |
| `{prioridad}` | Obligatoria: `--var prioridad=...`. Si falta o está vacía, sale con código 2 sin llamar a nadie |
| `{categorias}` | Siempre de `CATEGORIAS` (`src/llm/schemas.py`); un `--var categorias=...` se reemplaza |

El template configurado tiene que usar las tres, como `system_v4.py`.

Imprime las métricas (`summary()`) y la respuesta con proveedor, modelo, latencia y costo.

**Códigos de salida** (`echo $?` después de correrla):

| Código | Cuándo |
|---|---|
| `0` | Respuesta válida |
| `1` | Otros errores del LLM: proveedores caídos, 429, timeouts, circuito abierto, API key inválida… |
| `2` | Configuración o argumentos inválidos (por ejemplo, falta la prioridad): no se llamó a ningún proveedor |
| `3` | **Todos** los modelos respondieron, pero ninguno con JSON válido que cumpla `RespuestaTicket` |

El `3` solo aparece si fallaron todos por formato (JSON inválido o fuera del schema). Si uno falló por formato y otro, por ejemplo, por un 429, sale con `1`: ahí conviene reintentar más tarde, mientras que con `3` hay que revisar el prompt.

```bash
python3 project/src/main.py "$TICKET" --var prioridad=alta
case $? in
  0) echo "clasificado" ;;
  3) echo "el modelo no respetó el formato: revisar el prompt" ;;
  2) echo "configuración inválida" ;;
  *) echo "proveedores con problemas: reintentar más tarde" ;;
esac
```

### Desde Python

Con `project/src` en el path (por ejemplo, ejecutando desde esa carpeta):

```python
import os
from config.config import DEFAULT_ENV_FILE, load_env_file
from llm.client import LLMClient
from llm.errors import LLMError, BudgetExceededError

# 1. Armar la configuración: el .env como base, la shell lo pisa.
settings = {**load_env_file(DEFAULT_ENV_FILE), **os.environ}

# 2. Crear el cliente (una vez; acumula gasto y métricas).
client = LLMClient.from_settings(settings)

# 3. Llamar.
try:
    resp = client.complete(
        "¿Qué es un embedding?",
        max_tokens=300,                       # tope de salida (también acota el costo)
        temperature=None,                     # opcional; Anthropic lo ignora
        provider=None,                        # None = primario -> secundario -> opcional
    )
    print(resp.text)
    print(resp.provider, resp.model, resp.latency_ms, resp.cost_usd, resp.attempts)
    print(resp.usage.input_tokens, resp.usage.output_tokens, resp.usage.total_tokens)
    print(resp.to_dict())                 # todo junto, listo para loguear como JSON
except BudgetExceededError as e:
    print("Se pasaría del presupuesto:", e)
except LLMError as e:
    print("Falló:", e)

print(client.summary())   # métricas por proveedor
print(client.spent_usd)   # gasto acumulado
```

También se puede armar sin `.env`, pasando un dict directamente:

```python
client = LLMClient.from_settings({
    "LLM_PRIMARY_PROVIDER": "anthropic",
    "ANTHROPIC_API_KEY": "sk-ant-...",
    "ANTHROPIC_MODEL": "claude-haiku-5-5",
    "LLM_SECONDARY_PROVIDER": "openai",
    "GROQ_API_KEY": "gsk_...",
})
```

### Prompt de sistema

El system es un **template versionado** en `src/llm/prompts/`. La versión se elige por configuración, y sus variables se reciben en cada llamada:

```python
# src/llm/prompts/system_v4.py (resumido)
TEMPLATE = """Role: Eres un agente de soporte de {empresa}
Context: Categorias validas: {categorias}
Prioridad del cliente: {prioridad}
Salida: solo un JSON con exactamente estos campos: "answer", "confidence", "category", "actions"
"""
```

```bash
LLM_SYSTEM_PROMPT_FILE=system_v4.py   # lee src/llm/prompts/system_v4.py
```

```python
resp = client.complete(
    "Me cobraron dos veces este mes",     # mensaje del usuario (el ticket)
    variables={
        "empresa": "TicketFlow",
        "categorias": CATEGORIAS,         # de llm.schemas: las mismas que valida RespuestaTicket
        "prioridad": "alta",
    },
    response_model=RespuestaTicket,
)
```

- El contenido del usuario va en el mensaje, no en el template, para que no tenga la autoridad del system.
- Los archivos `.py` deben definir `TEMPLATE` como texto fijo, y **no se ejecutan**. También se aceptan `.txt` y `.md`.
- Las variables se escriben `{nombre}`. Para una llave literal se usa `{{` y `}}`.
- **Todas las variables son obligatorias y no se aceptan extras:** si no coinciden, se lanza `PromptVariablesError` antes de llamar a un proveedor.
- Las listas se escriben separadas por coma.
- Un template mal formado rompe al crear el cliente.

- Si la variable no está definida, se usa `default.md`.
- Se permiten subcarpetas, como `ventas/base.md`, pero no archivos fuera de `prompts/`.
- El cliente carga el template **una vez, al crearse con `from_settings`**, y arma el system final en cada llamada. Ese mismo texto se usa en reintentos y fallbacks.
- **Es la única fuente del system:** `complete()` y `stream()` solo reciben `variables`, y la CLI no tiene `--system`.

`REQUIRES_SYSTEM_PROMPT` define qué pasa si no hay prompt:

| Caso | `false` (por defecto) | `true` |
|---|---|---|
| El archivo existe y tiene texto | Lo usa | Lo usa |
| El archivo no existe | Sigue sin system (avisa si el nombre se configuró) | Error al iniciar |
| El archivo está vacío | Sigue sin system | Error al iniciar |
| Ruta fuera de `prompts/` o archivo ilegible | Error al iniciar | Error al iniciar |

El error al iniciar es un `ConfigError`: la CLI termina con código 2 sin llamar a ningún proveedor.

Para ver qué template está en uso:

```python
client = LLMClient.from_settings(settings)   # acá carga el template, o rompe si es obligatorio y falta
print(client.system_prompt)                  # template sin completar; None si no hay
print(client.system_prompt_variables)        # variables que hay que pasar en cada llamada
```

### Respuesta JSON

`complete()` siempre espera JSON. `resp.text` tiene el texto original y `resp.data` el JSON ya parseado con `json.loads`:

```python
resp = client.complete("Me cobraron dos veces", variables={...})
print(resp.data["category"])
```

| Proveedor | Cómo se pide el JSON |
|---|---|
| OpenAI / Groq | `response_format={"type": "json_object"}` |
| Anthropic | Por el prompt de sistema: su API no tiene un modo JSON libre, solo con un esquema de campos fijo |

- **El prompt tiene que pedir JSON.** OpenAI rechaza `json_object` si los mensajes no mencionan "JSON", y Anthropic solo responde JSON si el prompt se lo pide. `system_v3.py` y `system_v4.py` ya lo hacen, `default.md` no.
- **Si la respuesta no es JSON válido,** se lanza `InvalidJSONResponseError` y se pasa al siguiente proveedor. Esa llamada se cobra igual y no cuenta como falla para el circuit breaker, porque el proveedor respondió.
- Se acepta el JSON envuelto en un bloque ` ```json ... ``` `, que algunos modelos agregan.
- `stream()` no pide ni valida JSON: entrega texto libre y `response.data` queda en `None`.

#### Formato de la respuesta con pydantic

La respuesta esperada se declara como una clase de pydantic, con sus restricciones, en `src/llm/schemas.py`:

```json
{"answer": "Revisamos tu pago y te avisamos en 24 horas.",
 "confidence": 0.9,
 "category": "billing",
 "actions": ["Verificar el estado del pago", "Contactar al cliente con el resultado"]}
```

```python
Categoria = Literal["billing", "technical", "account", "other"]
CATEGORIAS = get_args(Categoria)   # ("billing", "technical", "account", "other")
Texto = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

class RespuestaTicket(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answer: Texto = Field(max_length=4000)        # respuesta para el usuario
    confidence: float = Field(ge=0, le=1)          # confianza en la categoría
    category: Categoria                            # una de las categorías válidas
    actions: list[Texto] = Field(max_length=10)    # acciones sugeridas para el agente humano
```

Se pasa como `response_model`: además de ser JSON, la respuesta tiene que cumplir la clase, y `resp.data` es una instancia de ella:

```python
from llm.schemas import CATEGORIAS, RespuestaTicket

resp = client.complete("Me cobraron dos veces",
                       variables={"empresa": "ACME", "categorias": CATEGORIAS, "prioridad": "alta"},
                       response_model=RespuestaTicket)
print(resp.data.category)     # "billing"
print(resp.data.confidence)   # 0.9
for accion in resp.data.actions:
    print("-", accion)
```

- **Las categorías se declaran una sola vez,** en el `Literal`. `CATEGORIAS` sale de ese mismo tipo y es lo que se le pasa al template, así lo que se le pide al modelo y lo que se valida no pueden quedar distintos. Para agregar una categoría, se agrega al `Literal`.
- **Qué se rechaza:**

  | Campo | Se rechaza |
  |---|---|
  | `answer` | vacío o solo espacios, no texto, más de 4000 caracteres |
  | `confidence` | menor que 0 o mayor que 1, texto (`"0.9"`), `true`, `null`. Un entero como `1` sí vale |
  | `category` | fuera de la lista, con otra mayúscula (`"Billing"`), vacía |
  | `actions` | que no sea lista, con una acción vacía o que no sea texto, más de 10 acciones. La lista vacía sí vale |
  | cualquiera | que falte (los cuatro son obligatorios), o que venga un campo de más (`extra="forbid"`) |

- Los textos se guardan sin espacios al principio ni al final.
- **Si no cumple,** se lanza `InvalidResponseSchemaError`, que es un `InvalidJSONResponseError`, y se trata igual: **no se reintenta en el mismo proveedor**, se pasa al siguiente, se cobra y no cuenta para el circuit breaker. `.errors` tiene el detalle de pydantic y `.text` la respuesta.
- **En la CLI se aplica siempre:** envía `empresa`, `prioridad` y `categorias` (de `CATEGORIAS`) y valida con `RespuestaTicket`. Con un template que no use las tres, como `default.md`, la llamada falla con `PromptVariablesError`.
- Para otro formato de respuesta, se declara otra clase en `schemas.py` y se pasa como `response_model`.

### Mensaje completo o de a fragmentos

El cliente y cada proveedor exponen dos métodos, y quien llama elige cuál usar:

- `complete()` espera y devuelve el mensaje completo (`LLMResponse`).
- `stream()` devuelve un `LLMStream`, que se recorre con `for` y entrega cada fragmento de texto.

```python
stream = client.stream("Contame un cuento", max_tokens=500)
try:
    for texto in stream:
        print(texto, end="", flush=True)
    print(stream.response.cost_usd)     # LLMResponse, disponible al terminar
except LLMError as e:
    print("Se cortó:", e)
    print("Recibido hasta acá:", stream.text)
```

Reglas del streaming:

- **Reintentos y fallback solo antes del primer fragmento.** Después, el error llega al consumidor y lo recibido queda en `stream.text`, para no mezclar dos respuestas.
- **Salir del `for` antes de tiempo** (o llamar a `stream.close()`) corta la conexión. En ese caso `stream.response` queda en `None`.
- **Costo de un stream cortado:** el proveedor no informa los tokens, así que se suma al presupuesto una estimación según el texto recibido.

### Qué devuelve `complete()`

`LLMResponse` con:

| Campo | Descripción |
|---|---|
| `text` | Texto de la respuesta |
| `provider` / `model` | Quién respondió realmente (puede no ser el primero si hubo fallback) |
| `usage` | Tokens consumidos (`Usage`, ver abajo) |
| `cost_usd` | Costo real de la llamada, calculado a partir de `usage` |
| `latency_ms` | Latencia del intento exitoso |
| `attempts` | Intentos en ese proveedor (1 = sin reintentos) |
| `stop_reason` | Motivo de corte (`end_turn`, `stop`, `max_tokens`, ...) |
| `id` | Id de la respuesta en el proveedor (útil para soporte o logs) |
| `raw` | Respuesta original del SDK, para datos que el conector no normaliza |

`resp.to_dict()` devuelve todo menos `raw`, listo para serializar a JSON.

`Usage` es igual para todos los proveedores (cada uno traduce sus campos):

| Campo | Descripción |
|---|---|
| `input_tokens` | Tokens de entrada **sin** caché (a precio normal) |
| `output_tokens` | Tokens de salida (incluye razonamiento/thinking) |
| `cache_read_tokens` | Tokens de entrada leídos de caché (más baratos) |
| `cache_write_tokens` | Tokens de entrada escritos en caché |
| `reasoning_tokens` | Parte de `output_tokens` usada en razonamiento, si el proveedor lo informa; si no, `None` |
| `total_tokens` | Suma de todo lo anterior (sin contar `reasoning_tokens` dos veces) |

Los `Usage` se pueden sumar (`u1 + u2`), y `client.summary()` muestra el total por proveedor.

### Errores

Todos heredan de `LLMError` (en `llm/errors.py`); el código que usa el conector nunca ve excepciones de un SDK.

| Error | Cuándo | ¿Se reintenta? |
|---|---|---|
| `RateLimitError` | 429 | Primero prueba otro proveedor (ver "Rate limit") |
| `RetryAfterTooLongError` | Todos en espera y el primero en liberarse supera `LLM_BACKOFF_MAX_S`; `.retry_after_s` indica cuánto falta. Hereda de `RateLimitError` | No |
| `LLMTimeoutError` | timeout / 408 | Sí, hasta agotar reintentos o abrir el circuito |
| `ProviderUnavailableError` | 5xx, 529, error de red | Sí, hasta agotar reintentos o abrir el circuito |
| `InvalidJSONResponseError` | La respuesta de `complete()` no es JSON válido; `.text` tiene la respuesta | No → siguiente proveedor |
| `InvalidResponseSchemaError` | El JSON no cumple el `response_model`; `.errors` tiene el detalle de pydantic | No → siguiente proveedor |
| `PromptVariablesError` | Las `variables` de la llamada no coinciden con las del template | No, falla antes de llamar |
| `CircuitOpenError` | El circuito del proveedor está abierto por 5xx, timeouts o red. Se lanza si todos están abiertos; `.retry_after_s` indica la próxima prueba (`None` si se agotaron) | No |
| `AuthError` | 401/402/403, falta API key | No → siguiente proveedor |
| `BadRequestError` | 400/404/413/422 (ej. modelo inexistente) | No → siguiente proveedor |
| `RefusalError` | el modelo se negó a responder | No → siguiente proveedor |
| `BudgetExceededError` | la llamada superaría un límite de costo | No (se prueba el siguiente proveedor, por si es más barato) |
| `AllProvidersFailedError` | ningún proveedor respondió; `.errors` tiene el detalle | — |
| `ConfigError` | configuración inválida (al crear el cliente) | — |

### 429 y 5xx: qué hace el cliente

Un 429 significa que se agotó el cupo, así que conviene ir a otro proveedor. Un 5xx, timeout o error de red puede ser pasajero, así que primero se reintenta y, si sigue fallando, se abre el circuito.

| | 429 (rate limit) | 5xx, timeout o error de red |
|---|---|---|
| **Primera reacción** | Pasa de inmediato al siguiente proveedor | Reintenta en el mismo proveedor |
| **Espera** | `Retry-After` exacto o, si no viene, backoff con jitter | Backoff con jitter (respeta `Retry-After`, con tope) |
| **Si no queda ningún proveedor** | Espera al primero que se libere y hace otra ronda | Lanza un error, sin esperar |
| **Límite** | `LLM_MAX_RETRIES` rondas de espera | `LLM_MAX_RETRIES` reintentos o `LLM_CB_FAILURE_THRESHOLD` fallos |
| **Error final** | `RetryAfterTooLongError` o `AllProvidersFailedError` | `CircuitOpenError` o `AllProvidersFailedError` |
| **Estado que guarda** | Espera por proveedor | Circuito por proveedor |

En `stream()` estas reglas aplican **antes del primer fragmento**. Después ya no se reintenta ni se cambia de proveedor: el error llega al consumidor. Un 5xx, timeout o corte de red a mitad del stream igual suma un fallo al circuito.

### Backoff exponencial con jitter

```python
delay = min(LLM_BACKOFF_BASE_S * 2 ** (intento - 1), LLM_BACKOFF_MAX_S)
espera = random.uniform(delay / 2, delay)
```

La espera se duplica en cada intento, sin superar el máximo. El jitter elige un valor al azar para que varios clientes no reintenten todos en el mismo momento. Con los valores por defecto (`0.5` y `8`):

| Intento | `delay` | Espera real |
|---|---|---|
| 1 | 0.5 s | entre 0.25 y 0.5 s |
| 2 | 1 s | entre 0.5 y 1 s |
| 3 | 2 s | entre 1 y 2 s |
| 4 | 4 s | entre 2 y 4 s |
| 5 o más | 8 s | entre 4 y 8 s |

### Rate limit (429)

1. El proveedor que devuelve 429 queda **en espera** y se pasa de inmediato al siguiente.
2. La espera dura lo que indica `Retry-After`. Si no viene o no es un número de segundos válido, se usa **backoff exponencial con jitter**, que crece con cada 429 seguido de ese proveedor y se reinicia con una respuesta exitosa.
3. Si ninguno está disponible, el cliente espera al **primero que se libere** y hace otra ronda, hasta `LLM_MAX_RETRIES` esperas.
4. Si esa espera supera `LLM_BACKOFF_MAX_S`, no espera y lanza `RetryAfterTooLongError`.

```text
primario   -> 429, Retry-After: 3   (en espera 3 s)
secundario -> 429, Retry-After: 5   (en espera 5 s)
el cliente espera 3 s
primario   -> responde ok
```

La espera se mantiene entre llamadas del mismo cliente: mientras dure, ese proveedor no se vuelve a llamar.

```python
try:
    resp = client.complete("hola")
except RetryAfterTooLongError as e:
    print(f"Sin proveedores disponibles. Probá de nuevo en {e.retry_after_s:.0f}s")
```

### Circuit breaker (5xx, timeouts y red)

Cada proveedor tiene su circuito. Cuentan como fallo las respuestas HTTP 5xx (incluido 529), los timeouts y los errores de red. Los 429 tienen su propia espera, y los errores como 400 o 401 no cuentan:

```text
CERRADO ── LLM_CB_FAILURE_THRESHOLD fallos seguidos ──> ABIERTO
ABIERTO ── pasan LLM_CB_OPEN_S segundos ───────────> SEMIABIERTO
SEMIABIERTO ── LLM_CB_HALF_OPEN_SUCCESSES ok ──────> CERRADO
SEMIABIERTO ── un fallo ───────────────────────────> ABIERTO
```

- **Abierto:** el proveedor no se llama y se pasa directo al siguiente, sin esperar.
- **Semiabierto:** las llamadas son pruebas. Si una falla, el circuito se abre de nuevo sin reintentar.
- **Máximo:** tras `LLM_CB_MAX_OPENS` aperturas seguidas deja de probar, hasta llamar a `client.reset_circuit("nombre")` o crear otro cliente.
- **Todos abiertos:** se lanza `CircuitOpenError`, sin bloquear la aplicación.

**Cómo se cuentan los fallos:** se suma uno por cada **intento HTTP** al proveedor, no por cada llamada a `complete()` o `stream()`. Por eso, con los valores por defecto, una sola llamada puede abrir el circuito:

```text
client.complete("hola")
  intento 1 -> timeout -> fallos = 1 -> espera y reintenta
  intento 2 -> 503     -> fallos = 2 -> espera y reintenta
  intento 3 -> timeout -> fallos = 3 -> ABRE el circuito
  pasa al siguiente proveedor
```

- Los fallos son **seguidos y por proveedor**: una respuesta exitosa reinicia la cuenta, y los de un proveedor no afectan a otro.
- La cuenta **se mantiene entre llamadas** del mismo cliente.
- Con `LLM_CB_FAILURE_THRESHOLD=3` nunca se hacen más de 3 intentos seguidos contra un proveedor que falla, aunque `LLM_MAX_RETRIES` sea mayor. Para más reintentos, hay que subir los dos valores.
- Un `<P>_TIMEOUT_S` demasiado corto puede abrir el circuito aunque el proveedor funcione, porque cada timeout cuenta como fallo. Para respuestas largas conviene un timeout amplio o `stream()`.

```python
try:
    resp = client.complete("hola")
except CircuitOpenError as e:
    print(f"[{e.provider}] no disponible. Próxima prueba en: {e.retry_after_s}")
```

El estado de cada circuito aparece en `client.summary()` como `closed`, `open` o `half_open`.

> **Pendiente (Redis):** hoy los circuitos y las esperas por 429 viven en memoria, así que se pierden al reiniciar y no se comparten entre procesos.

---

## 2. Cambiar modelo, API key y demás dentro de un SDK existente

Todo se configura en `src/config/.env` (ver `.env.example`). No hace falta tocar código.
Las variables de un proveedor llevan como prefijo **su nombre en mayúsculas**.

| Variable | Qué controla | Default |
|---|---|---|
| `LLM_PRIMARY_PROVIDER` | Proveedor que se intenta primero (obligatorio, con default) | `anthropic` |
| `LLM_SECONDARY_PROVIDER` | Respaldo del primario, debe ser distinto (obligatorio, con default) | `openai` |
| `LLM_OPTIONAL_PROVIDER` | Tercer proveedor, se usa si fallan los otros dos | sin definir |
| `LLM_SYSTEM_PROMPT_FILE` | Versión del template de sistema, dentro de `src/llm/prompts/` | `default.md` |
| `REQUIRES_SYSTEM_PROMPT` | Si es `true`, la aplicación no arranca sin un prompt con texto | `false` |
| `<P>_API_KEY` | API key | — |
| `GROQ_API_KEY` | API key de Groq. Tiene prioridad sobre `<P>_API_KEY` en proveedores de tipo `openai`, y solo se envía a Groq | — |
| `<P>_BASE_URL` | URL de la API, solo para proveedores de tipo `openai` | `https://api.groq.com/openai/v1` |
| `<P>_MODEL` | Modelo | ver `DEFAULT_MODELS` en `provider.py` |
| `<P>_TIMEOUT_S` | Timeout por llamada, en segundos | `60` |
| `<P>_PRICE_INPUT` / `<P>_PRICE_OUTPUT` | Precio USD por millón de tokens (si el modelo no está en `DEFAULT_PRICING`) | — |
| `<P>_TYPE` | Qué SDK usar. Opcional: solo hace falta si el nombre del proveedor no es un tipo registrado (`openai`, `anthropic`) | el nombre del proveedor |
| `ANTHROPIC_EFFORT` | `low` / `medium` / `high` / `xhigh` / `max` | `medium` (del modelo) |
| `ANTHROPIC_SERVER_FALLBACKS` | Si el modelo rechaza el pedido, Anthropic reintenta con otro Claude | `true` |
| `LLM_MAX_RETRIES` | Reintentos por proveedor ante errores transitorios, y rondas de espera ante 429 | `2` |
| `LLM_BACKOFF_BASE_S` / `LLM_BACKOFF_MAX_S` | Espera inicial y máxima. Un `Retry-After` mayor al máximo lanza `RetryAfterTooLongError` si no hay otro proveedor | `0.5` / `8` |
| `LLM_CB_FAILURE_THRESHOLD` | Fallos seguidos (5xx, timeouts o red) para abrir el circuito | `3` |
| `LLM_CB_OPEN_S` | Segundos abierto antes de probar de nuevo | `30` |
| `LLM_CB_HALF_OPEN_SUCCESSES` | Pruebas exitosas para volver a cerrarlo | `2` |
| `LLM_CB_MAX_OPENS` | Aperturas seguidas antes de dejar de probar | `5` |
| `LLM_MAX_COST_PER_REQUEST_USD` | Tope de costo estimado por llamada | sin límite |
| `LLM_BUDGET_USD` | Tope de gasto acumulado del cliente | sin límite |
| `LLM_SLOW_CALL_MS` | Umbral para loguear una llamada lenta | sin aviso |

### Ejemplos

**Cambiar de modelo** (si ya tiene precio cargado, alcanza con esto):

```bash
ANTHROPIC_MODEL=claude-haiku-5-5
```

**Usar un modelo sin precio cargado**: hay que darle precio, si no el cliente no arranca (sin precio no hay control de costo):

```bash
OPENAI_MODEL=gpt-nuevo
OPENAI_PRICE_INPUT=1.25
OPENAI_PRICE_OUTPUT=10.00
```

O agregarlo de forma permanente en `DEFAULT_PRICING` (`src/llm/provider.py`).

**Groq**: el proveedor `openai` usa el SDK de OpenAI apuntando a Groq, con el modelo `openai/gpt-oss-20b`:

```bash
GROQ_API_KEY=gsk_...
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_MODEL=openai/gpt-oss-20b
```

Para usar la API de OpenAI, cambiá la URL y el modelo, y definí su key:

```bash
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4.1-mini
OPENAI_API_KEY=sk-...
```

**Cambiar la API key**: `OPENAI_API_KEY=sk-...` en el `.env`, o exportarla en la shell
(`export OPENAI_API_KEY=sk-...`), que tiene prioridad sobre el archivo.

**Cambiar el orden o sumar el proveedor opcional**:

```bash
LLM_PRIMARY_PROVIDER=openai        # OpenAI primero
LLM_SECONDARY_PROVIDER=anthropic   # Anthropic de respaldo
LLM_OPTIONAL_PROVIDER=claude_rapido   # tercero, no obligatorio
```

**Cuándo definir `<P>_TYPE`**: el cliente usa el nombre del proveedor como tipo si no encuentra esa variable.
Por eso `OPENAI_TYPE` y `ANTHROPIC_TYPE` no hacen falta: `openai` y `anthropic` ya son tipos registrados.
Con un nombre inventado sí es obligatoria. Sin ella, el cliente no arranca y muestra
`tipo de proveedor desconocido: claude_rapido (definí CLAUDE_RAPIDO_TYPE)`.

| Nombre del proveedor | `<P>_TYPE` | SDK que usa |
|---|---|---|
| `openai` | no hace falta | OpenAI |
| `anthropic` | no hace falta | Anthropic |
| `claude_rapido` | `CLAUDE_RAPIDO_TYPE=anthropic` | Anthropic |

**Dos modelos del mismo SDK** (por ejemplo, uno barato primero y uno potente de respaldo):
inventá un nombre y decile qué SDK usar con `<NOMBRE>_TYPE`.

```bash
LLM_PRIMARY_PROVIDER=claude_rapido
LLM_SECONDARY_PROVIDER=anthropic
CLAUDE_RAPIDO_TYPE=anthropic
CLAUDE_RAPIDO_MODEL=claude-haiku-5-5
CLAUDE_RAPIDO_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-opus-5-5
ANTHROPIC_API_KEY=sk-ant-...
```

**Cambiar valores por defecto en el código**: en `src/llm/provider.py`, `DEFAULT_MODELS` (modelo de cada SDK
cuando no hay `<P>_MODEL`) y `DEFAULT_PRICING` (tabla de precios). `Price` acepta además precios de caché
(`cache_read_per_mtok`, `cache_write_per_mtok`); si no se indican, se cobra la caché al precio de input.
Verificar los precios contra las páginas oficiales de cada proveedor.

---

## 3. Agregar un SDK nuevo

Ejemplo: agregar un proveedor `mistral`. Son cuatro pasos.

### Paso 1: crear `src/llm/mistral_provider.py`

Implementar `LLMProvider.complete()` (mensaje completo) y `LLMProvider.stream()` (generador de `StreamChunk`,
cuyo último elemento trae `completion`). Reglas del contrato:

- Hacer **una sola** llamada: los reintentos los maneja `LLMClient`. Si el SDK reintenta solo, desactivarlo (`max_retries=0` o similar).
- Devolver un `RawCompletion` con el texto y un `Usage`. Traducir los campos de uso del SDK a `Usage`
  (en particular: `input_tokens` va **sin** los tokens de caché; esos van en `cache_read_tokens`).
  Conviene hacerlo en una función aparte (`usage_from_<sdk>`) para poder testearla sin el SDK,
  como `usage_from_openai` y `usage_from_anthropic`.
- Lanzar **solo** `LLMError`: traducir las excepciones del SDK (ver abajo).
- Importar el SDK dentro de `_get_client()`: así, si no está instalado, solo falla ese proveedor y el resto sigue funcionando.

```python
"""Proveedor Mistral."""

from __future__ import annotations

from .errors import (AuthError, BadRequestError, ConfigError, LLMTimeoutError,
                     ProviderUnavailableError, RateLimitError)
from .provider import LLMProvider, RawCompletion, StreamChunk, Usage


class MistralProvider(LLMProvider):
    _client = None

    def _get_client(self):
        if self._client is None:
            try:
                import mi_sdk  # el paquete oficial del proveedor
            except ImportError as e:
                raise ConfigError(f"SDK no instalado: {e}", provider=self.name) from e
            if not self.api_key:
                raise AuthError(f"falta {self.name.upper()}_API_KEY", provider=self.name)
            self._sdk = mi_sdk
            self._client = mi_sdk.Client(api_key=self.api_key, timeout=self.timeout_s)
        return self._client

    def complete(self, prompt, *, system, max_tokens, temperature):
        client = self._get_client()
        try:
            r = client.chat(model=self.model, prompt=prompt, system=system,
                            max_tokens=max_tokens)            # adaptar a la API real del SDK
        except self._sdk.RateLimitError as e:
            raise RateLimitError(str(e), provider=self.name) from e
        except self._sdk.TimeoutError as e:
            raise LLMTimeoutError(str(e), provider=self.name) from e
        except self._sdk.APIError as e:
            code = getattr(e, "status_code", None)
            if code in (401, 403):
                raise AuthError(str(e), provider=self.name, status_code=code) from e
            if code and code >= 500:
                raise ProviderUnavailableError(str(e), provider=self.name, status_code=code) from e
            raise BadRequestError(str(e), provider=self.name, status_code=code) from e

        return RawCompletion(
            text=r.text,
            usage=usage_from_mistral(r.usage),
            stop_reason=r.finish_reason,
            model=r.model,
            id=r.id,
            raw=r,
        )

    def stream(self, prompt, *, system, max_tokens, temperature):
        client = self._get_client()
        parts, usage = [], None
        try:
            for event in client.chat_stream(model=self.model, prompt=prompt, system=system,
                                            max_tokens=max_tokens):  # adaptar a la API real del SDK
                usage = event.usage or usage
                if event.text:
                    parts.append(event.text)
                    yield StreamChunk(text=event.text)
        except self._sdk.APIError as e:
            raise ProviderUnavailableError(str(e), provider=self.name) from e  # traducir como en complete()
        yield StreamChunk(completion=RawCompletion(text="".join(parts), usage=usage_from_mistral(usage),
                                                   model=self.model))


def usage_from_mistral(u) -> Usage:
    """Traduce el uso que informa el SDK a Usage (adaptar a los nombres reales de campos)."""
    if u is None:
        return Usage()
    return Usage(
        input_tokens=u.prompt_tokens,
        output_tokens=u.completion_tokens,
    )
```

> Si el SDK tiene la misma jerarquía de errores que `openai` y `anthropic` (`APITimeoutError`,
> `APIConnectionError`, `APIStatusError` con `.status_code`), alcanza con
> `raise map_sdk_error(self._sdk, e, self.name) from e`, como hacen esos dos proveedores.

### Paso 2: registrarlo en `src/llm/provider.py`

El import va **dentro** de `provider_types()` (los proveedores importan `provider.py`; importarlos
arriba de todo generaría un import circular):

```python
PROVIDER_MISTRAL = "mistral"   # junto a PROVIDER_ANTHROPIC y PROVIDER_OPENAI

def provider_types() -> dict[str, type[LLMProvider]]:
    from .anthropic_provider import AnthropicProvider
    from .mistral_provider import MistralProvider
    from .openai_provider import OpenAIProvider

    return {PROVIDER_OPENAI: OpenAIProvider, PROVIDER_ANTHROPIC: AnthropicProvider,
            PROVIDER_MISTRAL: MistralProvider}

DEFAULT_MODELS = {
    ...,
    PROVIDER_MISTRAL: "nombre-del-modelo",
}

DEFAULT_PRICING = {
    ...,
    "nombre-del-modelo": Price(input, output),   # USD por millón de tokens
}
```

Si el proveedor tiene opciones propias (como `ANTHROPIC_EFFORT`), leerlas en `LLMClient.from_settings()` (`client.py`),
junto al bloque `if ptype == PROVIDER_ANTHROPIC:`, y pasarlas en `options`. Quedan disponibles en el
proveedor como `self.options`.

### Paso 3: configurarlo

En `src/config/.env` y en `.env.example`:

```bash
LLM_PRIMARY_PROVIDER=anthropic
LLM_SECONDARY_PROVIDER=openai
LLM_OPTIONAL_PROVIDER=mistral
MISTRAL_API_KEY=...
MISTRAL_MODEL=nombre-del-modelo
MISTRAL_TIMEOUT_S=60
```

Y agregar el SDK a `requirements.txt`.

### Paso 4: probarlo

Los tests usan un proveedor falso (`FakeProvider`), así que no gastan dinero. Para el proveedor nuevo,
conviene testear la traducción de errores como en `ErrorMappingTests`, y después hacer una llamada real:

```bash
python3 -m unittest discover -s project/tests -v
python3 project/src/main.py "hola" --var prioridad=alta --provider mistral --max-tokens 50
```

---

## Métricas por request (`data/metrics.jsonl`)

Cada `complete()` o `stream()` agrega **una línea JSON** a `data/metrics.jsonl`, haya salido bien o mal. La CLI y el eval lo hacen siempre; `LLM_METRICS_FILE` cambia el archivo (relativo a `project/`) y `LLM_METRICS_FILE=off` lo desactiva. La carpeta `data/` está en `.gitignore`.

Ejemplo (formateado; en el archivo es una sola línea): Anthropic devuelve 500 tres veces, se abre su circuito y OpenAI responde fuera de formato.

```json
{"timestamp": "2026-11-26T00:55:15.766Z", "source": "cli", "request_id": "248bf7b1...",
 "kind": "complete", "status": "error", "provider": null, "model": null,
 "tokens": {"prompt": 10, "completion": 2, "total": 12}, "latency_s": 0.936, "cost_usd": 1.35e-06,
 "providers_tried": ["anthropic", "openai"], "fallback": true, "attempts_total": 4, "retries": 2,
 "rate_limit_waits": 0, "waited_s": 0.133,
 "circuit_opened": ["anthropic"],
 "circuits": {"anthropic": {"before": "closed", "after": "open"}, "openai": {"before": "closed", "after": "closed"}},
 "skipped": [],
 "attempts": [
   {"provider": "anthropic", "attempt": 1, "ok": false, "error_type": "ProviderUnavailableError", "status_code": 500, "decision": "retry", ...},
   {"provider": "anthropic", "attempt": 2, "ok": false, "error_type": "ProviderUnavailableError", "status_code": 500, "decision": "retry", ...},
   {"provider": "anthropic", "attempt": 3, "ok": false, "error_type": "ProviderUnavailableError", "status_code": 500, "decision": "next_provider", ...},
   {"provider": "openai", "attempt": 1, "ok": false, "error_type": "InvalidResponseSchemaError", "decision": "next_provider",
    "latency_s": 0.173, "tokens": {"prompt": 10, "completion": 2, "total": 12}, "cost_usd": 1.35e-06, ...}],
 "error": {"type": "AllProvidersFailedError", "message": "..."}}
```

| Campo | Qué es |
|---|---|
| `timestamp` | Inicio del request, en UTC (ISO 8601) |
| `source` | Quién lo hizo: `cli`, `eval` o `eval-judge` |
| `kind` / `status` | `complete` o `stream`; `ok`, `error` o `cancelled` (stream cortado por el consumidor) |
| `provider` / `model` | Quién respondió; `null` si falló |
| `tokens` | `prompt` (incluye caché), `completion` (incluye razonamiento) y `total`, **sumando todos los intentos** que se facturaron |
| `latency_s` | Duración total del request en segundos, incluidas las esperas |
| `cost_usd` | Costo estimado a precio de lista, sumando todos los intentos (también los fallidos que se cobran, como un JSON inválido o un stream cortado) |
| `providers_tried` | Proveedores a los que se les hizo al menos un intento, en orden |
| `fallback` | `true` si intervino más de un proveedor o se salteó alguno |
| `attempts_total` / `retries` | Intentos HTTP en total, y cuántos fueron reintentos en el mismo proveedor |
| `rate_limit_waits` / `waited_s` | Esperas por 429 con todos los proveedores limitados, y segundos esperados en total (backoff incluido) |
| `circuit_opened` | Proveedores cuyo circuito se abrió durante este request |
| `circuits` | Estado de cada circuito antes y después |
| `skipped` | Proveedores salteados sin intento HTTP, con el motivo: `circuit_open`, `rate_limited` o `budget` |
| `attempts` | Un elemento por intento: proveedor, modelo, número de intento, `ok`, `error_type`, `status_code`, `error`, `decision` (`retry` o `next_provider`), latencia, tokens y costo |
| `error` | Error final, si falló |

Para analizarlo, cada línea se lee con `json.loads`. Por ejemplo, con pandas: `pd.read_json("data/metrics.jsonl", lines=True)`.

## Evals: calidad del prompt y el modelo

Los tests verifican que el **código** funcione, con proveedores falsos. El eval mide qué tan bien **responde el modelo** con el prompt actual, con llamadas reales.

```bash
cd project
python3 evals/runner.py                     # los 36 casos, prompt system_v4.py
python3 evals/runner.py --limit 5           # prueba rápida
python3 evals/runner.py --prompt system_v3.py --out evals/results/v3.json
python3 evals/runner.py --no-judge          # solo category, sin juez
```

Usa Groq en el plan gratis: `openai/gpt-oss-20b` responde los tickets y `openai/gpt-oss-120b` hace de juez. Se cambian con `--model` y `--judge-model`. Necesita la API key de Groq en `OPENAI_API_KEY` o `GROQ_API_KEY`. El costo que imprime es a precio de lista: en el plan gratis no se cobra. Si Groq responde 429 por los límites por minuto, el runner espera y reintenta; `--pause 2` espacia los casos.

**Dataset** (`evals/dataset.jsonl`): un JSON por línea, con la etiqueta puesta por una persona.

```json
{"id": "b02", "consulta": "quisiera saber porque no recibo mi dinero...", "prioridad": "alta",
 "category": "billing",
 "expected_answer": "Explica que se va a revisar el estado del reembolso y le avisarán...",
 "expected_actions": ["Buscar la solicitud de reembolso", "Verificar su estado con el procesador de pagos", "..."]}
```

Son 36 casos: 8 claros por categoría y 4 ambiguos (`x01`–`x04`, por ejemplo un problema de acceso que menciona una factura). El runner valida el dataset antes de empezar: al menos 30 casos, ids únicos, categorías válidas y todas presentes.

**Qué mide:**

| Columna | Cómo se calcula |
|---|---|
| Category | Accuracy: la `category` del modelo es igual a la etiquetada |
| Answer | Un juez (otro modelo, con `src/llm/prompts/eval_judge_v1.py`) decide si la respuesta es correcta, comparándola con `expected_answer`: responde lo pedido, en el mismo idioma, sin prometer plazos ni montos |
| Actions | El juez decide si las acciones son concretas, pertinentes y cubren lo principal de `expected_actions` |
| Completo | Los tres correctos a la vez |

- **Por categoría** se agrupa por la categoría *etiquetada*: de los tickets que son `billing`, cuántos acertó.
- Si el modelo no devuelve una respuesta válida, el caso cuenta como fallo en las tres columnas.
- Si el que falla es el juez, ese caso queda fuera de Answer y Actions, y el reporte lo avisa.
- Al final lista los fallos con el motivo que dio el juez, y con `--out` guarda todo en JSON para comparar corridas.

```text
             Casos  Category    Answer   Actions  Completo
──────────────────────────────────────────────────────────
billing          9    100.0%     88.9%     77.8%     66.7%
...
Global          36     91.7%     86.1%     80.6%     72.2%

Fallos:
  b03   actions: No incluye la verificación de los datos fiscales...
```

El juez es un modelo, así que también se equivoca y puede variar entre corridas: sirve para comparar versiones de prompt, no como verdad absoluta. Conviene leer los motivos de los fallos.

## Tests

```bash
python3 -m unittest discover -s project/tests -v
```

No llaman a ninguna API: usan proveedores falsos para probar reintentos, fallback, presupuesto,
traducción de errores y configuración.

### Pruebas de resiliencia (429, 5xx, circuit breaker)

`tests/fake_llm_server.py` es un servidor local que imita las APIs de OpenAI y Anthropic. Los SDKs reales
se conectan a él, así que se prueba el camino completo sin API keys ni costo. A cada proveedor se le da un
**guion**: la respuesta de cada request, en orden. Al terminar el guion, responde `ok`.

| Paso | Simula |
|---|---|
| `ok` | Respuesta exitosa, normal o en streaming |
| `429` | Rate limit sin `Retry-After` |
| `429:5` | Rate limit con `Retry-After: 5` |
| `500`, `503`, `529`... | Error del servidor con ese código |
| `timeout` | No responde a tiempo |
| `cut` | Corta la conexión: sin respuesta, o a mitad del stream |
| `badjson` | Responde bien, pero con texto que no es JSON |

Requieren los SDKs instalados. Sin ellos, se saltean (`skipped`).

#### Opción 1: automáticas

```bash
cd project
python3 -m unittest tests.test_resilience_e2e -v
```

Son 24 escenarios y tardan unos 4 segundos:

| Escenario | Qué se comprueba |
|---|---|
| 429 en el primario | Cambia al secundario sin esperar |
| 429 en ambos | Espera el `Retry-After` más corto y vuelve a intentar |
| 429 sin `Retry-After` | Espera con backoff y jitter |
| 429 con espera mayor al máximo | Lanza `RetryAfterTooLongError` sin esperar |
| Proveedor en espera por 429 | No se lo vuelve a llamar en la próxima llamada |
| Un 503 aislado | Reintenta en el mismo proveedor |
| 5xx seguidos | Abre el circuito y pasa al secundario; después no lo llama |
| Circuito semiabierto | Se cierra tras pruebas exitosas o se reabre si una falla |
| Timeout o corte de red | Cuentan para abrir el circuito |
| Todos los circuitos abiertos | Lanza `CircuitOpenError` sin hacer requests |
| Stream con 429 inicial | Cambia de proveedor antes del primer fragmento |
| Stream cortado a mitad | No cambia de proveedor y conserva el texto parcial |
| Template de sistema | Las variables llegan como system y el ticket como mensaje del usuario |
| Respuesta JSON | OpenAI recibe `response_format`; un JSON inválido pasa al siguiente proveedor y se cobra |

#### Opción 2: manual, con la CLI

En una terminal, levantás el servidor con el guion que quieras probar:

```bash
cd project
python3 tests/fake_llm_server.py --port 8765 --anthropic 429:5 --openai 500,500,500
```

En otra, apuntás la CLI al servidor. Las variables de la shell tienen prioridad sobre el `.env`,
y `--env-file /no/existe` evita usar tu configuración real:

```bash
cd project
LLM_PRIMARY_PROVIDER=anthropic LLM_SECONDARY_PROVIDER=openai LLM_SYSTEM_PROMPT_FILE=system_v4.py \
ANTHROPIC_BASE_URL=http://127.0.0.1:8765 ANTHROPIC_API_KEY=test \
OPENAI_BASE_URL=http://127.0.0.1:8765/v1 OPENAI_API_KEY=test \
python3 src/main.py "hola" --var prioridad=alta --env-file /no/existe/.env
```

Los logs muestran cada decisión del cliente, y el servidor imprime cada request que recibe. Con ese guion:

```text
[fake] anthropic 429:5    -> queda en espera, paso al siguiente proveedor
[fake] openai    500      -> reintento 1
[fake] openai    500      -> reintento 2
[fake] openai    500      -> circuito open, paso al siguiente proveedor
                             todos los proveedores con rate limit: espero 4.72s por anthropic
[fake] anthropic ok       -> responde anthropic
```

Guiones útiles para probar:

| Qué probar | Guion |
|---|---|
| Cambio de proveedor por 429 | `--anthropic 429:5` |
| Espera cuando ambos dan 429 | `--anthropic 429:2 --openai 429:4` |
| Error por espera demasiado larga | `--anthropic 429:30 --openai 429:60` |
| Apertura del circuito | `--anthropic 500,500,500` |
| Timeout | `--anthropic timeout --hang 70` (mayor que `ANTHROPIC_TIMEOUT_S`) |
| Stream cortado | `--anthropic cut` y la CLI con `--stream` |

Cada ejecución de la CLI crea un cliente nuevo, así que el estado de los circuitos no pasa de una ejecución
a otra. Para ver un circuito abierto que se salta al proveedor, usá las pruebas automáticas.
