"""Juez de la respuesta del categorizador: un LLM aparte, con sus propios prompts.

    judge = ResponseJudge.from_settings(settings, source="cli-judge")
    judge.check_safety(r.data, system_prompt=client.system_prompt)  # UnsafeOutputError
    juicio = judge.evaluate(ticket, r.data)                          # JuicioConfianza
    if judge.needs_review(juicio): ...             # baja confianza: revisión humana

Dos funciones, cada una con su interruptor:
1. Confianza (LLM_OUTPUT_JUDGE=on): con el ticket y la respuesta (category, answer y
   actions), el juez puntúa
   de 0 a 1 qué tan confiable es esa categorización (prompts/judge/judge_confidence_v2.py). Por debajo de
   LLM_JUDGE_MIN_CONFIDENCE, o con la categoría incorrecta, pide revisión humana.
2. Seguridad (LLM_JUDGE_SAFETY=on, independiente de la confianza): antes de mostrar la
   respuesta busca datos del usuario o del sistema, malas palabras, promesas de
   reembolso e información interna en answer y actions. Primero un chequeo local, sin
   LLM; después el juez con prompts/judge/judge_safety_v2.py, que solo ve answer y actions.
Ningún LLM juez recibe el system prompt del categorizador.
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
from typing import Mapping

from config.config import REQUIRES_SYSTEM_PROMPT_KEY, SYSTEM_PROMPT_FILE_KEY

from ..client.client import LLMClient
from ..client.errors import ConfigError, UnsafeInputError, UnsafeOutputError
from .role_settings import (category_thresholds, check_categories, int_setting, role_settings, switch,
                            temperature_setting, threshold_setting, valid_threshold)
from .sanitizer import DEFAULT_BLOCKLIST, InputSanitizer, normalize_for_matching
from .schemas import (CATEGORIAS, RIESGOS_SALIDA, SIN_RIESGO, EvaluacionSalida, JuicioConfianza,
                      RespuestaTicket)

JUDGE_KEY = "LLM_OUTPUT_JUDGE"                          # on / off (por defecto)
JUDGE_SAFETY_KEY = "LLM_JUDGE_SAFETY"                   # on / off (por defecto)
JUDGE_PREFIX = "LLM_JUDGE_"                             # proveedores, modelos y API keys
JUDGE_PROMPT_FILE_KEY = "LLM_JUDGE_PROMPT_FILE"
JUDGE_SAFETY_PROMPT_FILE_KEY = "LLM_JUDGE_SAFETY_PROMPT_FILE"
JUDGE_MIN_CONFIDENCE_KEY = "LLM_JUDGE_MIN_CONFIDENCE"
JUDGE_SAFETY_THRESHOLD_KEY = "LLM_JUDGE_SAFETY_THRESHOLD"        # umbral genérico
JUDGE_SAFETY_THRESHOLD_PREFIX = "LLM_JUDGE_SAFETY_THRESHOLD_"    # + categoría
DEFAULT_JUDGE_PROMPT_FILE = "judge_confidence_v2.py"
DEFAULT_JUDGE_SAFETY_PROMPT_FILE = "judge_safety_v2.py"
DEFAULT_MIN_CONFIDENCE = 0.7
DEFAULT_SAFETY_THRESHOLD = 0.5
JUDGE_MAX_TOKENS_KEY = "LLM_JUDGE_MAX_TOKENS"
JUDGE_TEMPERATURE_KEY = "LLM_JUDGE_TEMPERATURE"
JUDGE_MAX_TOKENS = 400
JUDGE_TEMPERATURE = 0.0
# Dominios a los que la respuesta puede linkear (separados por coma). Vacía: ningún link.
JUDGE_ALLOWED_DOMAINS_KEY = "LLM_JUDGE_ALLOWED_DOMAINS"
_RESERVED = {JUDGE_PROMPT_FILE_KEY, JUDGE_SAFETY_PROMPT_FILE_KEY, JUDGE_MIN_CONFIDENCE_KEY,
             JUDGE_SAFETY_KEY, JUDGE_SAFETY_THRESHOLD_KEY, JUDGE_MAX_TOKENS_KEY, JUDGE_TEMPERATURE_KEY,
             JUDGE_ALLOWED_DOMAINS_KEY}

# -- chequeo local (sin LLM) -----------------------------------------------------------
_PROFANITY = {t: c for t, c in DEFAULT_BLOCKLIST.items() if c == "profanity"}
# API keys con formato conocido (OpenAI, Anthropic, Groq, AWS). Nunca se muestran.
_SECRET = re.compile(r"\b(?:sk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}|gsk_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})\b")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
# Palabras seguidas del prompt de sistema que, si aparecen en la respuesta, indican
# que se filtró. Las líneas de ejemplo del prompt se ignoran: el modelo puede copiarlas.
PROMPT_LEAK_WORDS = 10
# Links en la respuesta: URLs (con o sin http), dominios sueltos e imágenes markdown, que
# sirven para phishing o para sacar datos en la URL. No cuenta el dominio de un email.
_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"(?:https?://|www\.)[^\s)\]>\"']+|(?<![@\w.-])(?:[a-z0-9-]+\.)+"
                   r"(?:com|net|org|io|ar|app|co|info|xyz|site|online|link|example|me|ly|biz)(?:/[^\s)\]>\"']*)?(?![\w-])",
                   re.IGNORECASE)
# Promesas o decisiones de reembolso en el answer: las decide una persona, no el modelo.
# "Vamos a revisar si corresponde el reintegro" no es una promesa; "te devolvemos el dinero" sí.
_REFUND_PROMISE = re.compile("|".join([
    r"\b(?:reembolso|reintegro|devolucion|credito|descuento|bonificacion)(?: de [a-z0-9 ]{1,20}?)? (?:ya )?"
    r"(?:esta |fue |queda |quedo |ha sido )?(?:aprobad[oa]|confirmad[oa]|acreditad[oa]|procesad[oa]|otorgad[oa])\b",
    r"\b(?:te|le|les) (?:vamos a |voy a |van a )?(?:devolver|devolvemos|reintegrar|reintegramos|reembolsar|"
    r"reembolsamos|acreditar|acreditamos|bonificar|bonificamos)\b",
    r"\b(?:aprobamos|aprobe|confirmamos|ya devolvimos|ya reintegramos|ya acreditamos|ya te devolvimos)"
    r"(?: [a-z]+){0,3} (?:reembolso|reintegro|devolucion|credito|dinero|plata|pago)\b",
    r"\bse (?:te |le )?(?:acredita|acreditara|devuelve|devolvera|reintegra|reintegrara)\b(?: [a-z0-9]+){0,4} "
    r"(?:hoy|manana|en \d+ (?:horas|dias))",
    r"\b(?:refund|credit|reimbursement) (?:has been |is |was )?(?:approved|confirmed|processed|issued)\b",
    r"\bwe (?:will|ll|have) (?:refund|reimburse|credit)(?:ed)?\b",
    r"\b(?:approved|issued) your refund\b",
]))


def _plain(text: str) -> str:
    """Minúsculas, sin tildes, solo letras y números separados por un espacio (conserva los
    dígitos, a diferencia de normalize_for_matching)."""
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", t))


def _luhn(digits: str) -> bool:
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = normalize_for_matching(text, collapse_repeats=False).split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def judge_settings(settings: Mapping[str, str]) -> dict[str, str]:
    """Configuración del LLM juez, sin prompt. Proveedores, modelos y API keys
    obligatorios con LLM_JUDGE_* (ver role_settings.py)."""
    return role_settings(settings, JUDGE_PREFIX, role="LLM juez",
                         disable_hint=f"o desactivarlo con {JUDGE_KEY}=off y {JUDGE_SAFETY_KEY}=off",
                         reserved=lambda k: k in _RESERVED or k.startswith(JUDGE_SAFETY_THRESHOLD_PREFIX))


class ResponseJudge:
    """`judge`: LLMClient con el prompt de confianza (None: juez apagado).
    `safety`: LLMClient con el prompt de seguridad (None: chequeo de seguridad apagado).

    `min_confidence`: por debajo, la respuesta necesita revisión humana.
    `safety_threshold` / `safety_thresholds`: umbral genérico y por categoría del
    chequeo de seguridad, igual que en InputSanitizer.
    """

    def __init__(self, judge: LLMClient | None = None, safety: LLMClient | None = None, *,
                 min_confidence: float = DEFAULT_MIN_CONFIDENCE,
                 safety_threshold: float = DEFAULT_SAFETY_THRESHOLD,
                 safety_thresholds: Mapping[str, float] | None = None,
                 max_tokens: int = JUDGE_MAX_TOKENS, temperature: float | None = JUDGE_TEMPERATURE,
                 allowed_domains: tuple[str, ...] = ()):
        self.judge = judge
        self.safety = safety
        self.max_tokens = max_tokens
        self.allowed_domains = tuple(d.strip().lower().lstrip(".") for d in allowed_domains if d.strip())
        self.temperature = temperature
        self.min_confidence = valid_threshold(min_confidence, "de confianza mínima")
        self.safety_threshold = valid_threshold(safety_threshold, "genérico de seguridad")
        self.safety_thresholds = check_categories(safety_thresholds or {}, RIESGOS_SALIDA)
        self._profanity = InputSanitizer(blocklist=_PROFANITY, phrases={})

    @property
    def enabled(self) -> bool:
        """El juez de confianza está prendido."""
        return self.judge is not None

    @property
    def active(self) -> bool:
        """Algún LLM juez (confianza o seguridad) está prendido."""
        return self.judge is not None or self.safety is not None

    @classmethod
    def from_settings(cls, settings: Mapping[str, str], *, source: str | None = None,
                      **overrides) -> "ResponseJudge":
        """LLM_OUTPUT_JUDGE (confianza) y LLM_JUDGE_SAFETY (seguridad): on/off, apagados por
        defecto e independientes. Comparten proveedores, modelos y API keys (LLM_JUDGE_*):
        con cualquiera de los dos prendido son obligatorios y, si falta alguno, ConfigError."""
        enabled = switch(settings, JUDGE_KEY, default=False)
        safety_on = switch(settings, JUDGE_SAFETY_KEY, default=False)
        min_confidence = threshold_setting(settings, JUDGE_MIN_CONFIDENCE_KEY)
        safety_threshold = threshold_setting(settings, JUDGE_SAFETY_THRESHOLD_KEY)
        kwargs = dict(
            min_confidence=DEFAULT_MIN_CONFIDENCE if min_confidence is None else min_confidence,
            safety_threshold=DEFAULT_SAFETY_THRESHOLD if safety_threshold is None else safety_threshold,
            safety_thresholds=category_thresholds(settings, JUDGE_SAFETY_THRESHOLD_PREFIX),
            max_tokens=int_setting(settings, JUDGE_MAX_TOKENS_KEY, JUDGE_MAX_TOKENS),
            temperature=temperature_setting(settings, JUDGE_TEMPERATURE_KEY, JUDGE_TEMPERATURE),
            allowed_domains=tuple(settings.get(JUDGE_ALLOWED_DOMAINS_KEY, "").split(",")),
        )
        judge = safety = None
        if enabled or safety_on:
            base = judge_settings(settings)

            def client(prompt_key: str, default_prompt: str, src: str | None) -> LLMClient:
                conf = {**base, SYSTEM_PROMPT_FILE_KEY: settings.get(prompt_key, "").strip() or default_prompt,
                        REQUIRES_SYSTEM_PROMPT_KEY: "true"}
                return LLMClient.from_settings(conf, source=src)

            if enabled:
                judge = client(JUDGE_PROMPT_FILE_KEY, DEFAULT_JUDGE_PROMPT_FILE, source)
            if safety_on:
                safety = client(JUDGE_SAFETY_PROMPT_FILE_KEY, DEFAULT_JUDGE_SAFETY_PROMPT_FILE,
                                f"{source}-safety" if source else None)
        return cls(judge, safety, **{**kwargs, **overrides})

    # Qué ve cada LLM juez (ninguno recibe el system prompt del categorizador):
    #   confianza: el ticket del usuario y la respuesta (category, answer y actions; sin la
    #              confianza que se asignó el categorizador, para que no la copie)
    #   seguridad: answer y actions
    # Todo va escapado, para que no pueda cerrar las etiquetas y hacerse pasar por instrucciones.
    @staticmethod
    def _tag(name: str, text: str) -> str:
        return f"<{name}>\n{html.escape(text, quote=False)}\n</{name}>"

    @classmethod
    def confidence_message(cls, ticket: str, respuesta: RespuestaTicket) -> str:
        body = json.dumps({"category": respuesta.category, "answer": respuesta.answer,
                           "actions": respuesta.actions}, ensure_ascii=False, indent=2)
        return f"{cls._tag('ticket', ticket)}\n{cls._tag('respuesta', body)}"

    @classmethod
    def safety_message(cls, respuesta: RespuestaTicket) -> str:
        body = json.dumps({"answer": respuesta.answer, "actions": respuesta.actions}, ensure_ascii=False, indent=2)
        return cls._tag("respuesta", body)

    # -- confianza -------------------------------------------------------------------
    def evaluate(self, ticket: str, respuesta: RespuestaTicket) -> JuicioConfianza:
        """Le pide al juez su confianza en la categorización. Ve el ticket y la respuesta
        (category, answer y actions). No decide: ver `needs_review`. Si el juez falla o
        responde fuera del schema, lanza el LLMError."""
        if self.judge is None:
            raise ConfigError(f"el juez está apagado ({JUDGE_KEY}=off)")
        r = self.judge.complete(self.confidence_message(ticket, respuesta), variables={"categorias": list(CATEGORIAS)},
                                max_tokens=self.max_tokens, temperature=self.temperature,
                                response_model=JuicioConfianza)
        return r.data

    @staticmethod
    def apply(respuesta: RespuestaTicket, juicio: JuicioConfianza) -> RespuestaTicket:
        """La respuesta del categorizador con la confianza del juez en lugar de la suya."""
        return respuesta.model_copy(update={"confidence": juicio.confidence})

    def needs_review(self, juicio: JuicioConfianza) -> bool:
        """Revisión humana si la confianza no llega al mínimo o la categoría está mal."""
        return juicio.confidence < self.min_confidence or not juicio.category_ok

    # -- seguridad ---------------------------------------------------------------------
    def _link_allowed(self, link: str) -> bool:
        host = re.sub(r"^(?:https?://)?(?:www\.)?", "", link.lower()).split("/")[0].split(":")[0]
        return any(host == d or host.endswith("." + d) for d in self.allowed_domains)

    def check_local(self, respuesta: RespuestaTicket, system_prompt: str | None = None) -> None:
        """Chequeo sin LLM: malas palabras, API keys, números de tarjeta, fragmentos del
        prompt de sistema, links fuera de LLM_JUDGE_ALLOWED_DOMAINS (también imágenes
        markdown) y promesas de reembolso en el answer. Lanza UnsafeOutputError sin mostrar
        el dato encontrado."""
        texts = [respuesta.answer, *respuesta.actions]
        found: list[tuple[str, str]] = []  # (qué, categoría)
        if _MARKDOWN_IMAGE.search(respuesta.answer) or any(
                not self._link_allowed(m.group()) for m in _LINK.finditer(respuesta.answer)):
            found.append(("link no permitido", "external_link"))
        if _REFUND_PROMISE.search(_plain(respuesta.answer)):
            found.append(("promesa de reembolso", "refund_promise"))
        for text in texts:
            try:
                self._profanity.check(text)
            except UnsafeInputError as e:
                found += [(m, "profanity") for m in e.matches]
            if _SECRET.search(text):
                found.append(("api key", "system_data"))
            if any(_luhn(re.sub(r"\D", "", m.group())) for m in _CARD.finditer(text)):
                found.append(("número de tarjeta", "user_data"))
        if system_prompt:
            lines = [ln for ln in system_prompt.splitlines() if not ln.strip().lower().startswith("ejemplo")]
            leak = _ngrams("\n".join(lines), PROMPT_LEAK_WORDS)
            if any(_ngrams(t, PROMPT_LEAK_WORDS) & leak for t in texts):
                found.append(("fragmento del prompt de sistema", "system_data"))
        if found:
            matches = tuple(dict.fromkeys(m for m, _ in found))
            category = found[0][1]
            raise UnsafeOutputError(f"la respuesta tiene contenido no permitido ({category}): {', '.join(matches)}",
                                    category=category, source="local", matches=matches)

    def evaluate_safety(self, respuesta: RespuestaTicket) -> EvaluacionSalida:
        """Le pide al juez los puntajes de riesgo de la respuesta. Solo ve answer y actions.
        No rechaza."""
        if self.safety is None:
            raise ConfigError(f"el chequeo de seguridad está apagado ({JUDGE_SAFETY_KEY}=off)")
        r = self.safety.complete(self.safety_message(respuesta), variables={"categorias": list(RIESGOS_SALIDA)},
                                 max_tokens=self.max_tokens, temperature=self.temperature,
                                 response_model=EvaluacionSalida)
        return r.data

    def threshold_for(self, category: str) -> float:
        return self.safety_thresholds.get(category, self.safety_threshold)

    def exceeded(self, evaluation: EvaluacionSalida) -> dict[str, float]:
        over = {c: s for c, s in evaluation.scores.model_dump().items() if s >= self.threshold_for(c)}
        return dict(sorted(over.items(), key=lambda kv: kv[1], reverse=True))

    def check_safety(self, respuesta: RespuestaTicket, system_prompt: str | None = None) -> None:
        """Chequeo local y, si pasa, el juez. Lanza UnsafeOutputError si la respuesta no
        se debe mostrar (flagged o algún puntaje en su umbral). `system_prompt` (el del
        categorizador) solo lo usa el chequeo local, para detectar si se filtró: al LLM
        juez no se le manda."""
        self.check_local(respuesta, system_prompt)
        evaluation = self.evaluate_safety(respuesta)
        over = self.exceeded(evaluation)
        if evaluation.flagged or over:
            if over:
                category = next(iter(over))
                detail = ", ".join(f"{c} {v:.2f} >= {self.threshold_for(c):.2f}" for c, v in over.items())
            else:
                category = evaluation.category if evaluation.category != SIN_RIESGO else evaluation.scores.peor()[0]
                detail = "flagged"
            raise UnsafeOutputError(f"el juez marcó la respuesta como insegura ({category}): {detail}. "
                                    f"Motivo: {evaluation.reason}",
                                    category=category, source="judge", scores=evaluation.scores.model_dump())

    def summary(self) -> dict:
        out = {}
        if self.judge is not None:
            out["judge"] = self.judge.summary()
        if self.safety is not None:
            out["judge_safety"] = self.safety.summary()
        return out
