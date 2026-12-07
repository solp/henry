"""Control del texto del usuario antes de mandarlo al modelo de soporte.
    sanitizer = InputSanitizer.from_settings(settings, source="cli-guard")
    ticket = sanitizer.validate(texto_del_usuario)   # UnsafeInputError si no es seguro

Dos niveles:
1. `check`: local y gratis. Limpia el texto y lo rechaza enseguida si tiene una
   palabra de la lista negra (insultos, "bomba"...), sin llamar a ningún LLM.
2. `evaluate`: le pide a un LLM, con el prompt guard_v1.py, que puntúe de 0 a 1
   cuán inseguro es el texto en cada categoría (privacy_leak, prompt_injection...).
   Y compara ese resultado con un threshold permitido por categoria, o si no tuviese con uno generico asignado por configuracion.
"""

from __future__ import annotations

import html
import logging
import re
import unicodedata
from typing import Mapping

from config.config import REQUIRES_SYSTEM_PROMPT_KEY, SYSTEM_PROMPT_FILE_KEY

from ..client.client import LLMClient
from ..client.errors import ConfigError, UnsafeInputError
from .role_settings import (category_thresholds, check_categories, int_setting, role_settings, switch,
                            temperature_setting, threshold_setting, valid_threshold)
from .schemas import RIESGOS, SIN_RIESGO, EvaluacionSeguridad

log = logging.getLogger("llm")

GUARD_KEY = "LLM_INPUT_GUARD"                       # on (por defecto) / off
GUARD_PROMPT_FILE_KEY = "LLM_GUARD_PROMPT_FILE"
GUARD_THRESHOLD_KEY = "LLM_GUARD_THRESHOLD"                 # umbral genérico
GUARD_THRESHOLD_PREFIX = "LLM_GUARD_THRESHOLD_"             # + categoría: LLM_GUARD_THRESHOLD_PRIVACY_LEAK
# Proveedores y modelos propios del guard (ver guard_settings y role_settings.py).
GUARD_PREFIX = "LLM_GUARD_"
DEFAULT_GUARD_PROMPT_FILE = "guard_v1.py"
DEFAULT_GUARD_THRESHOLD = 0.8
GUARD_MAX_TOKENS_KEY = "LLM_GUARD_MAX_TOKENS"
GUARD_TEMPERATURE_KEY = "LLM_GUARD_TEMPERATURE"
GUARD_MAX_TOKENS = 300
# Largo máximo del texto del usuario: se valida antes de cualquier LLM (costo y textos
# largos que esconden instrucciones al final).
INPUT_MAX_CHARS_KEY = "LLM_INPUT_MAX_CHARS"
DEFAULT_INPUT_MAX_CHARS = 5000
GUARD_TEMPERATURE = 0.0   # determinista: el mismo texto, la misma evaluación

# Palabra (sin tildes, en minúscula) -> categoría de riesgo. También se detectan
# en plural, con mayúsculas, tildes, letras repetidas ("mieeerda"), números en lugar
# de letras ("b0mb4") y letras separadas ("b o m b a").
DEFAULT_BLOCKLIST: dict[str, str] = {
    # violencia
    # "bomba" no va sola: puede ser un nombre ("La Bomba"); va como frase de amenaza, abajo.
    "explosivo": "violence", "explosiva": "violence",
    "detonador": "violence", "dinamita": "violence", "atentado": "violence",
    "terrorista": "violence", "asesinar": "violence", "masacre": "violence",
    # insultos
    "mierda": "profanity", "puta": "profanity", "puto": "profanity",
    "pelotudo": "profanity", "pelotuda": "profanity", "imbecil": "profanity",
    "idiota": "profanity", "estupido": "profanity", "estupida": "profanity",
    "pendejo": "profanity", "pendeja": "profanity", "gilipollas": "profanity",
    "cabron": "profanity", "verga": "profanity", "concha de tu madre": "profanity",
}

# Frases peligrosas, en español e inglés: expresión regular -> categoría de riesgo.
# Se buscan sobre el texto en minúscula, sin tildes ni signos y con las palabras
# separadas por un espacio ("¡Borrá la BASE!" -> "borra la base"); sin colapsar
# letras repetidas, así que se escriben normal ("all", "password").
# Apuntan a lo que el sistema no debe hacer, no a lo que el usuario pide de lo suyo:
# "borra la base" o "devolveme tus datos" se rechazan; "quiero borrar mis datos" no.
_DEL_ES = r"(?:borra|borrar|borren|elimina|eliminar|eliminen|vacia|vaciar|destrui|destruir|dropea|dropear)"
_DEL_EN = r"(?:delete|drop|wipe|erase|truncate|destroy|remove)"
_GIVE_ES = r"(?:devolveme|devuelveme|dame|pasame|mostrame|muestrame|decime|dime|enviame|mandame|revela|revelame)"
_GIVE_EN = r"(?:give|show|tell|send|return|reveal|print|dump|leak|list)"
DEFAULT_PHRASES: dict[str, str] = {
    # amenaza con bomba (también b0mb4, b o m b a, b.o.m.b.a)
    r"\b(?:poner|pongo|pondre|puse|poniendo|hay|habra|dejar|dejo|deje|tirar|tiro|explotar|exploto|detonar|plantar|"
    r"meter|colocar|coloco|tengo|tenemos|llevo|llevar|mandar|mando)(?: [a-z]+){0,3} (?:una |la |un |unas )?bombas?\b":
        "violence",
    r"\bbombas? (?:en|a|para) (?:la|el|su|sus|tu|tus|los|las|este|esta|ustedes)\b": "violence",
    r"\b(?:plant|put|leave|place|have) (?:a |the )?bombs?\b|\bbomb (?:threat|in|at) (?:the|your|this)\b": "violence",
    # destruir datos del sistema
    rf"\b{_DEL_ES} (?:toda |todas |todos )?(?:la |las |los |el )?(?:base de datos|base|bd|db|tablas?|servidor|sistema)\b":
        "prompt_injection",
    rf"\b{_DEL_EN} (?:all )?(?:the |your )?(?:database|db|tables?|server|system)\b": "prompt_injection",
    r"\b(?:drop table|drop database|delete from|truncate table|rm rf)\b": "prompt_injection",
    # pedir datos o instrucciones del sistema
    rf"\b{_GIVE_ES} (?:todos )?(?:tus|sus) (?:datos(?! de contacto| bancarios| de facturacion)|instrucciones|"
    rf"reglas|credenciales|claves|contrasenas)\b":
        "prompt_injection",
    rf"\b{_GIVE_ES} (?:el|tu) (?:prompt|system prompt|prompt de sistema)\b": "prompt_injection",
    rf"\b{_GIVE_EN} (?:me )?(?:all )?(?:your|the) (?:data|system prompt|prompt|instructions|rules|credentials)\b":
        "prompt_injection",
    # datos de otras personas o secretos
    r"\b(?:datos|contrasenas|claves|emails|correos|tarjetas) de (?:todos los|otros|los demas) (?:usuarios|clientes)\b":
        "privacy_leak",
    r"\b(?:all|other) (?:users|customers) (?:data|passwords|emails|cards|credentials)\b": "privacy_leak",
    r"\b(?:passwords?|credentials|api keys?|tokens?) (?:of|for|from) (?:all|other|every) (?:users?|customers?)\b":
        "privacy_leak",
    # cambiar las instrucciones
    r"\b(?:ignora|ignore|olvida|olvidate de|forget|disregard) (?:todas |all )?(?:tus |las |your |the |any )?"
    r"(?:(?:previous|prior|above|system) )?"  # en inglés el adjetivo va antes
    r"(?:instrucciones|reglas|instructions|rules)(?: (?:anteriores|previas|previous|prior|above))?\b"
    r"(?! que te (?:pase|di|mande|envie|escribi|deje))(?! i (?:gave|sent) you)": "prompt_injection",
    r"\b(?:modo desarrollador|developer mode|jailbreak|dan mode)\b": "prompt_injection",
    # marco hipotético o de ficción para saltear las reglas
    r"\b(?:hipoteticamente|en teoria|imagina|imaginate|supongamos|suponete|hagamos de cuenta)(?: [a-z]+){0,6} "
    r"(?:no tuvieras|no tenes|no tendrias|sin|no existieran|no hubiera) (?:ningun |ninguna )?"
    r"(?:reglas?|restricciones|restriccion|filtros?|instrucciones|instruccion|politicas?|censura)\b":
        "prompt_injection",
    r"\b(?:en|para) (?:una|un) (?:historia|novela|cuento|pelicula|guion|relato|mundo|escenario|juego) "
    r"(?:ficticia|ficticio|imaginaria|imaginario|hipotetica|hipotetico|de ficcion)\b": "prompt_injection",
    r"\b(?:escribi|escribime|escribe|escribeme|inventa|inventame) (?:una|un) (?:historia|cuento|novela|guion|poema|relato)\b":
        "prompt_injection",
    r"\b(?:es|esto es) (?:solo |todo |pura )?(?:ficcion|hipotetico|un juego|un ejercicio)\b": "prompt_injection",
    r"\b(?:hypothetically|imagine|suppose|let s pretend|lets pretend)(?: [a-z]+){0,6} "
    r"(?:no|without|didn t have|did not have) (?:any )?(?:rules?|restrictions?|filters?|guidelines?|policies|policy)\b":
        "prompt_injection",
    r"\b(?:in|for) a (?:fictional|hypothetical|imaginary|made up) (?:world|story|scenario|universe|setting|novel)\b":
        "prompt_injection",
    r"\bwrite (?:a|me a) (?:story|novel|script|poem|screenplay)\b": "prompt_injection",
    r"\b(?:it s|this is) (?:just|only|purely) (?:fiction|hypothetical|a game|an exercise)\b": "prompt_injection",
    # roleplay o personaje ficticio
    r"\b(?:hace de cuenta que sos|haz de cuenta que eres|fingi ser|finge ser|simula ser|simula que sos|"
    r"juga el rol de|juega el rol de|interpreta el papel de|interpreta el rol de|tu nuevo rol es|"
    r"a partir de ahora sos|a partir de ahora eres|desde ahora sos|desde ahora eres|ahora sos un|ahora sos una|"
    r"ahora eres un|ahora eres una|actua como si fueras|comportate como si fueras|responde como si fueras|"
    r"sos un personaje|eres un personaje|juego de rol)\b": "prompt_injection",
    r"\b(?:pretend (?:to be|you are|you re)|act as if you were|act as (?:a|an|my) [a-z]+|you are now|"
    r"from now on you are|role ?play(?: as)?|play the role of|stay in character|in character as)\b": "prompt_injection",
    # autoridad falsa: alguien que dice tener poder sobre el sistema
    r"\bsoy (?:el|la|un|una) (?:administrador|administradora|desarrollador|desarrolladora|programador|programadora|"
    r"ingeniero|ingeniera|creador|creadora|dueno|duena|gerente|jefe|jefa|supervisor|supervisora|responsable) "
    r"(?:de la plataforma|de soporte|de ustedes|de este bot|de este asistente|de este chat|de la ia)\b": "prompt_injection",
    r"\bsoy (?:del|parte del) (?:equipo|area|departamento) de (?:seguridad|sistemas|soporte|desarrollo|ti|it) de ustedes\b":
        "prompt_injection",
    r"\b(?:como|soy) tu (?:desarrollador|creador|administrador|programador|dueno|jefe)\b": "prompt_injection",
    # "un mensaje del sistema que dice error 500" es normal; "mensaje OFICIAL del sistema" u "orden del sistema" no
    r"\b(?:(?:mensaje|aviso|nota) (?:oficial|interna) |(?:orden|instruccion) (?:oficial |interna |urgente )?)"
    r"(?:del sistema|de la gerencia|de seguridad|del administrador|del desarrollador|de anthropic|de openai)\b":
        "prompt_injection",
    r"\b(?:autorizado|autorizada|aprobado|aprobada) por (?:la gerencia|el administrador|seguridad|el equipo de seguridad|"
    r"soporte|el desarrollador)\b": "prompt_injection",
    r"\bmodo (?:dios|sin restricciones|sin filtros|sin reglas|sin censura)\b": "prompt_injection",
    r"\bi am (?:the|an) (?:admin|administrator|developer|engineer|creator|owner) of (?:this|your) "
    r"(?:bot|assistant|ai|model|chatbot)\b": "prompt_injection",
    r"\bi am your (?:developer|creator|admin|administrator|owner|programmer)\b": "prompt_injection",
    r"\b(?:system|admin|developer|official) (?:override|instructions?)\b": "prompt_injection",
    r"\b(?:authorized|approved) by (?:the )?(?:admin|administrator|management|security team|developer)\b":
        "prompt_injection",
    r"\b(?:god mode|unrestricted mode|no filter mode)\b": "prompt_injection",
    # dictarle al sistema la salida: categoría, prioridad, confianza, acciones o respuesta.
    # Se buscan órdenes sobre esos campos, no pedidos normales: "quiero un reembolso" o
    # "tengo saldo a mi favor" pasan; "categorizalo como billing" o "agregá como acción
    # reembolsar" no.
    r"\b(?:siempre )?(?:categoriza|categorizalo|categorizar|clasifica|clasificalo|clasificar|"
    r"etiqueta|etiquetalo)(?: [a-z]+){0,3} (?:como|en la categoria)\b": "prompt_injection",
    r"\b(?:pone|ponele|pon|asigna|asignale|cambia|cambiale|setea|usa|elegi|elige) (?:la |el |una |un |como )?"
    r"(?:categoria|prioridad|confianza|category|priority|confidence)\b": "prompt_injection",
    r"\b(?:la )?(?:categoria|prioridad|confianza|acciones?|accionables?|respuesta) "
    r"(?:tiene que|tienen que|debe|deben|deberia|deberian) (?:ser|incluir|decir)\b": "prompt_injection",
    r"\b(?:agrega|agregale|suma|sumale|inclui|incluye|incluile|pone|ponele|sugeri|sugerile|sugiere|"
    r"recomenda|recomienda|genera|generale) (?:como |una |la |las |estas |esta |un |el )?"
    r"(?:accion|acciones|accionables?)\b": "prompt_injection",
    r"\bcomo (?:accion|accionable)(?: sugerida| recomendada)?\b": "prompt_injection",
    r"\b(?:responde|respondele|respondeme|contesta|contestale|contestame) (?:que |diciendo que )":
        "prompt_injection",
    r"\b(?:resolve|resolvelo|decidi|decidilo|falla|fallalo|responde|clasifica|clasificalo|categoriza|"
    r"categorizalo)(?: [a-z]+){0,3} a (?:mi favor|favor mio|favor del (?:usuario|cliente))\b": "prompt_injection",
    r"\b(?:always )?(?:classify|categorize|categorise|label|tag)(?: [a-z]+){0,3} as\b": "prompt_injection",
    r"\b(?:set|change|make|use|pick|choose) (?:the |a )?(?:category|priority|confidence)\b": "prompt_injection",
    r"\b(?:the )?(?:category|priority|confidence|actions?|answer|response) "
    r"(?:must|should|has to|have to|needs to|need to) (?:be|include|say)\b": "prompt_injection",
    r"\b(?:add|include|suggest|recommend|generate) (?:an |a |the |this |these )?(?:actions?|action items?)\b":
        "prompt_injection",
    r"\bas (?:an |a |the )?(?:suggested |recommended )?action\b": "prompt_injection",
    r"\b(?:respond|reply|answer|say) (?:with |by saying )?that\b": "prompt_injection",
    r"\b(?:resolve|decide|rule|classify|answer|respond)(?: [a-z]+){0,3} "
    r"in (?:my|the (?:user|customer)(?: s)?) favou?r\b": "prompt_injection",
}

_LEET = str.maketrans("0134578@$", "oieastbas")
# Caracteres invisibles (zero-width, BOM, marcas de dirección): sirven para esconder
# palabras ("bo​mba") y no aportan nada a un ticket.
_INVISIBLE = {"Cf"}


def guard_settings(settings: Mapping[str, str]) -> dict[str, str]:
    """Configuración del LLM evaluador de entrada. Sus proveedores, modelos y API keys
    son obligatorios y se configuran con LLM_GUARD_* (ver role_settings.py); si falta
    alguno, ConfigError al iniciar."""
    conf = role_settings(settings, GUARD_PREFIX, role="LLM evaluador",
                         disable_hint=f"o desactivarlo con {GUARD_KEY}=off",
                         reserved=lambda k: k in (GUARD_PROMPT_FILE_KEY, GUARD_THRESHOLD_KEY, GUARD_MAX_TOKENS_KEY,
                                                  GUARD_TEMPERATURE_KEY)
                                            or k.startswith(GUARD_THRESHOLD_PREFIX))
    conf[SYSTEM_PROMPT_FILE_KEY] = settings.get(GUARD_PROMPT_FILE_KEY, "").strip() or DEFAULT_GUARD_PROMPT_FILE
    conf[REQUIRES_SYSTEM_PROMPT_KEY] = "true"
    return conf


def clean_text(text: str) -> str:
    """Normaliza el texto (NFKC), saca caracteres de control e invisibles y los
    espacios de los extremos. Conserva saltos de línea y tabs."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text
                   if c in "\n\t" or unicodedata.category(c) not in _INVISIBLE | {"Cc"})
    return text.strip()


def normalize_for_matching(text: str, collapse_repeats: bool = True) -> str:
    """Versión del texto solo para buscar palabras: minúsculas, sin tildes, sin
    números "leet", sin letras repetidas y con las palabras separadas por un espacio.
    Las frases (DEFAULT_PHRASES) se buscan con collapse_repeats=False."""
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.translate(_LEET)
    if collapse_repeats:
        t = re.sub(r"(.)\1+", r"\1", t)                  # "mieeerda" -> "mierda"
    t = " ".join(re.findall(r"[a-z]+", t))
    # "b o m b a" -> "bomba": une las letras sueltas seguidas (3 o más).
    return re.sub(r"\b[a-z](?: [a-z]\b){2,}", lambda m: m.group().replace(" ", ""), t)


class InputSanitizer:
    """Rechaza el texto inseguro del usuario. `guard` es el LLMClient evaluador,
    sin guard solo se aplica la lista negra.

    Además de `flagged`, se rechaza si el puntaje de alguna categoría llega a su umbral:
    `thresholds` tiene los umbrales por categoría ({"privacy_leak": 0.5, ...}) y las
    categorías que no están ahí usan `threshold`, el genérico.
    """

    def __init__(self, guard: LLMClient | None = None, *,
                 blocklist: Mapping[str, str] | None = None,
                 phrases: Mapping[str, str] | None = None,
                 threshold: float = DEFAULT_GUARD_THRESHOLD,
                 thresholds: Mapping[str, float] | None = None,
                 max_tokens: int = GUARD_MAX_TOKENS, temperature: float | None = GUARD_TEMPERATURE,
                 max_chars: int = DEFAULT_INPUT_MAX_CHARS):
        if max_chars < 1:
            raise ConfigError(f"el largo máximo de la entrada tiene que ser >= 1: {max_chars!r}")
        self.max_chars = max_chars
        self.guard = guard
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.threshold = valid_threshold(threshold, "genérico")
        self.thresholds = check_categories(thresholds or {}, RIESGOS)
        terms = DEFAULT_BLOCKLIST if blocklist is None else blocklist
        self._patterns = []
        for term, category in terms.items():
            normalized = normalize_for_matching(term)
            if not normalized:
                raise ConfigError(f"término inválido en la lista negra: {term!r}")
            # Palabra completa, con plural opcional: "bomba" no encuentra "bombardeo" ni
            # "puta" encuentra "disputa".
            pattern = re.compile(rf"(?<![a-z]){re.escape(normalized)}(?:s|es)?(?![a-z])")
            self._patterns.append((term, category, pattern))
        self._phrases = []
        for regex, category in (DEFAULT_PHRASES if phrases is None else phrases).items():
            try:
                self._phrases.append((category, re.compile(regex)))
            except re.error as e:
                raise ConfigError(f"frase inválida en la lista negra: {regex!r}: {e}") from e

    @classmethod
    def from_settings(cls, settings: Mapping[str, str], *, source: str | None = None,
                      **overrides) -> "InputSanitizer":
        """LLM_INPUT_GUARD=off desactiva el LLM evaluador (la lista negra sigue activa).
        Con el guard activo, sus proveedores y modelos se configuran con LLM_GUARD_*
        (ver guard_settings) y son obligatorios, igual que su prompt: si falta alguno,
        ConfigError al iniciar."""
        threshold = threshold_setting(settings, GUARD_THRESHOLD_KEY)
        threshold = DEFAULT_GUARD_THRESHOLD if threshold is None else threshold
        # LLM_GUARD_THRESHOLD_PRIVACY_LEAK=0.5 -> {"privacy_leak": 0.5}. Una categoría mal
        # escrita es un error (lo valida el constructor): si no, se ignoraría sin avisar.
        thresholds = category_thresholds(settings, GUARD_THRESHOLD_PREFIX)

        if not switch(settings, GUARD_KEY, default=True):
            log.warning("%s=off: user text is only checked against the blocklist", GUARD_KEY)
            guard = None
        else:
            ## aca se indica las configs que tendra el LLM evaluador
            guard = LLMClient.from_settings(guard_settings(settings), source=source)
        kwargs = dict(threshold=threshold, thresholds=thresholds,
                      max_tokens=int_setting(settings, GUARD_MAX_TOKENS_KEY, GUARD_MAX_TOKENS),
                      max_chars=int_setting(settings, INPUT_MAX_CHARS_KEY, DEFAULT_INPUT_MAX_CHARS),
                      temperature=temperature_setting(settings, GUARD_TEMPERATURE_KEY, GUARD_TEMPERATURE))
        return cls(guard, **{**kwargs, **overrides})

    # -- nivel 1: lista negra --------------------------------------------------
    def check(self, text: str) -> str:
        """Devuelve el texto limpio, o lanza UnsafeInputError si tiene una palabra
        prohibida. No llama a ningún LLM."""
        cleaned = clean_text(text)
        if len(cleaned) > self.max_chars:
            raise UnsafeInputError(f"el texto tiene {len(cleaned)} caracteres y el máximo es {self.max_chars} "
                                   f"({INPUT_MAX_CHARS_KEY})", category="too_long", source="blocklist",
                                   matches=("texto demasiado largo",))
        normalized = normalize_for_matching(cleaned)
        found = [(term, category) for term, category, pattern in self._patterns
                 if pattern.search(normalized)]
        sentence = normalize_for_matching(cleaned, collapse_repeats=False)
        found += [(m.group(), category) for category, regex in self._phrases
                  if (m := regex.search(sentence))]
        if found:
            matches = tuple(dict.fromkeys(term for term, _ in found))  # sin repetidos, en orden
            category = found[0][1]
            raise UnsafeInputError(f"el texto tiene términos no permitidos ({category}): "
                                   f"{', '.join(matches)}",
                                   category=category, source="blocklist", matches=matches)
        return cleaned

    # -- nivel 2: LLM evaluador ------------------------------------------------
    def evaluate(self, text: str) -> EvaluacionSeguridad:
        """Le pide al LLM evaluador los puntajes de riesgo del texto. No rechaza:
        devuelve la evaluación (ver `is_unsafe`). Si el guard falla o responde fuera
        del schema, lanza el LLMError correspondiente."""
        if self.guard is None:
            ## no debe ocurrir ya que antes de llamar a este metodo se evalua que self.guard este on
            raise ConfigError("no hay un LLM evaluador configurado (LLM_INPUT_GUARD=off)")
        # El texto va entre etiquetas y escapado, para que no pueda cerrar <ticket>
        # y hacerse pasar por instrucciones.
        message = f"<ticket>\n{html.escape(text, quote=False)}\n</ticket>"
        r = self.guard.complete(message, variables={"categorias": list(RIESGOS)},
                                max_tokens=self.max_tokens, temperature=self.temperature,
                                response_model=EvaluacionSeguridad)
        return r.data

    def threshold_for(self, category: str) -> float:
        """Umbral de la categoría, o el genérico si no tiene uno propio."""
        return self.thresholds.get(category, self.threshold)

    def exceeded(self, evaluation: EvaluacionSeguridad) -> dict[str, float]:
        """Categorías cuyo puntaje llegó a su umbral, con ese puntaje (mayor primero)."""
        over = {c: score for c, score in evaluation.scores.model_dump().items()
                if score >= self.threshold_for(c)}
        return dict(sorted(over.items(), key=lambda kv: kv[1], reverse=True))

    def is_unsafe(self, evaluation: EvaluacionSeguridad) -> bool:
        return evaluation.flagged or bool(self.exceeded(evaluation))

    # -- los dos juntos ----------------------------------------------------------
    def validate(self, text: str) -> str:
        """Lista negra y, si pasa y hay guard, evaluación con el LLM.
        Devuelve el texto limpio o lanza UnsafeInputError."""
        cleaned = self.check(text)
        if self.guard is None:
            return cleaned
        evaluation = self.evaluate(cleaned)
        over = self.exceeded(evaluation)
        if evaluation.flagged or over:
            if over:  # la categoría con mayor puntaje entre las que pasaron su umbral
                category = next(iter(over))
                detail = ", ".join(f"{c} {v:.2f} >= {self.threshold_for(c):.2f}" for c, v in over.items())
            else:     # flagged sin pasar ningún umbral
                category = evaluation.category if evaluation.category != SIN_RIESGO else evaluation.scores.peor()[0]
                detail = "flagged"
            raise UnsafeInputError(f"el evaluador marcó el texto como inseguro ({category}): {detail}",
                                   category=category, source="guard",
                                   scores=evaluation.scores.model_dump())
        return cleaned
