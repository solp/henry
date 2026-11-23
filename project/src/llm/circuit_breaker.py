"""Circuit breaker por proveedor, para 5xx, timeouts y errores de red.

    CERRADO     -> funciona normal; cuenta los fallos seguidos.
    ABIERTO     -> no se llama al proveedor durante `open_s` segundos.
    SEMIABIERTO -> deja pasar llamadas de prueba:
                   si `half_open_successes` salen bien, se cierra;
                   si una falla, se vuelve a abrir.

Tras `max_opens` aperturas seguidas queda abierto hasta llamar a `reset()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .errors import ConfigError

CIRCUIT_CLOSED = "closed"
CIRCUIT_OPEN = "open"
CIRCUIT_HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    failure_threshold: int = 3      # fallos seguidos para abrir
    open_s: float = 30.0            # tiempo abierto antes de probar de nuevo
    half_open_successes: int = 2    # pruebas exitosas para volver a cerrar
    max_opens: int = 5              # aperturas seguidas antes de dejar de probar
    state: str = field(default=CIRCUIT_CLOSED, init=False)
    failures: int = field(default=0, init=False)
    successes: int = field(default=0, init=False)
    opens: int = field(default=0, init=False)
    opened_at: float | None = field(default=None, init=False)

    def __post_init__(self):
        if min(self.failure_threshold, self.half_open_successes, self.max_opens) < 1:
            raise ConfigError("los valores del circuit breaker deben ser al menos 1")
        if self.open_s < 0:
            raise ConfigError("el tiempo abierto del circuit breaker no puede ser negativo")

    @property
    def exhausted(self) -> bool:
        """Abierto y sin más pruebas disponibles."""
        return self.state == CIRCUIT_OPEN and self.opens >= self.max_opens

    def allow(self, now: float) -> bool:
        """Indica si se puede llamar al proveedor. Pasa a semiabierto si ya venció la espera."""
        if self.state == CIRCUIT_OPEN and not self.exhausted and now - self.opened_at >= self.open_s:
            self.state = CIRCUIT_HALF_OPEN
            self.successes = 0
        return self.state != CIRCUIT_OPEN

    def circuit_retry_after(self, now: float) -> float | None:
        """Segundos hasta la próxima prueba; None si ya no habrá más pruebas."""
        if self.exhausted:
            return None
        return max(self.opened_at + self.open_s - now, 0.0)

    def record_success(self) -> None:
        if self.state == CIRCUIT_HALF_OPEN:
            self.successes += 1
            if self.successes >= self.half_open_successes:
                self.reset()
        else:
            self.failures = 0

    def record_failure(self, now: float) -> None:
        if self.state == CIRCUIT_HALF_OPEN:
            self._open(now)
        elif self.state == CIRCUIT_CLOSED:
            self.failures += 1
            if self.failures >= self.failure_threshold:
                self._open(now)

    def reset(self) -> None:
        self.state = CIRCUIT_CLOSED
        self.failures = self.successes = self.opens = 0
        self.opened_at = None

    def _open(self, now: float) -> None:
        self.state = CIRCUIT_OPEN
        self.opened_at = now
        self.opens += 1
        self.failures = self.successes = 0
