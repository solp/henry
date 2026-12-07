"""Límite de requests del propio cliente (token bucket), para que nadie pueda usarlo
sin control: si mañana el cliente queda detrás de un endpoint, y  se bulnera su login, una ráfaga de llamadas
no se traduce en una ráfaga de requests pagos a los proveedores.

Es distinto del 429 de un proveedor: este límite lo pone el cliente, antes de llamar.

    - `per_minute`: requests sostenidos por minuto (se recarga de a poco).
    - `burst`: capacidad máxima.
    - `max_wait_s`: si el próximo lugar se libera dentro de este tiempo, espera;
      si no, rechaza con RequestRateLimitedError. 0 = rechaza sin esperar.

- Es un token bucket: permite una ráfaga de requests seguidos y después un ritmo sostenido por minuto.
- Cuenta requests, no intentos: cada complete() o stream() ocupa un lugar, aunque después tenga reintentos o fallback.
- Si no hay lugar, lanza RequestRateLimitedError con retry_after_s (los segundos que faltan para que haya lugar). No llama a ningún proveedor ni genera costo.
- Es distinto del 429 de un proveedor: no es un RateLimitError, así que no pone a ningún proveedor en espera.
- Queda en src/llm/metrics/result.jsonl como un request con error y 0 intentos.
- Funciona con varios threads a la vez: está protegido con un lock, y hay un test que lo verifica.

TODO(redis): el balde vive en memoria, por proceso. Con varios procesos o servidores,
cada uno tiene su propio límite; para un límite global hay que guardarlo en Redis.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

from .errors import ConfigError, RequestRateLimitedError


class RequestRateLimiter:
    def __init__(self, per_minute: float, burst: int, max_wait_s: float = 0.0,
                 clock: Callable[[], float] = time.monotonic):
        if per_minute <= 0 or burst < 1 or max_wait_s < 0:
            raise ConfigError("rate limit inválido: per_minute > 0, burst >= 1 y max_wait_s >= 0")
        self.per_minute = per_minute
        self.burst = burst
        self.max_wait_s = max_wait_s
        self._rate = per_minute / 60.0  # lugares por segundo
        self._clock = clock
        self._tokens = float(burst)
        self._updated = clock()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Reserva un lugar. Devuelve cuántos segundos hay que esperar antes de hacer el
        request (0 si hay lugar ya). Lanza RequestRateLimitedError si habría que esperar
        más que `max_wait_s`."""
        with self._lock:
            now = self._clock()
            self._tokens = min(self.burst, self._tokens + (now - self._updated) * self._rate) ## cuantos token se generaron desde el ultimo consumo, como limite max burst
            self._updated = now
            wait = 0.0 if self._tokens >= 1 else (1 - self._tokens) / self._rate ## cuanto deberia esperar hasta que se cargue
            if wait > self.max_wait_s:
                raise RequestRateLimitedError(
                    f"límite del cliente: {self.per_minute:g} requests/min (ráfaga de {self.burst}); "
                    f"hay lugar en {wait:.1f}s", retry_after_s=wait)
            self._tokens -= 1  # puede quedar negativo: los que esperan hacen fila, se resta por cada consumo
            return wait

    def __repr__(self) -> str:
        return (f"RequestRateLimiter(per_minute={self.per_minute:g}, burst={self.burst}, "
                f"max_wait_s={self.max_wait_s:g})")
