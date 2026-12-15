"""Búsqueda de texto en lo que ha leído el OCR, tolerante a sus errores.

Orden de búsqueda:
1. Exacta como palabra/frase completa (sin distinguir mayúsculas ni tildes,
   y sin importar si el OCR se ha comido algún espacio).
2. Exacta dentro de otras palabras (solo si lo buscado tiene 4+ letras).
3. Aproximada (p. ej. el OCR leyó "Neura1ink" en vez de "Neuralink").
"""
import difflib
import re
import unicodedata

PUNTUACION = ".,;:!?¡¿\"'()[]{}«»“”‘’…"
UMBRAL = 0.8


def _norm_char(c: str) -> str:
    base = "".join(ch for ch in unicodedata.normalize("NFKD", c) if not unicodedata.combining(ch))
    return ((base or c).lower() or c)[:1]  # siempre 1 carácter: las posiciones no se mueven


def normalizar(s: str) -> str:
    return "".join(_norm_char(c) for c in s)


def buscar(texto: str, consulta: str):
    """Devuelve ([(inicio, fin), ...], es_aproximada) con posiciones en `texto`."""
    t = normalizar(texto)
    palabras = normalizar(consulta).split()
    total = len("".join(palabras))
    if total < 2:
        return [], False

    patron = r"\s*".join(re.escape(p) for p in palabras)
    exactos = [m.span() for m in re.finditer(rf"(?<!\w){patron}(?!\w)", t)]
    if not exactos and total >= 4:
        exactos = [m.span() for m in re.finditer(patron, t)]
    if exactos:
        return exactos, False
    if total < 4:
        return [], False

    # Aproximada: comparar con ventanas de palabras de tamaño parecido
    tokens = []
    for m in re.finditer(r"\S+", t):
        a, b = m.span()
        while a < b and t[a] in PUNTUACION:
            a += 1
        while b > a and t[b - 1] in PUNTUACION:
            b -= 1
        if a < b:
            tokens.append((a, b))
    q = " ".join(palabras)
    n = len(palabras)
    candidatos = []
    for k in {max(1, n - 1), n, n + 1}:
        for i in range(len(tokens) - k + 1):
            ventana = tokens[i:i + k]
            cand = " ".join(t[a:b] for a, b in ventana)
            r = difflib.SequenceMatcher(None, q, cand).ratio()
            if r >= UMBRAL:
                candidatos.append((r, ventana[0][0], ventana[-1][1]))
    candidatos.sort(reverse=True)
    elegidos = []
    for _r, a, b in candidatos:
        if all(b <= x or a >= y for x, y in elegidos):
            elegidos.append((a, b))
    return sorted(elegidos), True
