"""Detectores de datos sensibles.

Cada detector es (nombre, regex, grupo, validador, activo_por_defecto).
`grupo` indica qué parte del match se censura (0 = todo el match).
`validador` es una función opcional que recibe el texto del grupo y devuelve
True si de verdad es un dato sensible (para reducir falsos positivos).
"""
import re
from pathlib import Path


def _luhn(texto: str) -> bool:
    digitos = [int(c) for c in texto if c.isdigit()]
    if not 13 <= len(digitos) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digitos)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _ipv6(texto: str) -> bool:
    return texto.count(":") >= 3 or ("::" in texto and len(texto) >= 6)


def _secreto_largo(texto: str) -> bool:
    # Cadena larga que mezcla letras y números: típico de tokens/claves/hashes.
    return any(c.isdigit() for c in texto) and any(c.isalpha() for c in texto)


I = re.IGNORECASE
CLAVES = r"contrase[ñn]a|password|passwd|pass|pwd|clave|pin|token|secret|secreto|api[_\s-]?key|apikey|auth|bearer"

DETECTORES = [
    ("Email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), 0, None, True),
    ("IP", re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d])"), 0, None, True),
    ("IPv6", re.compile(r"(?<![\w:])(?:[0-9a-f]{0,4}:){2,7}[0-9a-f]{1,4}(?![\w:])", I), 0, _ipv6, True),
    ("MAC", re.compile(r"\b(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b", I), 0, None, True),
    ("DNI", re.compile(r"(?<![\w])\d{8}[\s-]?[A-Z](?![\w])", I), 0, None, True),
    ("NIE", re.compile(r"(?<![\w])[XYZ][\s-]?\d{7}[\s-]?[A-Z](?![\w])", I), 0, None, True),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:[\s-]?[A-Z0-9]{4}){3,7}(?:[\s-]?[A-Z0-9]{1,4})?\b"), 0, None, True),
    ("Tarjeta", re.compile(r"(?<!\d)(?:\d[\s-]?){12,18}\d(?!\d)"), 0, _luhn, True),
    ("Teléfono", re.compile(r"(?<![\w+])(?:(?:\+|00)34[\s.-]?)?[6789](?:[\s.-]?\d){8}(?!\d)"), 0, None, True),
    ("Teléfono", re.compile(r"(?:\+|00)\d{1,3}(?:[\s.-]?\d){6,12}(?!\d)"), 0, None, True),
    ("Contraseña/token", re.compile(rf"\b(?:{CLAVES})\b\s*[:=]\s*(\S+)", I), 1, None, True),
    ("Usuario", re.compile(r"\b(?:usuario|user(?:name)?|login|cuenta)\b\s*[:=]\s*(\S+)", I), 1, None, True),
    ("Clave API", re.compile(r"\b(?:sk-[\w-]{16,}|ghp_\w{20,}|github_pat_\w{20,}|gh[ousr]_\w{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[\w-]{10,}|AIza[\w-]{30,}|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{5,})"), 0, None, True),
    ("Token largo", re.compile(r"(?<![\w/.])[A-Za-z0-9+/_-]{32,}={0,2}"), 0, _secreto_largo, True),
    ("Parámetro URL", re.compile(r"[?&](?:token|key|code|session|sid|auth|access_token|password|pass)=([^&\s]+)", I), 1, None, True),
    ("Ruta de usuario", re.compile(r"(?:[A-Z]:[\\/]+(?:Users|Usuarios)[\\/]+|/home/|/Users/)([^\\/\s]+)", I), 1, None, True),
    ("Coordenadas", re.compile(r"-?\d{1,2}\.\d{4,}\s*,\s*-?\d{1,3}\.\d{4,}"), 0, None, True),
    ("Dirección", re.compile(r"\b(?:calle|c/|avda\.?|avenida|plaza|pza\.?|paseo|camino|carretera|ctra\.?|ronda|travesía)\s+[^,\n]{2,40}?(?:,?\s*(?:n[ºo°]?\.?\s*)?\d{1,4})", I), 0, None, True),
    ("Código postal", re.compile(r"\b(?:CP|C\.P\.)\s*:?\s*(\d{5})\b", I), 1, None, True),
    ("Matrícula", re.compile(r"\b\d{4}[\s-]?[BCDFGHJKLMNPRSTVWXYZ]{3}\b"), 0, None, True),
    ("@usuario", re.compile(r"(?<![\w@])@\w{2,30}"), 0, None, False),
]


def cargar_palabras_propias(ruta: Path):
    """Lee palabras_propias.txt: una palabra o frase por línea, # = comentario."""
    if not ruta.exists():
        return []
    patrones = []
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if linea and not linea.startswith("#"):
            patrones.append(("Personalizado", re.compile(rf"(?<!\w){re.escape(linea)}(?!\w)", I), 0, None, True))
    return patrones


def buscar(texto: str, detectores, desactivados=()):
    """Devuelve lista de (nombre, inicio, fin, fragmento) sin solapes duplicados."""
    hallazgos = []
    for nombre, rx, grupo, validador, activo in detectores:
        if not activo or nombre in desactivados:
            continue
        for m in rx.finditer(texto):
            ini, fin = m.span(grupo)
            if ini == fin:
                continue
            frag = texto[ini:fin]
            if validador and not validador(frag):
                continue
            hallazgos.append((nombre, ini, fin, frag))
    # Quitar hallazgos contenidos dentro de otro mayor
    hallazgos.sort(key=lambda h: (h[1], -(h[2] - h[1])))
    resultado = []
    for h in hallazgos:
        if any(o[1] <= h[1] and h[2] <= o[2] for o in resultado):
            continue
        resultado.append(h)
    return resultado
