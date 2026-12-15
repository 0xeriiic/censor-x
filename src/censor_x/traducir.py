"""Traducción local de capturas: NLLB-200 de Meta (mejor calidad) o Argos Translate (ligero).

- Los modelos se descargan una sola vez; después todo funciona sin internet.
- La imagen nunca sale del PC, y los datos censurados ni siquiera llegan al traductor:
  se sustituyen por marcadores (X1X, X2X...) antes de traducir.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import rutas

IDIOMAS = {
    "es": "Español", "en": "Inglés", "fr": "Francés", "de": "Alemán", "it": "Italiano",
    "pt": "Portugués", "pb": "Portugués (Brasil)", "ca": "Catalán", "gl": "Gallego", "eu": "Euskera",
    "nl": "Neerlandés", "pl": "Polaco", "ru": "Ruso", "uk": "Ucraniano", "ja": "Japonés",
    "zh": "Chino simplificado", "zt": "Chino tradicional", "ko": "Coreano", "ar": "Árabe",
    "he": "Hebreo", "tr": "Turco", "sv": "Sueco", "da": "Danés", "nb": "Noruego", "fi": "Finés",
    "el": "Griego", "cs": "Checo", "ro": "Rumano", "hu": "Húngaro", "hi": "Hindi",
    "id": "Indonesio", "vi": "Vietnamita", "th": "Tailandés", "fa": "Persa", "bg": "Búlgaro",
    "sk": "Eslovaco", "sl": "Esloveno", "lt": "Lituano", "lv": "Letón", "et": "Estonio",
    "sq": "Albanés", "az": "Azerí", "bn": "Bengalí", "eo": "Esperanto", "ga": "Irlandés",
    "ky": "Kirguís", "ms": "Malayo", "sw": "Suajili", "tl": "Tagalo", "ur": "Urdu",
}
RTL = {"ar", "he", "fa", "ur"}
SIN_ESPACIOS = {"ja", "zh", "zt", "th"}
FUENTES = {"zh": "msyh.ttc", "zt": "msjh.ttc", "ja": "YuGothM.ttc", "ko": "malgun.ttf",
           "hi": "Nirmala.ttc", "bn": "Nirmala.ttc", "th": "leelawui.ttf"}
MARCA = re.compile(r"x(\d+)x", re.IGNORECASE)
# No se traducen: @usuarios y #hashtags (los emails ya se han tapado antes, así que una @
# pegada a otra palabra es un @usuario), enlaces, rutas de archivos y nombres de archivo.
PROTEGIDO = re.compile(
    r"[@#]\w+|https?://\S+|www\.\S+"
    r"|[A-Za-z]:\\[^\s\"'<>|,;?]*"                       # C:\Users\...\carpeta
    r"|\\(?:[\w.$-]+\\)+[\w.$-]*"                          # \AppData\Local\OB\ (trozo de ruta)
    r"|(?<![\w/])~?/(?:[\w.-]+/)+[\w.-]*"                  # /home/usuario/...
    r"|\b[\w-]+\.(?:exe|dll|msi|bat|cmd|ps1|sh|py|js|ts|json|ya?ml|toml|ini|cfg|log|txt|md|csv"
    r"|html?|css|png|jpe?g|gif|webp|svg|pdf|docx?|xlsx?|zip|rar|7z)\b", re.IGNORECASE)
BLOQUE_NEGRO = "█"


MOTORES = {"nllb": "NLLB (mejor calidad)", "argos": "Argos (rápido y ligero)"}


def motores_disponibles():
    """NLLB siempre; Argos solo si está instalado el extra: uv tool install "censor-x-app[argos]"."""
    import importlib.util
    if importlib.util.find_spec("argostranslate") is None:
        return {"nllb": MOTORES["nllb"]}
    return dict(MOTORES)

# Códigos de idioma de NLLB-200
NLLB_CODIGOS = {
    "es": "spa_Latn", "en": "eng_Latn", "fr": "fra_Latn", "de": "deu_Latn", "it": "ita_Latn",
    "pt": "por_Latn", "pb": "por_Latn", "ca": "cat_Latn", "gl": "glg_Latn", "eu": "eus_Latn",
    "nl": "nld_Latn", "pl": "pol_Latn", "ru": "rus_Cyrl", "uk": "ukr_Cyrl", "ja": "jpn_Jpan",
    "zh": "zho_Hans", "zt": "zho_Hant", "ko": "kor_Hang", "ar": "arb_Arab", "he": "heb_Hebr",
    "tr": "tur_Latn", "sv": "swe_Latn", "da": "dan_Latn", "nb": "nob_Latn", "fi": "fin_Latn",
    "el": "ell_Grek", "cs": "ces_Latn", "ro": "ron_Latn", "hu": "hun_Latn", "hi": "hin_Deva",
    "id": "ind_Latn", "vi": "vie_Latn", "th": "tha_Thai", "fa": "pes_Arab", "bg": "bul_Cyrl",
    "sk": "slk_Latn", "sl": "slv_Latn", "lt": "lit_Latn", "lv": "lvs_Latn", "et": "est_Latn",
    "sq": "als_Latn", "az": "azj_Latn", "bn": "ben_Beng", "eo": "epo_Latn", "ga": "gle_Latn",
    "ky": "kir_Cyrl", "ms": "zsm_Latn", "sw": "swh_Latn", "tl": "tgl_Latn", "ur": "urd_Arab",
}
NLLB_REPO = "OpenNMT/nllb-200-distilled-1.3B-ct2-int8"  # conversión oficial de los autores de ctranslate2
NLLB_REVISION = "70f572adafa4794890ce7826156a4209717855af"  # versión fija: siempre los mismos archivos
CARPETA_NLLB = rutas.MODELOS / "nllb-200-distilled-1.3B"
_nllb = None


def _habilitar_cuda():
    """Hace visibles las DLL de CUDA instaladas con pip (nvidia-cublas-cu12) para usar la gráfica."""
    import os
    try:
        import nvidia.cublas
        for base in nvidia.cublas.__path__:
            carpeta = os.path.join(base, "bin")
            if os.path.isdir(carpeta):
                os.add_dll_directory(carpeta)
                os.environ["PATH"] = carpeta + os.pathsep + os.environ.get("PATH", "")
    except ImportError:
        pass


def _cargar_nllb(aviso):
    """Descarga (solo la primera vez) y carga NLLB. Usa la gráfica si puede; si no, la CPU."""
    global _nllb
    if _nllb is not None:
        return _nllb
    if not (CARPETA_NLLB / "model.bin").exists():
        aviso("Descargando el traductor NLLB (≈1,4 GB, solo la primera vez; puede tardar unos minutos)…")
        import os
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")  # descargar el modelo y nada más
        from huggingface_hub import snapshot_download
        snapshot_download(NLLB_REPO, revision=NLLB_REVISION, local_dir=CARPETA_NLLB,
                          allow_patterns=["*.json", "model.bin"])
    aviso("Cargando el traductor NLLB…")
    _habilitar_cuda()
    import ctranslate2
    from tokenizers import Tokenizer
    tokenizador = Tokenizer.from_file(str(CARPETA_NLLB / "tokenizer.json"))
    try:
        traductor = ctranslate2.Translator(str(CARPETA_NLLB), device="cuda", compute_type="int8_float16")
        traductor.translate_batch([["spa_Latn", "▁hola", "</s>"]], target_prefix=[["eng_Latn"]],
                                  max_decoding_length=4)  # comprobar que la gráfica funciona de verdad
        dispositivo = "GPU"
    except Exception:
        traductor = ctranslate2.Translator(str(CARPETA_NLLB), device="cpu", compute_type="int8")
        dispositivo = "CPU"
    _nllb = (traductor, tokenizador, dispositivo)
    return _nllb


def _frases(texto):
    """NLLB traduce mejor frase a frase que con párrafos largos."""
    partes = re.split(r"(?<=[.!?…])\s+(?=[\"'¿¡«(]?[A-ZÁÉÍÓÚÑÜ0-9@#])", texto)
    return [p for p in partes if p.strip()] or [texto]


def reponer_marcas(original, traducido):
    """Los traductores a veces se comen un marcador (enlace, @usuario...) al principio o al
    final de la frase. Si estaba en un extremo, se vuelve a poner en ese mismo extremo."""
    faltan = [m for m in MARCA.finditer(original)
              if int(m.group(1)) not in {int(n) for n in MARCA.findall(traducido)}]
    for m in faltan:
        if not re.search(r"[^\W_]", original[m.end():]):      # estaba al final
            traducido = f"{traducido.rstrip()} {m.group(0)}{original[m.end():].strip()}"
        elif not re.search(r"[^\W_]", original[:m.start()]):  # estaba al principio
            traducido = f"{original[:m.end()].strip()} {traducido.lstrip()}"
    return traducido


def es_fiable(original, traducido, destino):
    """Detecta traducciones inventadas ("alucinaciones"): si se pierde algún marcador
    o la longitud no cuadra con la del original, mejor dejar el texto sin traducir."""
    if not traducido.strip():
        return False
    marcas_o = sorted(int(n) for n in MARCA.findall(original))
    marcas_t = sorted(int(n) for n in MARCA.findall(traducido))
    if marcas_o != marcas_t:
        return False
    # Las cifras se copian tal cual al traducir: si falta alguna, el modelo se ha inventado algo
    if destino not in {"ar", "fa", "ur", "hi", "bn"}:
        cifras_t = re.findall(r"\d+", MARCA.sub("", traducido))
        if any(c not in cifras_t for c in re.findall(r"\d+", MARCA.sub("", original))):
            return False
    letras_o = len(re.sub(r"[\W_]", "", MARCA.sub("", original)))
    letras_t = len(re.sub(r"[\W_]", "", MARCA.sub("", traducido)))
    if letras_o < 3:
        return True
    minimo = 0.15 if destino in SIN_ESPACIOS else 0.4
    return minimo <= letras_t / letras_o <= 2.5


def _traducir_nllb(textos, o, d, aviso):
    traductor, tok, _disp = _cargar_nllb(aviso)
    src, tgt = NLLB_CODIGOS[o], NLLB_CODIGOS[d]
    frases, dueños = [], []
    for i, t in enumerate(textos):
        for f in _frases(t):
            frases.append(f)
            dueños.append(i)
    if not frases:
        return list(textos)
    entrada = [[src] + tok.encode(f, add_special_tokens=False).tokens + ["</s>"] for f in frases]
    salida = traductor.translate_batch(
        entrada, target_prefix=[[tgt]] * len(entrada), beam_size=4, max_batch_size=16,
        max_decoding_length=256, repetition_penalty=1.1)
    def decodificar(r):
        tokens = r.hypotheses[0][1:]  # quitar la etiqueta de idioma
        ids = [tok.token_to_id(t) for t in tokens if tok.token_to_id(t) is not None]
        return tok.decode(ids, skip_special_tokens=True).strip()

    candidatas = [reponer_marcas(f, decodificar(r)) for f, r in zip(frases, salida)]

    # Frases muy cortas (palabras sueltas, botones, nombres): sin contexto NLLB a veces se
    # inventa algo ("Salva" -> "Oh, my God."). Se comprueba traduciendo de vuelta.
    cortas = [i for i, (f, t) in enumerate(zip(frases, candidatas))
              if len(MARCA.sub("", f).split()) <= 3 and re.search(r"[^\W\d_]{2,}", MARCA.sub("", f))]
    if cortas:
        vuelta = traductor.translate_batch(
            [[tgt] + tok.encode(MARCA.sub("", candidatas[i]), add_special_tokens=False).tokens + ["</s>"]
             for i in cortas],
            target_prefix=[[src]] * len(cortas), beam_size=4, num_hypotheses=4,
            max_batch_size=16, max_decoding_length=64)
        from .buscar_texto import normalizar
        import difflib
        limpio = lambda s: re.sub(r"[\W_]+", " ", normalizar(MARCA.sub("", s))).strip()

        def texto_de(hipotesis):
            ids = [tok.token_to_id(t) for t in hipotesis[1:] if tok.token_to_id(t) is not None]
            return tok.decode(ids, skip_special_tokens=True)

        for i, r in zip(cortas, vuelta):
            n_orig = len(limpio(frases[i]).split())
            n_trad = len(limpio(candidatas[i]).split())
            parecido = max(difflib.SequenceMatcher(None, limpio(frases[i]), limpio(texto_de(h))).ratio()
                           for h in r.hypotheses)
            # Basta con que una de las vueltas se parezca, y no vale que una palabra se convierta en una frase
            if parecido < 0.6 or (d not in SIN_ESPACIOS and n_trad > 2 * n_orig + 1):
                candidatas[i] = None  # no fiable

    traducidas = []
    for frase, texto in zip(frases, candidatas):
        if texto is not None and es_fiable(frase, texto, d):
            traducidas.append(texto)
        else:
            traducidas.append(frase)
            DESCARTADAS.append(frase)
    sep = "" if d in SIN_ESPACIOS else " "
    resultado = [[] for _ in textos]
    for i, f in zip(dueños, traducidas):
        resultado[i].append(f)
    return [sep.join(r) for r in resultado]


def dispositivo_nllb():
    return _nllb[2] if _nllb else None


# ------------------------------------------------------------ idiomas y modelos
def detectar_idioma(texto: str) -> str | None:
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
        codigo = detect(texto)
    except Exception:
        return None
    codigo = {"zh-cn": "zh", "zh-tw": "zt", "no": "nb"}.get(codigo, codigo)
    return codigo if codigo in IDIOMAS else None


def _pares(o, d, disponibles):
    if (o, d) in disponibles:
        return [(o, d)]
    if "en" not in (o, d) and (o, "en") in disponibles and ("en", d) in disponibles:
        return [(o, "en"), ("en", d)]
    return None


def asegurar_modelos(o, d, aviso=lambda m: None):
    """Descarga (solo si faltan) los modelos necesarios para traducir o -> d."""
    import argostranslate.package as P
    instalados = {(p.from_code, p.to_code) for p in P.get_installed_packages()}
    if _pares(o, d, instalados):
        return
    aviso("Consultando modelos de traducción disponibles…")
    P.update_package_index()
    disponibles = {(p.from_code, p.to_code): p for p in P.get_available_packages()}
    pares = _pares(o, d, set(disponibles))
    if not pares:
        raise RuntimeError(f"No hay modelo para traducir de {IDIOMAS.get(o, o)} a {IDIOMAS.get(d, d)}.")
    for par in pares:
        if par not in instalados:
            aviso(f"Descargando modelo {IDIOMAS[par[0]]} → {IDIOMAS[par[1]]} (solo la primera vez)…")
            P.install_from_path(disponibles[par].download())


DESCARTADAS = []  # frases cuya traducción no era fiable (se dejan en el idioma original)


def traducir_bloques(bloques, o, d, motor="nllb", aviso=lambda m: None):
    """Traduce el texto de cada bloque. Terminal/código y cifras sueltas se dejan igual.

    Devuelve (traducciones, informe), donde el informe dice qué se ha dejado sin traducir y por qué.
    """
    DESCARTADAS.clear()
    con_letras = [i for i, b in enumerate(bloques) if re.search(r"[^\W\d_]{2,}", MARCA.sub("", b.texto))]
    traducibles = [i for i in con_letras if not bloques[i].mono]
    informe = {"codigo": [bloques[i].texto for i in con_letras if bloques[i].mono], "dudosas": DESCARTADAS}
    resultado = [b.texto for b in bloques]
    if not traducibles:
        return resultado, informe
    textos = [bloques[i].texto for i in traducibles]
    if motor == "nllb":
        traducidos = _traducir_nllb(textos, o, d, aviso)
    else:
        try:
            import argostranslate.translate as T
        except ImportError:
            raise RuntimeError('Argos no está instalado. Instálalo con: uv tool install "censor-x-app[argos]"') from None
        asegurar_modelos(o, d, aviso)
        traducidos = [reponer_marcas(t, T.translate(t, o, d)) for t in textos]
        for s, t in zip(textos, traducidos):
            if not es_fiable(s, t, d):
                DESCARTADAS.append(s)
        traducidos = [t if es_fiable(s, t, d) else s for s, t in zip(textos, traducidos)]
    for i, t in zip(traducibles, traducidos):
        resultado[i] = t
    return resultado, informe


# ------------------------------------------------------------ bloques de texto
@dataclass
class Bloque:
    lineas: list   # índices de las líneas OCR que lo forman
    texto: str     # texto con los datos censurados sustituidos por X1X, X2X...
    marcas: dict   # n -> (caja, texto_original, censuras_internas)
    mono: bool     # parece código o terminal -> no se traduce
    letra_mono: bool = False  # el original usa letra monoespaciada -> la traducción también


def _parece_mono(linea):
    """¿Está escrita en letra monoespaciada (terminal)? Con fuente normal, el tamaño que
    encaja el ancho sale muy grande para la altura de la línea; y en letra monoespaciada
    todas las letras miden lo mismo. Solo se fía de líneas largas."""
    if len(linea.texto) < 20:
        return False
    x0, y0, x1, y1 = rect_linea(linea)
    ancho40 = _fuente("", False, 40).getlength(linea.texto)
    if ancho40 <= 0 or y1 <= y0:
        return False
    proporcion = 40 * (x1 - x0) / ancho40 / (y1 - y0)
    por_letra = [(r[2] - r[0]) / (b - a) for a, b, r in linea.trozos if b - a >= 3]
    uniforme = len(por_letra) >= 4 and float(np.std(por_letra) / np.mean(por_letra)) < 0.04
    return proporcion >= 0.95 or (uniforme and proporcion >= 0.9)


def rect_linea(linea):
    rs = [t[2] for t in linea.trozos]
    return min(r[0] for r in rs), min(r[1] for r in rs), max(r[2] for r in rs), max(r[3] for r in rs)


# Se aplica al texto ya enmascarado (rutas, enlaces y @usuarios ya son X1X), así que una
# frase normal que menciona una ruta no cuenta como código. "..." normal tampoco.
CODIGO = re.compile(r"^\s*(?:PS|\$|>)\s|[={}<>\\]|\w_\w|\.\s\.\s\.|::")


def _es_codigo(texto_enmascarado):
    """¿Texto de terminal o código? -> no se traduce. Se mira el texto ya enmascarado,
    para que los @usuarios_con_guion, enlaces (?s=20) o emails no cuenten como código."""
    return bool(CODIGO.search(texto_enmascarado))


def agrupar(lineas, mono, textos):
    """Une las líneas que son continuación de un mismo párrafo."""
    rects = [rect_linea(l) for l in lineas]
    orden = sorted(range(len(lineas)), key=lambda i: (rects[i][1], rects[i][0]))
    bloques = []
    for i in orden:
        x0, y0, x1, y1 = rects[i]
        h = y1 - y0
        mejor = None
        if not mono[i]:
            for b in bloques:
                j = b[-1]
                jx0, jy0, jx1, jy1 = rects[j]
                hj = jy1 - jy0
                if mono[j] or y0 < jy0 + 0.5 * hj:
                    continue
                hueco = y0 - jy1
                if hueco > 0.8 * max(h, hj) or not 0.7 < h / max(hj, 1) < 1.4:
                    continue
                if abs(x0 - jx0) > 1.5 * hj:
                    continue
                # La línea de arriba debe "llegar al final" (no ser fin de párrafo)
                if (jx1 - jx0) < 0.8 * max(jx1 - jx0, x1 - x0) or textos[j].rstrip()[-1:] in ".!?:":
                    continue
                # Y la de abajo debe parecer continuación de la frase
                primera = next((ch for ch in textos[i] if ch.isalpha()), "")
                if not (primera.islower() or textos[j].rstrip()[-1:] in ",;-"):
                    continue
                if mejor is None or hueco < mejor[0]:
                    mejor = (hueco, b)
        if mejor:
            mejor[1].append(i)
        else:
            bloques.append([i])
    return bloques


def preparar(lineas, cajas):
    """Agrupa en párrafos y enmascara los datos sensibles detectados."""
    # 1) Enmascarar cada línea: datos censurados y @usuarios/#hashtags/enlaces -> X1X, X2X...
    partes, marcas_linea, n = [], [], 0
    for li, linea in enumerate(lineas):
        original = linea.texto
        censuras = [(c.ini, c.fin, c) for c in cajas if c.clase == "censura" and c.linea == li]
        # @usuarios, enlaces, rutas...: no se traducen (caja None = se devuelve tal cual).
        # Si contienen algo censurado (p. ej. tu usuario dentro de C:\Users\...), la parte
        # protegida lo engloba y lo recuerda para seguir tapándolo.
        tramos = []
        for m in PROTEGIDO.finditer(original):
            a, b = m.span()
            while b > a and original[b - 1] in ".,:;!?)":  # el punto final es de la frase, no de la ruta
                b -= 1
            dentro = [t for t in censuras if t[0] < b and t[1] > a]
            if dentro:
                a, b = min(a, *(t[0] for t in dentro)), max(b, *(t[1] for t in dentro))
            if any(a < y and b > x for x, y, *_ in tramos):
                continue
            tramos.append((a, b, None, [(x - a, y - a, c) for x, y, c in dentro]))
        for x, y, c in censuras:
            if not any(x < b and y > a for a, b, *_ in tramos):
                tramos.append((x, y, c, []))
        tramos.sort(key=lambda t: t[0])
        parte, pos, marcas = "", 0, {}
        for ini, fin, caja, internas in tramos:
            if ini < pos:
                continue
            n += 1
            parte += original[pos:ini] + f"X{n}X"
            marcas[n] = (caja, original[ini:fin], internas)
            pos = fin
        partes.append(parte + original[pos:])
        marcas_linea.append(marcas)
    mono = [_es_codigo(p) for p in partes]

    # Si casi toda la captura está en letra de terminal, se usa esa letra en todas partes
    largas = [l for l in lineas if len(l.texto) >= 20]
    toda_mono = len(largas) >= 3 and sum(_parece_mono(l) for l in largas) >= 0.6 * len(largas)

    # 2) Agrupar en párrafos y unir sus líneas
    bloques = []
    for indices in agrupar(lineas, mono, partes):
        marcas, texto = {}, ""
        for li in indices:
            marcas.update(marcas_linea[li])
            parte = partes[li]
            if texto.endswith("-") and parte[:1].islower():
                texto = texto[:-1] + parte
            else:
                texto = f"{texto} {parte}" if texto else parte
        letra_mono = toda_mono or sum(_parece_mono(lineas[i]) for i in indices) * 2 > len(indices)
        bloques.append(Bloque(indices, texto, marcas, any(mono[i] for i in indices), letra_mono))
    return bloques


# ------------------------------------------------------------ dibujo
def _fondo_y_tinta(arr, rect):
    """Color de fondo (alrededor de la línea), su variación y color del texto."""
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in rect)
    m = 4
    ex0, ey0, ex1, ey1 = max(x0 - m, 0), max(y0 - m, 0), min(x1 + m, W), min(y1 + m, H)
    borde = np.concatenate([
        arr[ey0:max(y0 - 1, ey0), ex0:ex1].reshape(-1, 3),
        arr[min(y1 + 1, ey1):ey1, ex0:ex1].reshape(-1, 3),
        arr[ey0:ey1, ex0:max(x0 - 1, ex0)].reshape(-1, 3),
        arr[ey0:ey1, min(x1 + 1, ex1):ex1].reshape(-1, 3),
    ])
    if len(borde) == 0:
        borde = arr[y0:y1, x0:x1].reshape(-1, 3)
    fondo = np.median(borde, axis=0)
    variacion = float(np.mean(np.abs(borde - fondo)))
    dentro = arr[y0:y1, x0:x1].reshape(-1, 3).astype(float)
    dist = np.linalg.norm(dentro - fondo, axis=1) if len(dentro) else np.array([0.0])
    if dist.max() < 30:
        tinta = np.array([0, 0, 0]) if fondo.mean() > 128 else np.array([255, 255, 255])
    else:
        tinta = np.median(dentro[dist >= 0.6 * dist.max()], axis=0)
    return tuple(int(v) for v in fondo), variacion, tuple(int(v) for v in tinta)


def _espacio_libre(arr, rect, fondo):
    """Píxeles libres (solo fondo) a la derecha de la línea, por si la traducción es más larga."""
    x0, y0, x1, y1 = (int(v) for v in rect)
    franja = arr[max(y0, 0):y1, x1 + 6:].astype(float)
    if franja.size == 0:
        return 0
    ocupado = (np.linalg.norm(franja - np.array(fondo), axis=2) > 35).any(axis=0)
    hasta = int(np.argmax(ocupado)) if ocupado.any() else franja.shape[1]
    return max(hasta - 8, 0)  # dejar un margen antes de lo siguiente


def _tam_original(lineas, bloque, rects, alto_linea, negrita=False):
    """Tamaño de letra del texto original: el que hace que nuestra fuente ocupe
    el mismo ancho que ocupaba ese texto (más fiable que la altura de la caja del OCR)."""
    por_altura = alto_linea * 0.82
    estimas = []
    for i, r in zip(bloque.lineas, rects):
        texto = lineas[i].texto
        if len(texto) >= 4:
            w = _fuente("", bloque.letra_mono, 40, negrita).getlength(texto)
            if w > 0:
                estimas.append(40 * (r[2] - r[0]) / w)
    if not estimas:
        return max(int(por_altura), 8)
    tam = float(np.median(estimas))
    return max(int(min(max(tam, por_altura * 0.7), por_altura * 1.15)), 8)


NEGRITAS = {"segoeui.ttf": "segoeuib.ttf", "msyh.ttc": "msyhbd.ttc",
            "msjh.ttc": "msjhbd.ttc", "YuGothM.ttc": "YuGothB.ttc", "malgun.ttf": "malgunbd.ttf",
            "leelawui.ttf": "leelauib.ttf"}


def _fuente(destino, mono, tam, negrita=False):
    if destino in FUENTES:  # chino, japonés, coreano...: la fuente monoespaciada no tiene esas letras
        nombre = FUENTES[destino]
    else:
        nombre = "CascadiaMono.ttf" if mono else "segoeui.ttf"
    if negrita:
        nombre = NEGRITAS.get(nombre, nombre)
    try:
        return ImageFont.truetype(f"C:/Windows/Fonts/{nombre}", tam)
    except OSError:
        return ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", tam)


def _es_negrita(arr, linea, fondo, tinta, mono=False):
    """Compara cuánta "tinta" tiene el texto original con la que tendría en letra normal
    del mismo ancho. La negrita tiene el trazo más grueso: bastante más tinta."""
    x0, y0, x1, y1 = (int(v) for v in rect_linea(linea))
    if x1 - x0 < 8 or y1 - y0 < 6 or len(linea.texto) < 2:
        return False
    ancho40 = _fuente("", mono, 40).getlength(linea.texto)
    if ancho40 <= 0:
        return False
    tam = max(6, round(40 * (x1 - x0) / ancho40))
    fondo_a, tinta_a = np.array(fondo, float), np.array(tinta, float)
    umbral = 0.5 * np.linalg.norm(tinta_a - fondo_a)
    if umbral < 15:
        return False

    def tinta_de(zona):
        return int((np.linalg.norm(zona.astype(float) - fondo_a, axis=2) > umbral).sum())

    original = tinta_de(arr[y0:y1, x0:x1])
    prueba = Image.new("RGB", (int((x1 - x0) * 1.5) + 10, y1 - y0), tuple(int(v) for v in fondo))
    ImageDraw.Draw(prueba).text((0, (y1 - y0) / 2), linea.texto, font=_fuente("", mono, tam),
                                fill=tuple(int(v) for v in tinta), anchor="lm")
    normal = tinta_de(np.array(prueba))
    return normal > 0 and original / normal > 1.25


def _partir(texto, fuente, ancho, por_caracter):
    """Reparte el texto en líneas que quepan en `ancho`."""
    if por_caracter:  # chino/japonés: carácter a carácter, pero sin partir números ni palabras latinas
        piezas = re.findall(rf"[A-Za-z0-9@#._:/%-]+|{BLOQUE_NEGRO}+|\s+|.", texto)
    else:
        piezas = texto.split(" ")
    sep = "" if por_caracter else " "
    lineas, actual = [], ""
    for p in piezas:
        prueba = f"{actual}{sep}{p}" if actual else p
        if fuente.getlength(prueba) <= ancho or not actual:
            actual = prueba
        else:
            lineas.append(actual)
            actual = p
    if actual:
        lineas.append(actual)
    return lineas


def renderizar(img, lineas, bloques, traducciones, cajas_vivas, destino, Linea, detectar_extra=None):
    """Dibuja la traducción sobre la imagen.

    Devuelve (imagen, lineas_traducidas, rehechas): las líneas con la posición de cada
    palabra (para buscar y resaltar sobre el texto traducido) y los índices de las
    líneas originales que se han borrado y reescrito.
    """
    import cv2

    arr = np.array(img.convert("RGB"))
    arr_original = arr.copy()
    info = [_fondo_y_tinta(arr, rect_linea(l)) for l in lineas]
    libre = [_espacio_libre(arr, rect_linea(l), f) for l, (f, _v, _t) in zip(lineas, info)]

    # Bloques que no cambian al traducir (nombres, cifras...): se dejan como estaban
    from .buscar_texto import normalizar

    import difflib

    def igual(a, b):
        """¿Casi igual? (sin contar tildes, mayúsculas ni espacios). Así no se redibujan
        nombres, ni textos que ya estaban en el idioma de destino."""
        a, b = re.sub(r"\s+", "", normalizar(a)), re.sub(r"\s+", "", normalizar(b))
        return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.92

    cambian = [(b, t) for b, t in zip(bloques, traducciones) if not igual(t, b.texto)]
    rehechas = {i for b, _ in cambian for i in b.lineas}

    # 1) Borrar el texto original
    mascara = np.zeros(arr.shape[:2], np.uint8)
    for n, (l, (fondo, variacion, _t)) in enumerate(zip(lineas, info)):
        if n not in rehechas:
            continue
        x0, y0, x1, y1 = (int(v) for v in rect_linea(l))
        mx = max(4, int((y1 - y0) * 0.3))  # el OCR a veces deja fuera el borde de la primera/última letra
        x0, y0 = max(x0 - mx, 0), max(y0 - 3, 0)
        x1, y1 = min(x1 + mx, arr.shape[1]), min(y1 + 3, arr.shape[0])
        # No invadir líneas vecinas que se quedan como estaban (se cortarían sus letras)
        for k, otra in enumerate(lineas):
            if k in rehechas:
                continue
            ox0, oy0, ox1, oy1 = (int(v) for v in rect_linea(otra))
            if ox1 <= x0 or ox0 >= x1:
                continue
            if oy0 < y0 < oy1 <= y1:
                y0 = oy1
            elif y0 <= oy0 < y1 < oy1:
                y1 = oy0
        if y1 <= y0:
            continue
        if variacion < 10:  # fondo liso: rellenar
            arr[y0:y1, x0:x1] = fondo
        else:  # fondo con textura: reconstruir solo donde hay letras
            zona = arr[y0:y1, x0:x1].astype(float)
            letras = (np.linalg.norm(zona - np.array(fondo), axis=2) > 25).astype(np.uint8) * 255
            mascara[y0:y1, x0:x1] = cv2.dilate(letras, np.ones((3, 3), np.uint8), iterations=2)
    if mascara.any():
        arr = cv2.inpaint(arr, mascara, 3, cv2.INPAINT_TELEA)

    out = Image.fromarray(arr)
    d = ImageDraw.Draw(out)
    nuevas = []
    vivas = {id(c) for c in cajas_vivas if c.activa}

    # Las líneas sin cambios conservan su texto original, también para buscar y resaltar
    for n, l in enumerate(lineas):
        if n not in rehechas:
            nuevas.append(l)

    # 2) Escribir la traducción, bloque a bloque
    for b, trad in cambian:
        rects = [rect_linea(lineas[i]) for i in b.lineas]
        x0 = min(r[0] for r in rects)
        x1 = max(r[2] for r in rects)
        if len(rects) == 1:  # línea suelta: puede alargarse por el espacio libre de su derecha
            x1 += libre[b.lineas[0]]
        ancho = max(x1 - x0, 10)
        alto_linea = float(np.median([r[3] - r[1] for r in rects]))
        y_ini = rects[0][1]
        paso = (rects[-1][1] - rects[0][1]) / (len(rects) - 1) if len(rects) > 1 else alto_linea * 1.3
        tinta = info[b.lineas[0]][2]

        # Datos censurados: bloque negro (si sigue activo) o texto original (si lo desactivaste)
        def negro(texto):
            return BLOQUE_NEGRO * max(2, min(round(len(texto) * 0.55), 10))

        def poner(m):
            n = int(m.group(1))
            if n not in b.marcas:
                return m.group(0)
            caja, original, internas = b.marcas[n]
            if caja is not None:  # dato censurado
                return negro(original) if id(caja) in vivas else original
            # Texto protegido (ruta, enlace...): tal cual, pero tapando lo censurado que lleve dentro
            salida, pos = "", 0
            for x, y, c in sorted(internas, key=lambda t: t[0]):
                salida += original[pos:x] + (negro(original[x:y]) if id(c) in vivas else original[x:y])
                pos = y
            return salida + original[pos:]
        texto = re.sub(r"\s+", " ", MARCA.sub(poner, trad)).strip()
        # Seguridad: si el modelo se ha comido algún marcador de algo censurado, no pasa nada
        # (el dato nunca llegó a entrar en el traductor).

        por_caracter = destino in SIN_ESPACIOS
        tam = _tam_original(lineas, b, rects, alto_linea)
        fondo0 = info[b.lineas[0]][0]
        negrita = _es_negrita(arr_original, lineas[b.lineas[0]], fondo0, tinta, b.letra_mono)
        if negrita:
            tam = _tam_original(lineas, b, rects, alto_linea, negrita=True)
        minimo = max(7, int(tam * 0.55))
        while True:
            fuente = _fuente(destino, b.letra_mono, tam, negrita)
            partes = _partir(texto, fuente, ancho, por_caracter)
            cabe = len(partes) <= len(rects) and all(fuente.getlength(p) <= ancho * 1.02 for p in partes)
            if cabe or tam <= minimo:
                break
            tam -= 1

        for k, parte in enumerate(partes):
            yc = y_ini + k * paso + alto_linea / 2
            if destino in RTL:
                try:
                    from arabic_reshaper import reshape
                    from bidi.algorithm import get_display
                    visible = get_display(reshape(parte))
                except Exception:
                    visible = parte
                x = x1 - fuente.getlength(visible)
                d.text((x, yc), visible, font=fuente, fill=tinta, anchor="lm")
                trozos = [(0, len(parte), (x, yc - alto_linea / 2, x1, yc + alto_linea / 2))]
            else:
                x = x0
                for seg in re.split(f"({BLOQUE_NEGRO}+)", parte):
                    if not seg:
                        continue
                    w = fuente.getlength(seg)
                    if seg[0] == BLOQUE_NEGRO:
                        d.rectangle((x, yc - tam * 0.55, x + w, yc + tam * 0.55), fill="black")
                    else:
                        d.text((x, yc), seg, font=fuente, fill=tinta, anchor="lm")
                    x += w
                trozos = []
                for m in re.finditer(r"\S+" if not por_caracter else r"\S", parte):
                    a = x0 + fuente.getlength(parte[:m.start()])
                    e = x0 + fuente.getlength(parte[:m.end()])
                    trozos.append((m.start(), m.end(), (a, yc - alto_linea / 2, e, yc + alto_linea / 2)))
                if not trozos:
                    continue
            nuevas.append(Linea(parte, trozos))

    # 3) Red de seguridad: si en el texto traducido aparece algo sensible, se tapa
    if detectar_extra:
        reescritas = nuevas[len(lineas) - len(rehechas):]  # solo las de texto nuevo
        for c in detectar_extra(reescritas, out.width, out.height):
            d.rectangle((c.x0, c.y0, c.x1, c.y1), fill="black")
    return out, nuevas, rehechas
