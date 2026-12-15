"""Censor-X: censura datos sensibles en capturas de pantalla antes de publicarlas
y resalta (subraya, fosforito o recuadro) el texto que tú le pidas.

Uso:
    censor-x                      -> abre la ventana (carga el portapapeles si hay imagen)
    censor-x captura.png          -> abre la ventana con esa imagen
    censor-x captura.png --auto   -> sin ventana: guarda captura_censurada.png
                       [-o salida.png] [--modo negro|pixelado|desenfoque]
                       [--resaltar "texto"]... [--estilo subrayado|fosforito|recuadro] [--color amarillo]

Todo se procesa en local: la imagen nunca sale de tu PC.
"""
import argparse
import io
import sys
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageGrab

from . import __version__, buscar_texto, rutas
from . import detectores as det
PADDING = 3

MODOS = ("negro", "pixelado", "desenfoque")
ESTILOS_RESALTE = ("subrayado", "fosforito", "recuadro")
COLORES = {
    "amarillo": "#FFD400", "rojo": "#FF3B30", "verde": "#34C759",
    "azul": "#1D9BF0", "rosa": "#FF2D92", "naranja": "#FF9500",
}


@dataclass
class Caja:
    tipo: str
    texto: str
    x0: int
    y0: int
    x1: int
    y1: int
    activa: bool = True
    clase: str = "censura"   # "censura" o "resalte"
    estilo: str = ""         # solo resaltes
    color: str = ""          # solo resaltes (nombre de COLORES)
    linea: int = -1          # datos detectados: línea OCR y posición dentro de ella
    ini: int = 0
    fin: int = 0

    def contiene(self, x, y):
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


@dataclass
class Linea:
    texto: str
    trozos: list  # [(inicio, fin, (x0, y0, x1, y1)), ...] en coordenadas de la imagen


# --------------------------------------------------------------------- OCR
_motor = None


def motor_ocr():
    global _motor
    if _motor is None:
        from rapidocr import RapidOCR
        _motor = RapidOCR(params={
            "Global.log_level": "critical",
            # Modelos incluidos en el paquete: el OCR nunca descarga nada
            "Det.model_path": str(rutas.MODELOS_OCR / "PP-OCRv6_det_small.onnx"),
            "Rec.model_path": str(rutas.MODELOS_OCR / "PP-OCRv6_rec_small.onnx"),
            "Cls.model_path": str(rutas.MODELOS_OCR / "ch_ppocr_mobile_v2.0_cls_mobile.onnx"),
        })
    return _motor


def _rect(box, escala=1):
    xs = [p[0] / escala for p in box]
    ys = [p[1] / escala for p in box]
    return min(xs), min(ys), max(xs), max(ys)


def leer_lineas(img: Image.Image):
    """OCR: devuelve las líneas de texto con la caja de cada palabra."""
    escala = 2 if max(img.size) < 1400 else 1  # textos pequeños se leen mejor ampliados
    trabajo = img.convert("RGB")
    if escala != 1:
        trabajo = trabajo.resize((img.width * escala, img.height * escala), Image.LANCZOS)

    import numpy as np
    res = motor_ocr()(np.array(trabajo)[:, :, ::-1], return_word_box=True)
    if res.txts is None:
        return []

    lineas = []
    palabras_por_linea = res.word_results or [()] * len(res.txts)
    for txt_linea, box_linea, palabras in zip(res.txts, res.boxes, palabras_por_linea):
        if not palabras:
            palabras = [(txt_linea, 1.0, box_linea)]
        # Localizar cada palabra (con su caja) dentro del texto de la línea.
        # El OCR a veces trocea por caracteres sueltos, así que alineamos
        # contra el texto completo en vez de unir palabras con espacios.
        texto = unicodedata.normalize("NFKC", txt_linea)  # "：" -> ":" etc.
        trozos, cursor = [], 0
        for p_txt, _score, p_box in palabras:
            p_txt = unicodedata.normalize("NFKC", p_txt)
            pos = texto.find(p_txt, cursor)
            if pos < 0:
                trozos = None
                break
            trozos.append((pos, pos + len(p_txt), _rect(p_box, escala)))
            cursor = pos + len(p_txt)
        if not trozos:  # no cuadra: repartir proporcionalmente sobre la caja de la línea
            trozos = [(0, len(texto), _rect(box_linea, escala))]
        lineas.extend(_partir_por_huecos(texto, trozos))
    return lineas


def _partir_por_huecos(texto, trozos):
    """El OCR a veces junta en una línea cosas separadas (p. ej. los contadores
    "20   41   1 mil" de un tuit). Si hay un hueco grande, se separan."""
    alto = max(r[3] - r[1] for _, _, r in trozos)
    grupos, actual = [], [trozos[0]]
    for prev, sig in zip(trozos, trozos[1:]):
        if sig[2][0] - prev[2][2] > 1.5 * alto:
            grupos.append(actual)
            actual = []
        actual.append(sig)
    grupos.append(actual)
    resultado = []
    for g in grupos:
        a, b = g[0][0], g[-1][1]
        resultado.append(Linea(texto[a:b], [(i - a, f - a, r) for i, f, r in g]))
    return resultado


def caja_de_tramo(linea: Linea, ini, fin, ancho_img, alto_img, pad=PADDING):
    """Rectángulo que ocupa el texto linea.texto[ini:fin] en la imagen."""
    x0 = y0 = float("inf")
    x1 = y1 = float("-inf")
    for w_ini, w_fin, (bx0, by0, bx1, by1) in linea.trozos:
        o_ini, o_fin = max(ini, w_ini), min(fin, w_fin)
        if o_ini >= o_fin:
            continue
        n = max(w_fin - w_ini, 1)
        ancho = bx1 - bx0
        x0 = min(x0, bx0 + ancho * (o_ini - w_ini) / n)
        x1 = max(x1, bx0 + ancho * (o_fin - w_ini) / n)
        y0, y1 = min(y0, by0), max(y1, by1)
    if x0 == float("inf"):
        return None
    return (max(int(x0) - pad, 0), max(int(y0) - pad, 0),
            min(int(x1) + pad, ancho_img), min(int(y1) + pad, alto_img))


def detectar(lineas, ancho_img, alto_img, desactivados=()):
    """Cajas de censura para los datos sensibles encontrados en las líneas."""
    detectores = det.DETECTORES + det.cargar_palabras_propias(rutas.PALABRAS)
    cajas = []
    for n, linea in enumerate(lineas):
        for tipo, ini, fin, frag in det.buscar(linea.texto, detectores, desactivados):
            r = caja_de_tramo(linea, ini, fin, ancho_img, alto_img)
            if r:
                cajas.append(Caja(tipo, frag, *r, linea=n, ini=ini, fin=fin))
    return cajas


def analizar(img: Image.Image, desactivados=()):
    """Devuelve (cajas_de_censura, lineas)."""
    lineas = leer_lineas(img)
    return detectar(lineas, img.width, img.height, desactivados), lineas


def resaltar(lineas, consulta, ancho_img, alto_img, estilo="subrayado", color="amarillo"):
    """Busca `consulta` en el texto de la imagen. Devuelve (cajas_de_resalte, es_aproximada)."""
    if not lineas:
        return [], False
    inicios, pos = [], 0
    for l in lineas:
        inicios.append(pos)
        pos += len(l.texto) + 1
    global_txt = "\n".join(l.texto for l in lineas)
    tramos, aprox = buscar_texto.buscar(global_txt, consulta)
    cajas = []
    for a, b in tramos:
        for linea, s in zip(lineas, inicios):
            e = s + len(linea.texto)
            lo, hi = max(a, s) - s, min(b, e) - s
            if lo >= hi:
                continue
            r = caja_de_tramo(linea, lo, hi, ancho_img, alto_img, pad=2)
            if r:
                cajas.append(Caja("Resaltado", linea.texto[lo:hi].strip(), *r,
                                  clase="resalte", estilo=estilo, color=color))
    return cajas, aprox


# ------------------------------------------------------------- Traducción
class Traduccion:
    def __init__(self, origen, destino, bloques, traducciones):
        self.origen, self.destino = origen, destino
        self.bloques, self.traducciones = bloques, traducciones
        self._clave, self.base, self.lineas, self.rehechas = None, None, [], set()
        self.motor = "nllb"
        self.informe = {"codigo": [], "dudosas": []}

    def resumen_pendiente(self):
        """Texto que explica qué se ha quedado sin traducir y por qué."""
        partes = []
        if self.informe["dudosas"]:
            partes.append(f"{len(self.informe['dudosas'])} frase(s) sin traducir porque la traducción "
                          "no era fiable (se inventaba cosas o perdía datos)")
        if self.informe["codigo"]:
            partes.append(f"{len(self.informe['codigo'])} línea(s) de código/terminal sin traducir")
        return " · ".join(partes)

    def base_para(self, img, lineas, cajas):
        """Imagen traducida (se recalcula solo si cambian las censuras activas)."""
        from . import traducir as trad
        clave = tuple(sorted(id(c) for c in cajas if c.activa and c.clase == "censura" and c.linea >= 0))
        if clave != self._clave or self.base is None:
            self.base, self.lineas, self.rehechas = trad.renderizar(
                img, lineas, self.bloques, self.traducciones, cajas, self.destino, Linea,
                detectar_extra=detectar)
            self._clave = clave
        return self.base


def traducir_imagen(img, lineas, cajas, destino, origen=None, aviso=print, motor="nllb") -> Traduccion:
    from . import traducir as trad
    if not lineas:
        raise ValueError("No hay texto en la imagen.")
    if not origen:
        origen = trad.detectar_idioma(" ".join(l.texto for l in lineas))
        if not origen:
            raise ValueError("No he podido detectar el idioma: elígelo en «de».")
    if origen == destino:
        raise ValueError(f"La imagen ya está en {trad.IDIOMAS[destino].lower()}.")
    bloques = trad.preparar(lineas, cajas)  # aquí se quitan los datos censurados
    aviso(f"Traduciendo de {trad.IDIOMAS[origen].lower()} a {trad.IDIOMAS[destino].lower()}… "
          "(la primera vez tarda un poco más)")
    traducciones, informe = trad.traducir_bloques(bloques, origen, destino, motor, aviso)
    t = Traduccion(origen, destino, bloques, traducciones)
    t.informe = {k: list(v) for k, v in informe.items()}
    return t


# ------------------------------------------------------- Censura y resalte
def _dibujar_resaltes(out: Image.Image, cajas) -> Image.Image:
    resaltes = [c for c in cajas if c.clase == "resalte" and c.activa and c.x1 > c.x0 and c.y1 > c.y0]
    if not resaltes:
        return out
    capa = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(capa)
    for c in resaltes:
        hexa = COLORES.get(c.color, COLORES["amarillo"]).lstrip("#")
        rgb = tuple(int(hexa[i:i + 2], 16) for i in (0, 2, 4))
        alto = c.y1 - c.y0
        if c.estilo == "fosforito":
            d.rounded_rectangle((c.x0, c.y0, c.x1, c.y1), radius=max(2, alto // 6), fill=rgb + (100,))
        elif c.estilo == "recuadro":
            grosor = max(2, round(alto * 0.08))
            d.rounded_rectangle((c.x0 - grosor, c.y0 - grosor, c.x1 + grosor, c.y1 + grosor),
                                radius=max(3, alto // 4), outline=rgb + (255,), width=grosor)
        else:  # subrayado
            grosor = max(2, round(alto * 0.09))
            d.rounded_rectangle((c.x0, c.y1 - grosor, c.x1, c.y1), radius=grosor // 2, fill=rgb + (255,))
    return Image.alpha_composite(out.convert("RGBA"), capa).convert("RGB")


def aplicar(img: Image.Image, cajas, modo="negro", base: Image.Image | None = None,
            rehechas=frozenset()) -> Image.Image:
    """`base`: imagen ya traducida. En las líneas reescritas (`rehechas`) los datos
    detectados ya van tapados dentro del texto traducido; en el resto se censuran igual."""
    # Copia limpia en RGB: así no se arrastra EXIF ni otros metadatos
    out = Image.new("RGB", img.size)
    out.paste((base or img).convert("RGB"))
    # Primero los resaltes y después la censura: si coinciden, gana la censura
    out = _dibujar_resaltes(out, cajas)
    draw = ImageDraw.Draw(out)
    for c in cajas:
        if c.clase != "censura" or not c.activa or c.x1 <= c.x0 or c.y1 <= c.y0:
            continue
        if base is not None and c.linea in rehechas:
            continue
        zona = (c.x0, c.y0, c.x1, c.y1)
        if modo == "pixelado":
            trozo = out.crop(zona)
            lado = max(trozo.height // 2, 6)
            peq = trozo.resize((max(trozo.width // lado, 1), max(trozo.height // lado, 1)), Image.BILINEAR)
            out.paste(peq.resize(trozo.size, Image.NEAREST), zona[:2])
        elif modo == "desenfoque":
            trozo = out.crop(zona)
            out.paste(trozo.filter(ImageFilter.GaussianBlur(max(trozo.height, 8))), zona[:2])
        else:
            draw.rectangle(zona, fill="black")
    return out


# -------------------------------------------------- Portapapeles y rutas
def copiar_al_portapapeles(img: Image.Image):
    import win32clipboard
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "BMP")
    datos = buf.getvalue()[14:]  # quitar cabecera BMP -> DIB
    win32clipboard.OpenClipboard()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32clipboard.CF_DIB, datos)
    finally:
        win32clipboard.CloseClipboard()


def imagen_del_portapapeles():
    dato = ImageGrab.grabclipboard()
    if isinstance(dato, Image.Image):
        return dato, None
    if isinstance(dato, list) and dato:  # archivo copiado en el Explorador
        try:
            return Image.open(dato[0]), Path(dato[0])
        except Exception:
            pass
    return None, None


def ruta_rapida(origen: Path | None) -> Path:
    """Ruta en la carpeta de guardado rápido, con fecha y hora, para guardar sin preguntar."""
    from datetime import datetime
    base = origen.stem if origen else "captura"
    return rutas.carpeta_imagenes() / f"{base}_censurada_{datetime.now():%Y-%m-%d_%H-%M-%S}.png"


def ruta_salida(origen: Path | None) -> Path:
    if origen:
        return origen.with_name(origen.stem + "_censurada.png")
    return Path.home() / "Pictures" / "captura_censurada.png"


# --------------------------------------------------------------------- GUI
def gui(ruta_inicial: Path | None):
    import os
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import ImageTk

    # Que Windows no estire la ventana (eso es lo que hace que se vea borrosa)
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    raiz = tk.Tk()
    raiz.title(f"Censor-X {__version__} · censura, resalta y traduce capturas antes de publicarlas")
    ancho, alto = raiz.winfo_screenwidth(), raiz.winfo_screenheight()
    raiz.geometry(f"{int(ancho * 0.75)}x{int(alto * 0.8)}+{int(ancho * 0.125)}+{int(alto * 0.07)}")
    raiz.minsize(int(ancho * 0.45), int(alto * 0.45))
    dpi = raiz.winfo_fpixels("1i") / 96  # 1.0 al 100 %, 1.5 al 150 %...
    ttk.Style().configure("Treeview", rowheight=int(22 * dpi))

    estado = {"img": None, "origen": None, "cajas": [], "lineas": [], "escala": 1.0, "tk": None,
              "accion": None, "rect_temp": None, "ocupado": False}
    modo = tk.StringVar(value="negro")
    consulta = tk.StringVar()
    estilo_res = tk.StringVar(value="subrayado")
    color_res = tk.StringVar(value="amarillo")
    al_arrastrar = tk.StringVar(value="censura")
    info = tk.StringVar(value="Pega una captura (Ctrl+V) o ábrela (Ctrl+O).")

    # ---- barra superior: imagen, censura y guardado
    barra = ttk.Frame(raiz, padding=6)
    barra.pack(fill="x")
    ttk.Button(barra, text="Abrir… (Ctrl+O)", command=lambda: abrir()).pack(side="left")
    ttk.Button(barra, text="Pegar (Ctrl+V)", command=lambda: pegar()).pack(side="left", padx=4)
    ttk.Separator(barra, orient="vertical").pack(side="left", fill="y", padx=8)
    ttk.Label(barra, text="Censura:").pack(side="left")
    combo = ttk.Combobox(barra, textvariable=modo, values=MODOS, state="readonly", width=11)
    combo.pack(side="left", padx=4)
    combo.bind("<<ComboboxSelected>>", lambda e: redibujar())
    ttk.Separator(barra, orient="vertical").pack(side="left", fill="y", padx=8)
    ttk.Button(barra, text="Copiar resultado (Ctrl+C)", command=lambda: copiar()).pack(side="left")
    ttk.Button(barra, text="Guardar en Imágenes (Ctrl+S)", command=lambda: guardar_rapido()).pack(side="left", padx=4)
    ttk.Button(barra, text="Guardar como… (Ctrl+Shift+S)", command=lambda: guardar()).pack(side="left")
    ttk.Button(barra, text="📁 Abrir carpeta", command=lambda: abrir_carpeta()).pack(side="left", padx=(4, 0))
    ttk.Button(barra, text="Cambiar…", command=lambda: cambiar_carpeta()).pack(side="left", padx=(2, 4))
    ttk.Button(barra, text="Palabras propias…", command=lambda: abrir_palabras()).pack(side="right")

    # ---- segunda barra: resaltar
    barra2 = ttk.Frame(raiz, padding=(6, 0, 6, 6))
    barra2.pack(fill="x")
    ttk.Label(barra2, text="Resaltar texto:").pack(side="left")
    entrada = ttk.Entry(barra2, textvariable=consulta, width=36)
    entrada.pack(side="left", padx=4)
    ttk.Button(barra2, text="Buscar y resaltar (Enter)", command=lambda: buscar_y_resaltar()).pack(side="left")
    ttk.Separator(barra2, orient="vertical").pack(side="left", fill="y", padx=8)
    ttk.Label(barra2, text="Estilo:").pack(side="left")
    c_estilo = ttk.Combobox(barra2, textvariable=estilo_res, values=ESTILOS_RESALTE, state="readonly", width=10)
    c_estilo.pack(side="left", padx=4)
    ttk.Label(barra2, text="Color:").pack(side="left")
    c_color = ttk.Combobox(barra2, textvariable=color_res, values=list(COLORES), state="readonly", width=9)
    c_color.pack(side="left", padx=4)
    ttk.Separator(barra2, orient="vertical").pack(side="left", fill="y", padx=8)
    ttk.Label(barra2, text="Al arrastrar en la imagen:").pack(side="left")
    ttk.Radiobutton(barra2, text="Censurar", variable=al_arrastrar, value="censura").pack(side="left", padx=4)
    ttk.Radiobutton(barra2, text="Resaltar", variable=al_arrastrar, value="resalte").pack(side="left")

    # ---- tercera barra: traducir
    from . import traducir as trad
    nombre_a_codigo = {v: k for k, v in trad.IDIOMAS.items()}
    nombres = sorted(trad.IDIOMAS.values())
    desde = tk.StringVar(value="Automático")
    hacia = tk.StringVar(value="Inglés")
    ver_trad = tk.BooleanVar(value=False)
    barra3 = ttk.Frame(raiz, padding=(6, 0, 6, 6))
    barra3.pack(fill="x")
    ttk.Label(barra3, text="Traducir de:").pack(side="left")
    ttk.Combobox(barra3, textvariable=desde, values=["Automático"] + nombres, state="readonly",
                 width=18).pack(side="left", padx=4)
    ttk.Label(barra3, text="a:").pack(side="left")
    ttk.Combobox(barra3, textvariable=hacia, values=nombres, state="readonly", width=18).pack(side="left", padx=4)
    motores = trad.motores_disponibles()
    motor_a_clave = {v: k for k, v in motores.items()}
    motor = tk.StringVar(value=motores["nllb"])
    ttk.Label(barra3, text="con:").pack(side="left")
    ttk.Combobox(barra3, textvariable=motor, values=list(motores.values()), state="readonly",
                 width=22).pack(side="left", padx=4)
    ttk.Button(barra3, text="Traducir imagen", command=lambda: traducir_gui()).pack(side="left")
    chk_trad = ttk.Checkbutton(barra3, text="Ver traducción", variable=ver_trad,
                               command=lambda: redibujar(), state="disabled")
    chk_trad.pack(side="left", padx=8)
    ttk.Label(barra3, foreground="#777",
              text="Se traduce en tu PC. La primera vez con cada idioma descarga su modelo.").pack(side="left")

    # ---- cuerpo
    cuerpo = ttk.PanedWindow(raiz, orient="horizontal")
    cuerpo.pack(fill="both", expand=True)
    lienzo = tk.Canvas(cuerpo, bg="#1e1e1e", highlightthickness=0, cursor="crosshair")
    cuerpo.add(lienzo, weight=4)

    panel = ttk.Frame(cuerpo, padding=6)
    cuerpo.add(panel, weight=1)
    ttk.Label(panel, text="Zonas (doble clic = activar/desactivar)").pack(anchor="w")
    arbol = ttk.Treeview(panel, columns=("on", "tipo", "texto"), show="headings", selectmode="browse")
    for col, txt, ancho_col in (("on", "✓", 30), ("tipo", "Tipo", 140), ("texto", "Texto", 180)):
        arbol.heading(col, text=txt)
        arbol.column(col, width=int(ancho_col * dpi), minwidth=int(ancho_col * dpi) if col != "texto" else 50,
                     stretch=(col == "texto"), anchor="center" if col == "on" else "w")
    arbol.pack(fill="both", expand=True, pady=4)
    ttk.Label(panel, wraplength=int(340 * dpi), foreground="#555", justify="left", text=(
        "• Escribe arriba lo que quieras resaltar y pulsa Enter.\n"
        "• Arrastra en una zona vacía para tapar o resaltar a mano (elige arriba qué hace).\n"
        "• Clic = seleccionar · doble clic = activar/desactivar.\n"
        "• Arrastra una caja para moverla; desde su esquina inferior derecha, para cambiar su tamaño.\n"
        "• Supr o clic derecho = borrar.\n"
        "• Con un resaltado seleccionado, Estilo y Color le cambian a él.\n"
        "• Discontinuo = desactivado.\n"
        "• 'negro' es lo más seguro: pixelado y desenfoque a veces se pueden revertir."
    )).pack(anchor="w", pady=(4, 0))

    ttk.Label(raiz, textvariable=info, padding=(8, 4), relief="sunken", anchor="w").pack(fill="x", side="bottom")

    # ---- lista y dibujo
    def descripcion(c):
        return f"✎ {c.estilo} · {c.color}" if c.clase == "resalte" else c.tipo

    def refrescar_lista(seleccion=None):
        arbol.delete(*arbol.get_children())
        for i, c in enumerate(estado["cajas"]):
            arbol.insert("", "end", iid=str(i), values=("☑" if c.activa else "☐", descripcion(c), c.texto))
        if seleccion is not None and 0 <= seleccion < len(estado["cajas"]):
            arbol.selection_set(str(seleccion))
            arbol.see(str(seleccion))

    def seleccionada():
        sel = arbol.selection()
        return int(sel[0]) if sel else None

    def redibujar(*_):
        lienzo.delete("all")
        img = estado["img"]
        if img is None:
            lienzo.create_text(lienzo.winfo_width() // 2, lienzo.winfo_height() // 2, fill="#888",
                               font=("Segoe UI", 14), text="Haz una captura (Win+Shift+S) y pulsa Ctrl+V aquí")
            return
        w, h = max(lienzo.winfo_width(), 50), max(lienzo.winfo_height(), 50)
        esc = min(w / img.width, h / img.height, 1.0)
        estado["escala"] = esc
        vista = aplicar(img, estado["cajas"], modo.get(), base_actual(), rehechas_actuales())
        if esc != 1.0:
            vista = vista.resize((int(img.width * esc), int(img.height * esc)), Image.LANCZOS)
        estado["tk"] = ImageTk.PhotoImage(vista)
        lienzo.create_image(0, 0, image=estado["tk"], anchor="nw")
        sel = seleccionada()
        asa = 5 * dpi
        for i, c in enumerate(estado["cajas"]):
            coords = (c.x0 * esc, c.y0 * esc, c.x1 * esc, c.y1 * esc)
            if i == sel:
                lienzo.create_rectangle(*coords, outline="#00c8ff", width=2)
                lienzo.create_rectangle(coords[2] - asa, coords[3] - asa, coords[2] + asa, coords[3] + asa,
                                        fill="#00c8ff", outline="white")
            elif not c.activa:
                color = "#ff4040" if c.clase == "censura" else "#9aa0a6"
                lienzo.create_rectangle(*coords, outline=color, width=2, dash=(4, 3))

    # ---- carga y análisis
    def cargar(img, origen=None, conservar=False):
        if estado["ocupado"]:
            return
        previas = [c for c in estado["cajas"] if c.tipo == "Manual" or c.clase == "resalte"] if conservar else []
        estado.update(img=img, origen=origen, cajas=[], lineas=[], ocupado=True, trad=None)
        ver_trad.set(False)
        chk_trad.config(state="disabled")
        refrescar_lista()
        redibujar()
        info.set("Analizando texto… (la primera vez tarda unos segundos)")
        raiz.config(cursor="watch")

        def trabajo():
            try:
                cajas, lineas = analizar(img)
                err = None
            except Exception as e:
                cajas, lineas, err = [], [], e
            raiz.after(0, lambda: terminado(cajas + previas, lineas, err))

        threading.Thread(target=trabajo, daemon=True).start()

    def terminado(cajas, lineas, err):
        estado["ocupado"] = False
        raiz.config(cursor="")
        if err:
            info.set(f"Error en el OCR: {err}")
            return
        estado["cajas"], estado["lineas"] = cajas, lineas
        refrescar_lista()
        redibujar()
        censuras = [c for c in cajas if c.clase == "censura" and c.tipo != "Manual"]
        tipos = sorted({c.tipo for c in censuras})
        info.set(f"{len(censuras)} dato(s) censurado(s): {', '.join(tipos)}. Revisa y pulsa Ctrl+C para copiar."
                 if censuras else "No se ha detectado nada sensible. Revisa a ojo y tapa a mano lo que haga falta.")

    # ---- resaltar
    def buscar_y_resaltar(*_):
        q = consulta.get().strip()
        if not q or estado["img"] is None:
            return
        if estado["ocupado"]:
            info.set("Espera a que termine el análisis de la imagen.")
            return
        img = estado["img"]
        lineas = estado["lineas"]
        if base_actual() is not None:  # viendo la traducción: buscar en el texto traducido
            lineas = estado["trad"].lineas
        nuevas, aprox = resaltar(lineas, q, img.width, img.height, estilo_res.get(), color_res.get())
        existentes = {(c.x0, c.y0, c.x1, c.y1) for c in estado["cajas"] if c.clase == "resalte"}
        nuevas = [c for c in nuevas if (c.x0, c.y0, c.x1, c.y1) not in existentes]
        if not nuevas:
            info.set(f"No he encontrado «{q}» en la imagen (o ya estaba resaltado).")
            return
        estado["cajas"].extend(nuevas)
        refrescar_lista(seleccion=len(estado["cajas"]) - 1)
        redibujar()
        extra = "  ⚠ búsqueda aproximada: revisa que sea lo que querías." if aprox else ""
        info.set(f"Resaltadas {len(nuevas)} coincidencia(s) de «{q}».{extra}")

    def cambiar_estilo_resalte(*_):
        i = seleccionada()
        if i is not None and estado["cajas"][i].clase == "resalte":
            estado["cajas"][i].estilo = estilo_res.get()
            estado["cajas"][i].color = color_res.get()
            refrescar_lista(seleccion=i)
            redibujar()

    def al_seleccionar(*_):
        i = seleccionada()
        if i is not None and estado["cajas"][i].clase == "resalte":
            estilo_res.set(estado["cajas"][i].estilo)
            color_res.set(estado["cajas"][i].color)
        redibujar()

    # ---- archivos
    def abrir():
        r = filedialog.askopenfilename(filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Todo", "*.*")])
        if r:
            cargar(Image.open(r), Path(r))

    def escribiendo():
        return isinstance(raiz.focus_get(), (tk.Entry, ttk.Entry))

    def pegar(*_):
        if escribiendo():
            return  # Ctrl+V dentro del cuadro de texto: pegar texto, no imagen
        img, origen = imagen_del_portapapeles()
        if img is None:
            info.set("No hay ninguna imagen en el portapapeles.")
        else:
            cargar(img, origen)

    def resultado():
        return aplicar(estado["img"], estado["cajas"], modo.get(), base_actual(), rehechas_actuales()) if estado["img"] else None

    # ---- traducir
    def rehechas_actuales():
        return estado["trad"].rehechas if base_actual() is not None else frozenset()

    def base_actual():
        if ver_trad.get() and estado.get("trad") and estado["img"] is not None:
            return estado["trad"].base_para(estado["img"], estado["lineas"], estado["cajas"])
        return None

    def traducir_gui():
        if estado["img"] is None:
            return
        if estado["ocupado"]:
            info.set("Espera a que termine lo que está haciendo.")
            return
        o = None if desde.get() == "Automático" else nombre_a_codigo[desde.get()]
        d = nombre_a_codigo[hacia.get()]
        estado["ocupado"] = True
        raiz.config(cursor="watch")
        info.set("Preparando la traducción…")
        img, lineas, cajas = estado["img"], estado["lineas"], list(estado["cajas"])
        clave_motor = motor_a_clave[motor.get()]

        def aviso(m):
            raiz.after(0, lambda: info.set(m))

        def trabajo():
            try:
                t, err = traducir_imagen(img, lineas, cajas, d, o, aviso, clave_motor), None
                t.motor = clave_motor
            except Exception as e:
                t, err = None, e
            raiz.after(0, lambda: fin_traduccion(t, err))

        threading.Thread(target=trabajo, daemon=True).start()

    def fin_traduccion(t, err):
        estado["ocupado"] = False
        raiz.config(cursor="")
        if err:
            info.set(f"No se pudo traducir: {err}")
            return
        estado["trad"] = t
        chk_trad.config(state="normal")
        ver_trad.set(True)
        redibujar()
        quien = f"NLLB · {trad.dispositivo_nllb()}" if t.motor == "nllb" else "Argos"
        pendiente = t.resumen_pendiente()
        info.set(f"Traducida de {trad.IDIOMAS[t.origen].lower()} a {trad.IDIOMAS[t.destino].lower()} ({quien}) ✔  "
                 + (f"⚠ {pendiente}." if pendiente else
                    "Desmarca «Ver traducción» para ver el original. Los datos censurados siguen tapados."))

    def copiar(*_):
        if escribiendo():
            return
        img = resultado()
        if img is None:
            return
        copiar_al_portapapeles(img)
        info.set("Copiada al portapapeles ✔  Ya puedes pegarla en X (Ctrl+V).")

    def guardar(*_):
        img = resultado()
        if img is None:
            return
        sug = ruta_salida(estado["origen"])
        r = filedialog.asksaveasfilename(defaultextension=".png", initialdir=sug.parent, initialfile=sug.name,
                                         filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if r:
            img.save(r)
            info.set(f"Guardada en {r} (sin metadatos).")

    def guardar_rapido(*_):
        img = resultado()
        if img is None:
            return
        destino = ruta_rapida(estado["origen"])
        img.save(destino)
        info.set(f"Guardada en imagenes\\{destino.name} ✔ (sin metadatos)")

    def abrir_carpeta():
        os.startfile(rutas.carpeta_imagenes())

    def cambiar_carpeta():
        r = filedialog.askdirectory(title="Carpeta para «Guardar en Imágenes»",
                                    initialdir=rutas.carpeta_imagenes())
        if r:
            rutas.guardar_config(carpeta_imagenes=r)
            info.set(f"Ctrl+S guardará a partir de ahora en {r}")

    def abrir_palabras():
        os.startfile(rutas.asegurar_palabras())
        if estado["img"] is not None and messagebox.askyesno(
                "Palabras propias", "Cuando guardes el archivo, ¿quieres volver a analizar la imagen?\n"
                                    "(Pulsa Sí después de guardarlo)"):
            cargar(estado["img"], estado["origen"], conservar=True)

    # ---- ratón: crear, seleccionar, mover, redimensionar
    def objetivo(ev):
        """(índice, "redim"|"mover") de la caja bajo el ratón, o (None, None)."""
        esc = estado["escala"] or 1
        margen = 8 * dpi
        cajas = estado["cajas"]
        orden = list(reversed(range(len(cajas))))
        sel = seleccionada()
        if sel is not None:  # la seleccionada tiene prioridad
            orden.remove(sel)
            orden.insert(0, sel)
        for i in orden:
            c = cajas[i]
            if abs(ev.x - c.x1 * esc) <= margen and abs(ev.y - c.y1 * esc) <= margen:
                return i, "redim"
        for i in orden:
            if cajas[i].contiene(ev.x / esc, ev.y / esc):
                return i, "mover"
        return None, None

    def press(ev):
        lienzo.focus_set()
        if estado["img"] is None:
            return
        i, accion = objetivo(ev)
        if i is None:
            estado["accion"] = {"tipo": "nueva", "x": ev.x, "y": ev.y}
            return
        c = estado["cajas"][i]
        refrescar_lista(seleccion=i)
        estado["accion"] = {"tipo": accion, "i": i, "x": ev.x, "y": ev.y,
                            "orig": (c.x0, c.y0, c.x1, c.y1), "movido": False}

    def drag(ev):
        a = estado["accion"]
        if not a or estado["img"] is None:
            return
        if a["tipo"] == "nueva":
            if estado["rect_temp"]:
                lienzo.delete(estado["rect_temp"])
            color = "#00c8ff" if al_arrastrar.get() == "censura" else COLORES.get(color_res.get(), "#FFD400")
            estado["rect_temp"] = lienzo.create_rectangle(a["x"], a["y"], ev.x, ev.y, outline=color, width=2)
            return
        if not a["movido"] and abs(ev.x - a["x"]) < 4 and abs(ev.y - a["y"]) < 4:
            return
        a["movido"] = True
        esc = estado["escala"] or 1
        dx, dy = (ev.x - a["x"]) / esc, (ev.y - a["y"]) / esc
        x0, y0, x1, y1 = a["orig"]
        W, H = estado["img"].size
        c = estado["cajas"][a["i"]]
        if a["tipo"] == "mover":
            dx = max(-x0, min(W - x1, dx))
            dy = max(-y0, min(H - y1, dy))
            c.x0, c.y0, c.x1, c.y1 = int(x0 + dx), int(y0 + dy), int(x1 + dx), int(y1 + dy)
        else:
            c.x1 = int(min(W, max(x0 + 4, x1 + dx)))
            c.y1 = int(min(H, max(y0 + 4, y1 + dy)))
        redibujar()

    def release(ev):
        a = estado["accion"]
        estado["accion"] = None
        if estado["rect_temp"]:
            lienzo.delete(estado["rect_temp"])
            estado["rect_temp"] = None
        if not a or estado["img"] is None:
            return
        if a["tipo"] != "nueva":
            redibujar()
            return
        if abs(ev.x - a["x"]) > 4 and abs(ev.y - a["y"]) > 4:
            esc = estado["escala"] or 1
            W, H = estado["img"].size
            x0, x1 = sorted((max(a["x"] / esc, 0), min(ev.x / esc, W)))
            y0, y1 = sorted((max(a["y"] / esc, 0), min(ev.y / esc, H)))
            if al_arrastrar.get() == "censura":
                nueva = Caja("Manual", "(zona a mano)", int(x0), int(y0), int(x1), int(y1))
            else:
                nueva = Caja("Resaltado", "(zona a mano)", int(x0), int(y0), int(x1), int(y1),
                             clase="resalte", estilo=estilo_res.get(), color=color_res.get())
            estado["cajas"].append(nueva)
            refrescar_lista(seleccion=len(estado["cajas"]) - 1)
        else:
            arbol.selection_set(())
        redibujar()

    def doble_click(ev):
        i, _ = objetivo(ev)
        if i is not None:
            estado["cajas"][i].activa = not estado["cajas"][i].activa
            refrescar_lista(seleccion=i)
            redibujar()

    def borrar(i):
        if i is not None:
            del estado["cajas"][i]
            refrescar_lista()
            redibujar()

    def click_derecho(ev):
        borrar(objetivo(ev)[0])

    def tecla_suprimir(*_):
        if not escribiendo():
            borrar(seleccionada())

    def mover_raton(ev):
        if estado["img"] is None or estado["accion"]:
            return
        _, accion = objetivo(ev)
        lienzo.config(cursor={"redim": "size_nw_se", "mover": "fleur"}.get(accion, "crosshair"))

    def alternar_lista(*_):
        i = seleccionada()
        if i is not None:
            estado["cajas"][i].activa = not estado["cajas"][i].activa
            refrescar_lista(seleccion=i)
            redibujar()

    lienzo.bind("<ButtonPress-1>", press)
    lienzo.bind("<B1-Motion>", drag)
    lienzo.bind("<ButtonRelease-1>", release)
    lienzo.bind("<Double-1>", doble_click)
    lienzo.bind("<Button-3>", click_derecho)
    lienzo.bind("<Motion>", mover_raton)
    lienzo.bind("<Configure>", redibujar)
    arbol.bind("<Double-1>", alternar_lista)
    arbol.bind("<space>", alternar_lista)
    arbol.bind("<<TreeviewSelect>>", al_seleccionar)
    entrada.bind("<Return>", buscar_y_resaltar)
    c_estilo.bind("<<ComboboxSelected>>", cambiar_estilo_resalte)
    c_color.bind("<<ComboboxSelected>>", cambiar_estilo_resalte)
    raiz.bind("<Control-v>", pegar)
    raiz.bind("<Control-c>", copiar)
    raiz.bind("<Control-s>", guardar_rapido)
    raiz.bind("<Control-S>", guardar)  # Ctrl+Shift+S
    raiz.bind("<Control-o>", lambda e: abrir())
    raiz.bind("<Delete>", tecla_suprimir)

    def inicio():
        if ruta_inicial:
            cargar(Image.open(ruta_inicial), ruta_inicial)
        else:
            img, origen = imagen_del_portapapeles()
            if img is not None:
                cargar(img, origen)
        # Precargar el motor OCR en segundo plano para que la primera captura vaya rápida
        threading.Thread(target=motor_ocr, daemon=True).start()

    raiz.after(150, inicio)
    raiz.mainloop()


# --------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="Censura datos sensibles y resalta texto en capturas de pantalla.")
    ap.add_argument("imagen", nargs="?", type=Path)
    ap.add_argument("--auto", action="store_true", help="sin ventana: censura y guarda directamente")
    ap.add_argument("-o", "--salida", type=Path)
    ap.add_argument("--modo", choices=MODOS, default="negro")
    ap.add_argument("--resaltar", action="append", default=[], help="texto a resaltar (se puede repetir)")
    ap.add_argument("--estilo", choices=ESTILOS_RESALTE, default="subrayado")
    ap.add_argument("--color", choices=list(COLORES), default="amarillo")
    ap.add_argument("--traducir", metavar="IDIOMA", help="traducir la imagen a este idioma (es, en, fr, ja...)")
    ap.add_argument("--desde", metavar="IDIOMA", help="idioma original (por defecto se detecta solo)")
    ap.add_argument("--motor", choices=["nllb", "argos"], default="nllb", help="motor de traducción")
    ap.add_argument("--copiar", action="store_true", help="(con --auto) copia también al portapapeles")
    args = ap.parse_args()

    # Con doble clic (pythonw) no hay consola: evitar que alguna librería falle al escribir en ella
    import os
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    if not args.auto:
        gui(args.imagen)
        return

    if args.imagen:
        img, origen = Image.open(args.imagen), args.imagen
    else:
        img, origen = imagen_del_portapapeles()
        if img is None:
            sys.exit("No hay imagen: pasa una ruta o copia una captura al portapapeles.")
    cajas, lineas = analizar(img)
    base, lineas_busqueda = None, lineas
    if args.traducir:
        t = traducir_imagen(img, lineas, cajas, args.traducir, args.desde, motor=args.motor)
        base = t.base_para(img, lineas, cajas)
        lineas_busqueda = t.lineas
        print(f"  Traducida de {t.origen} a {t.destino}")
        for motivo, frases in t.informe.items():
            for f in frases:
                print(f"  Sin traducir ({'no fiable' if motivo == 'dudosas' else 'código'}): {f}")
    for q in args.resaltar:
        nuevas, aprox = resaltar(lineas_busqueda, q, img.width, img.height, args.estilo, args.color)
        cajas += nuevas
        print(f"  Resaltar «{q}»: {len(nuevas)} coincidencia(s){' (aproximada)' if aprox else ''}")
    out = aplicar(img, cajas, args.modo, base, t.rehechas if args.traducir else frozenset())
    destino = args.salida or ruta_salida(origen)
    out.save(destino)
    for c in cajas:
        if c.clase == "censura":
            print(f"  [{c.tipo}] {c.texto}")
    print(f"{sum(c.clase == 'censura' for c in cajas)} dato(s) censurado(s) -> {destino}")
    if args.copiar:
        copiar_al_portapapeles(out)
        print("Copiada al portapapeles.")


if __name__ == "__main__":
    main()
