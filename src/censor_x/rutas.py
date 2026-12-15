"""Dónde guarda Censor-X cada cosa.

- Configuración y palabras propias:  %APPDATA%\\Censor-X
- Modelos descargados (NLLB):        %LOCALAPPDATA%\\Censor-X\\modelos
- Imágenes con "Guardar rápido":     Imágenes\\Censor-X (se puede cambiar desde la app)
- Modelos del OCR:                   incluidos en el propio paquete (no se descargan)
"""
import json
import os
from pathlib import Path

NOMBRE = "Censor-X"

CONFIG_DIR = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / NOMBRE
DATOS_DIR = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / NOMBRE

CONFIG = CONFIG_DIR / "config.json"
PALABRAS = CONFIG_DIR / "palabras_propias.txt"
MODELOS = DATOS_DIR / "modelos"
MODELOS_OCR = Path(__file__).resolve().parent / "modelos_ocr"

CABECERA_PALABRAS = (
    "# Palabras propias: una palabra o frase por línea. Se censurarán SIEMPRE.\n"
    "# Ideal para tu nombre real, apellidos, nombre del pueblo, empresa, nombre del wifi, etc.\n"
    "# Las líneas que empiezan por # se ignoran.\n"
)


def leer_config() -> dict:
    try:
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def guardar_config(**cambios):
    datos = leer_config()
    datos.update(cambios)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")


def _carpeta_imagenes_windows() -> Path:
    """La carpeta Imágenes real del usuario (aunque esté movida a OneDrive u otro disco)."""
    try:
        import ctypes
        from ctypes import wintypes
        import uuid

        class GUID(ctypes.Structure):
            _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD),
                        ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8)]

        u = uuid.UUID("{33E28130-4E1E-4676-835A-98395C3BC3BB}")  # FOLDERID_Pictures
        guid = GUID(u.fields[0], u.fields[1], u.fields[2], (ctypes.c_ubyte * 8)(*u.bytes[8:]))
        ruta = ctypes.c_wchar_p()
        if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(ruta)) == 0:
            resultado = Path(ruta.value)
            ctypes.windll.ole32.CoTaskMemFree(ruta)
            return resultado
    except Exception:
        pass
    return Path.home() / "Pictures"


def carpeta_imagenes() -> Path:
    elegida = leer_config().get("carpeta_imagenes")
    carpeta = Path(elegida) if elegida else _carpeta_imagenes_windows() / NOMBRE
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta


def asegurar_palabras() -> Path:
    if not PALABRAS.exists():
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        PALABRAS.write_text(CABECERA_PALABRAS, encoding="utf-8")
    return PALABRAS
