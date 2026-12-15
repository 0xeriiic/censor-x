"""Censor-X: censura, resalta y traduce capturas de pantalla antes de publicarlas. Todo en local."""
try:
    from importlib.metadata import version

    __version__ = version("censor-x-app")
except Exception:  # ejecutando desde el código sin instalar
    __version__ = "0.0.0-dev"
