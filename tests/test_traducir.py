"""Pruebas de la preparación del texto para traducir (sin descargar el modelo NLLB)."""
from censor_x import traducir as t
from censor_x.app import Caja, Linea


def linea(texto, y=0):
    """Línea de OCR falsa: una caja por palabra, 10 px por carácter."""
    trozos, pos = [], 0
    for palabra in texto.split(" "):
        trozos.append((pos, pos + len(palabra), (pos * 10, y, (pos + len(palabra)) * 10, y + 20)))
        pos += len(palabra) + 1
    return Linea(texto, trozos)


def test_datos_censurados_no_llegan_al_traductor():
    texto = "Mi correo es pepe@gmail.com y mi IP 10.0.0.1"
    l = linea(texto)
    cajas = [Caja("Email", "pepe@gmail.com", 0, 0, 1, 1, linea=0, ini=13, fin=27),
             Caja("IP", "10.0.0.1", 0, 0, 1, 1, linea=0, ini=36, fin=44)]
    (bloque,) = t.preparar([l], cajas)
    assert "pepe@gmail.com" not in bloque.texto and "10.0.0.1" not in bloque.texto
    assert t.MARCA.findall(bloque.texto) == ["1", "2"]


def test_rutas_y_usuarios_se_protegen_y_no_son_codigo():
    texto = r"Se instaló en C:\Users\pepito\AppData\Local\OB\, la carpeta de @pepe_dev."
    ini = texto.index("pepito")
    cajas = [Caja("Ruta de usuario", "pepito", 0, 0, 1, 1, linea=0, ini=ini, fin=ini + 6)]
    (bloque,) = t.preparar([linea(texto)], cajas)
    assert "pepito" not in bloque.texto and "C:\\" not in bloque.texto and "@pepe_dev" not in bloque.texto
    assert not bloque.mono  # una frase normal con una ruta NO es código
    # La ruta protegida recuerda que dentro hay un dato censurado
    ruta = next(m for m in bloque.marcas.values() if m[1].startswith("C:\\"))
    assert ruta[0] is None and len(ruta[2]) == 1


def test_codigo_no_se_traduce():
    (bloque,) = t.preparar([linea("API_KEY=abc token=xyz")], [])
    assert bloque.mono


def test_es_fiable():
    assert t.es_fiable("Contraseña: X3X", "Password: X3X", "en")
    assert not t.es_fiable("Pepe García X1X·2 h", "I'm sorry to hear that.", "en")  # pierde marcador y cifra
    assert not t.es_fiable("Servidor en el puerto 8080", "Server on the port", "en")  # pierde una cifra


def test_reponer_marcas_al_final():
    original = "Os dejo el hilo con todo lo que he aprendido: X2X"
    assert t.reponer_marcas(original, "I'll leave you the thread:").endswith("X2X")
