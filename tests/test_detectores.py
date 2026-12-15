import pytest

from censor_x import detectores as det


def tipos(texto):
    return {(h[0], h[3]) for h in det.buscar(texto, det.DETECTORES)}


@pytest.mark.parametrize("texto, tipo, dato", [
    ("Escríbeme a laura.mtz92@hotmail.es mañana", "Email", "laura.mtz92@hotmail.es"),
    ("Mi IP es 192.168.1.37 en casa", "IP", "192.168.1.37"),
    ("enlace fe80::1c4a:9b2e:7f10:aa21 local", "IPv6", "fe80::1c4a:9b2e:7f10:aa21"),
    ("MAC 3C-52-82-AB-19-F0", "MAC", "3C-52-82-AB-19-F0"),
    ("Mi DNI es 45879632K, gracias", "DNI", "45879632K"),
    ("NIE X1234567L", "NIE", "X1234567L"),
    ("llámame al 655 12 34 89", "Teléfono", "655 12 34 89"),
    ("IBAN ES76 2077 0024 0031 0257 5766", "IBAN", "ES76 2077 0024 0031 0257 5766"),
    ("Tarjeta 4111 1111 1111 1111", "Tarjeta", "4111 1111 1111 1111"),
    ("contraseña: hunter2", "Contraseña/token", "hunter2"),
    ("PS C:\\Users\\pepito\\Desktop>", "Ruta de usuario", "pepito"),
    ("token ghp_a1B2c3D4e5F6g7H8i9J0kLmNoPqRsT", "Clave API", "ghp_a1B2c3D4e5F6g7H8i9J0kLmNoPqRsT"),
])
def test_detecta(texto, tipo, dato):
    assert (tipo, dato) in tipos(texto)


@pytest.mark.parametrize("texto", [
    "Versión 2.3.1 lanzada hoy a las 12:30",
    "3 de cada 4 usuarios contentos",
    "Tarjeta 4111 1111 1111 1112",  # no pasa el algoritmo de Luhn
])
def test_no_hay_falsos_positivos(texto):
    assert tipos(texto) == set()


def test_palabras_propias(tmp_path):
    f = tmp_path / "palabras.txt"
    f.write_text("# comentario\nPepito Pérez\n", encoding="utf-8")
    propios = det.cargar_palabras_propias(f)
    assert {h[3] for h in det.buscar("hola, soy pepito pérez", propios)} == {"pepito pérez"}
