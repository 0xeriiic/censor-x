from censor_x import buscar_texto as bt


def test_exacta_sin_tildes_ni_mayusculas():
    texto = "Versión 2.3.1 lanzada hoy"
    tramos, aprox = bt.buscar(texto, "version")
    assert not aprox and [texto[a:b] for a, b in tramos] == ["Versión"]


def test_palabra_corta_no_dentro_de_otras():
    tramos, _ = bt.buscar("Tendencia en España", "IA")
    assert tramos == []


def test_aproximada_por_errores_del_ocr():
    texto = "3 de cada 4 usuarios contentos"
    tramos, aprox = bt.buscar(texto, "usuarios contentoss")
    assert aprox and [texto[a:b] for a, b in tramos] == ["usuarios contentos"]


def test_normalizar_mantiene_posiciones():
    s = "Ñandú Éxito ﬁn"
    assert len(bt.normalizar(s)) == len(s)
