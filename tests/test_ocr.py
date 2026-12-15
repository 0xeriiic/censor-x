"""Prueba de extremo a extremo: OCR (con los modelos incluidos) + censura."""
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from censor_x import app

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="usa fuentes de Windows")


@pytest.fixture(scope="module")
def captura():
    img = Image.new("RGB", (900, 120), "white")
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 26)
    d.text((20, 20), "Mi IP es 192.168.1.45 y mi DNI 12345678Z", fill="black", font=f)
    d.text((20, 70), "Correo: pepe.garcia@gmail.com", fill="black", font=f)
    return img


def test_ocr_y_censura(captura):
    cajas, lineas = app.analizar(captura)
    encontrados = {(c.tipo, c.texto) for c in cajas}
    assert {("IP", "192.168.1.45"), ("DNI", "12345678Z"), ("Email", "pepe.garcia@gmail.com")} <= encontrados

    resultado = np.array(app.aplicar(captura, cajas))
    for c in cajas:  # cada zona detectada queda tapada en negro
        assert resultado[c.y0 + 2:c.y1 - 2, c.x0 + 2:c.x1 - 2].max() == 0


def test_resaltar(captura):
    _, lineas = app.analizar(captura)
    nuevas, aprox = app.resaltar(lineas, "correo", captura.width, captura.height)
    assert len(nuevas) == 1 and not aprox


def test_los_modelos_ocr_van_incluidos():
    from censor_x import rutas
    for nombre in ("PP-OCRv6_det_small.onnx", "PP-OCRv6_rec_small.onnx", "ch_ppocr_mobile_v2.0_cls_mobile.onnx"):
        assert (rutas.MODELOS_OCR / nombre).is_file()
