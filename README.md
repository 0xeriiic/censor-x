# Censor-X

**Censura datos sensibles, resalta texto y traduce capturas de pantalla antes de publicarlas. Todo en tu PC: las imágenes nunca salen de tu ordenador.**

Haces una captura, la pegas en Censor-X y te tapa automáticamente lo que no deberías publicar:
IPs, DNI/NIE, correos, teléfonos, IBAN, tarjetas, contraseñas y tokens, tu usuario en rutas
como `C:\Users\tu-nombre\…`, coordenadas, direcciones, matrículas… y cualquier palabra que añadas tú.

> Windows 10/11. Interfaz en español.

## Qué hace

- **Censura automática** con OCR local: negro, pixelado o desenfoque. Puedes activar/desactivar cada caja,
  moverla, cambiarle el tamaño o dibujar las tuyas.
- **Palabras propias**: tu nombre, tu pueblo, tu empresa… se censuran siempre.
- **Resaltar texto**: escribes lo que quieres destacar y lo subraya, lo marca con fosforito o lo enmarca.
- **Traducir la captura** a unos 50 idiomas con el modelo NLLB-200 de Meta, redibujando el texto en
  su sitio. Los datos censurados **nunca** pasan por el traductor.
- Copia el resultado al portapapeles (Ctrl+C) o guárdalo en un clic (Ctrl+S). Las imágenes se guardan sin metadatos.

## Instalación

Necesitas [**uv**](https://docs.astral.sh/uv/), un instalador de programas de Python que además
descarga Python por ti si no lo tienes. En PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Cierra y vuelve a abrir la terminal, e instala Censor-X:

```powershell
uv tool install censor-x-app
```

**¿Tienes una gráfica NVIDIA?** Instálalo así y traducirá varias veces más rápido:

```powershell
uv tool install "censor-x-app[gpu]"
```

<details>
<summary>Otras formas de instalarlo</summary>

```powershell
# Con pipx
pipx install censor-x-app

# La última versión directamente desde GitHub
uv tool install git+https://github.com/0xeriiic/censor-x

# Con el motor de traducción alternativo Argos (más ligero, peor calidad; ocupa bastante más)
uv tool install "censor-x-app[argos]"
```
</details>

### Actualizar y desinstalar

```powershell
uv tool upgrade censor-x-app
uv tool uninstall censor-x-app
```

Al desinstalar quedan tus datos (ver [Dónde guarda las cosas](#dónde-guarda-las-cosas)); bórralos a mano si quieres.

## Uso

```powershell
censor-x                 # abre la ventana (si tienes una imagen copiada, la carga sola)
censor-x captura.png     # abre la ventana con esa imagen
```

Para abrirlo sin terminal, crea un acceso directo a `censor-x-gui` (está en `%USERPROFILE%\.local\bin`).

**Atajos:** Ctrl+V pegar · Ctrl+O abrir · Ctrl+C copiar resultado · Ctrl+S guardar en Imágenes ·
Ctrl+Mayús+S guardar como · Supr borrar caja seleccionada ·
doble clic activar/desactivar una caja · arrastrar en una zona vacía para tapar a mano.

### Sin ventana (línea de comandos)

```powershell
censor-x captura.png --auto                       # guarda captura_censurada.png
censor-x captura.png --auto --modo pixelado -o publicar.png
censor-x captura.png --auto --resaltar "lo importante" --estilo fosforito
censor-x captura.png --auto --traducir en          # traduce al inglés
censor-x captura.png --auto --copiar               # deja el resultado en el portapapeles
censor-x --help
```

## Privacidad

- **Las imágenes nunca salen de tu PC.** El OCR, la censura y la traducción se hacen en local.
- **Única conexión a internet:** la primera vez que traduces, descarga el modelo NLLB (≈1,4 GB) de
  [Hugging Face](https://huggingface.co/OpenNMT/nllb-200-distilled-1.3B-ct2-int8), en una versión fija,
  con la telemetría desactivada. No envía nada tuyo. Si nunca traduces, nunca se conecta.
- **Compruébalo tú:** después de esa primera descarga, desconecta el wifi. Todo sigue funcionando igual.
- Los modelos del OCR vienen dentro del paquete, así que el OCR no descarga nada.
- Sin cuentas, sin analíticas, sin publicidad.

> ⚠️ El OCR puede fallar con letra muy pequeña, borrosa o decorativa. **Revisa siempre la imagen antes de publicarla.**

## Dónde guarda las cosas

| Qué | Dónde |
|---|---|
| Imágenes con «Guardar en Imágenes» | `Imágenes\Censor-X` (cámbialo con el botón «Cambiar…») |
| Palabras propias y configuración | `%APPDATA%\Censor-X` |
| Modelo de traducción descargado | `%LOCALAPPDATA%\Censor-X\modelos` |

## Desarrollo

```powershell
git clone https://github.com/0xeriiic/censor-x
cd censor-x
uv run --group dev pytest         # pruebas
uv run censor-x                   # ejecutar desde el código
```

## Licencias

- **Censor-X:** [MIT](LICENSE).
- **Modelos de OCR** (PaddleOCR, vía [RapidOCR](https://github.com/RapidAI/RapidOCR)): Apache 2.0, incluidos en el paquete.
- **NLLB-200** (Meta): [CC-BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), **solo uso no comercial**.
  No va incluido en el paquete: cada usuario lo descarga al traducir por primera vez.
