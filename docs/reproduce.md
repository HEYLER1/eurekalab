# Repetir el baseline desde una instalación nueva

Esta guía prepara las tres páginas públicas y las mismas versiones utilizadas
en el baseline inicial. El entorno fijado corresponde a **Apple Silicon, macOS
14 o posterior y Python 3.11.15**, con inferencia en CPU. Linux, Windows y GPU
necesitan su propia validación; el archivo de paquetes nativos es exclusivo de
macOS ARM64.

## 1. Obtener el código

Requisitos de preparación: Git, [uv](https://docs.astral.sh/uv/getting-started/installation/)
y [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html).
Se utilizan uv 0.12.3 y micromamba 2.9.0 en la verificación.

```bash
git clone --depth 1 --recurse-submodules --shallow-submodules https://github.com/HEYLER1/eurekalab.git
cd eurekalab
```

El submódulo SPEAR debe apuntar a
`918e1bb5958a73a03b841a2a33929c86c72be377`. No hace falta editarlo ni instalar
otro paquete llamado `spear` desde PyPI.

## 2. Preparar Python y Tesseract

```bash
uv venv --python 3.11.15
uv pip sync --python .venv/bin/python --require-hashes --system-certs requirements/macos-arm64-py311.txt
micromamba create --yes --root-prefix "$PWD/.cache/mamba" --prefix "$PWD/.venv/native" --file requirements/native-macos-arm64.explicit.txt
.venv/native/bin/tesseract --version
```

Se espera Tesseract **5.5.3** con Leptonica **1.87.0**. Sus dependencias nativas
están fijadas por URL y SHA-256 en el archivo explícito. El ejecutor encuentra
el binario y los datos de Tesseract dentro de `.venv/native` automáticamente.

El archivo de Python contiene el grafo completo con hashes; `uv pip sync`
instala sus versiones exactas. No se necesitan Jupyter ni las dependencias de
los notebooks para ejecutar este baseline. `requirements.txt` conserva las
dependencias directas; para reconstruir el bloqueo se usa:

```bash
MACOSX_DEPLOYMENT_TARGET=14.0 uv pip compile requirements.txt --constraint requirements/constraints-reference.txt --python-version 3.11 --python-platform aarch64-apple-darwin --generate-hashes --system-certs --output-file requirements/macos-arm64-py311.txt
```

El mínimo de macOS se indica explícitamente porque la rueda de PyTorch 2.14.0
para Apple Silicon requiere macOS 14. RapidFuzz se fija a 3.14.6, compatible con
docTR 1.1.0; el antiguo requisito 2.15.1 era incompatible con ese docTR.

## 3. Descargar y comprobar los archivos públicos

```bash
.venv/bin/python scripts/prepare_benchmark.py
```

Este paso recupera nueve archivos: tres imágenes, sus tres anotaciones,
el checkpoint CAGE oficial y los dos pesos de docTR. Sus fuentes y SHA-256
están en [el manifiesto](benchmarks/devanagari-three.json). Las imágenes y GT
se fijan a una revisión del dataset; todos los pesos se verifican con su hash
completo antes de publicarlos en la carpeta de destino.

Los pesos grandes se recuperan mediante solicitudes HTTP de hasta 4 MiB al
espejo oficial de docTR en GitHub. Cada respuesta debe corresponder al rango
pedido; el archivo completo todavía debe superar la comprobación SHA-256.

La preparación se puede repetir: comprueba los archivos existentes y evita
volver a descargarlos. Si uno tiene bytes distintos, se detiene y conserva ese
archivo. Una descarga incompleta no se presenta como un archivo terminado.
Los datos, modelos y resultados generados se mantienen fuera del repositorio.

## 4. Ejecutar pruebas y experimento

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python run_baseline.py --input-dir data/eurekalab/textron-devanagari-3/images --ground-truth-dir data/eurekalab/textron-devanagari-3/txt --params results/params/SAP_8LF_params.pkl --model-cache .cache/doctr --run-id clean-devanagari-three
```

Una ejecución posterior debe usar otro `--run-id`: los resultados existentes
se conservan. Las tres páginas ya estaban seleccionadas antes de inferir;
no se ajustan umbrales usando sus anotaciones.

La referencia esperada es TP **347**, FP **42**, FN **26**, con **389** cajas y
F1 **91,08 %** a IoU 0.5. Los SHA-256 de los archivos de predicciones son:

| Archivo | SHA-256 |
| --- | --- |
| `0001.txt` | `51614c4240a7a32c1399903b011db0d028a2b43eea6e5e21578cc6853c3ddf7e` |
| `0002.txt` | `499f986c6f9f2e084baecdd556a3492b77bcb0a8a361a6e2f9033ff7ffdd9fa1` |
| `0003.txt` | `11eefb3c86bf9cc08009b05b49559197bf37f2f0866211255fd35ba7c8f66af6` |

Se encuentran en
`results/baseline/clean-devanagari-three/output/txt/devanagari/`.
`run.json` conserva el estado, las métricas y la procedencia. La duración puede
variar; no se exige igualdad temporal.

## Alcance

La igualdad de tres páginas comprueba la repetición de esta configuración en
esta plataforma. No reproduce todo el artículo ni mide la capacidad de un
agente autónomo: la generación y evaluación de hipótesis sigue siendo una fase
posterior. Véase [el protocolo del baseline](baseline.md).

## Verificación observada el 3 de diciembre de 2026

Se preparó una copia independiente en macOS 26.4 ARM64, con un entorno Python
nuevo y Tesseract en su propio prefijo. Las **43 pruebas pasaron** y el benchmark
repitió **TP 347, FP 42, FN 26, F1 91,08 %**. Los tres archivos de predicciones
coincidieron byte a byte con la referencia. Las bibliotecas se importaron desde
el entorno nuevo; el entorno original no estuvo en su ruta de importación.

La red interrumpió los intentos de `git clone` y algunas transferencias grandes.
Por ello se obtuvo el archivo oficial de la revisión pública del proyecto y los
28 módulos Python necesarios de SPEAR, verificados contra sus hashes Git. El
árbol de archivos de la copia coincidió exactamente con el código probado. La
rueda oficial de PyTorch se recuperó por rangos, se comprobó su hash del bloqueo
y se instaló antes de sincronizar las dependencias restantes. Para Tesseract se
instalaron copias independientes desde distribuciones públicas ya almacenadas.
Estas alternativas validan el contenido y el entorno; el transporte de Git
queda sin verificar en esta red.

El preparador corregido también descargó y verificó los nueve archivos desde
cero en una segunda carpeta vacía. El [informe público de verificación](benchmarks/clean-install-macos-arm64.json)
registra plataforma, código probado, aislamiento, métricas y hashes, sin rutas
personales ni documentos privados.
