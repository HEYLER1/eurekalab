# EurekaLab: baseline inicial de TEXTRON

Fecha de trabajo: 2026-12-01 (America/Lima).

El punto de entrada es `run_baseline.py`. Prepara copias RGB de las imágenes,
ejecuta las ocho funciones de etiquetado originales y CAGE, exporta cajas y
guarda un registro JSON. Los datos y resultados anteriores se conservan.

## Ejecutar

Desde la raíz de este repositorio, con el entorno existente:

```bash
.venv/bin/python run_baseline.py --limit 1
```

Para procesar ambas imágenes locales:

```bash
.venv/bin/python run_baseline.py
```

Para una colección propia con anotaciones independientes:

```bash
.venv/bin/python run_baseline.py --input-dir /ruta/images --ground-truth-dir /ruta/txt
```

Cada imagen debe tener una anotación con el mismo nombre base: `0001.jpg` y
`0001.txt`. Cada fila GT debe contener `text x y ancho alto`, con coordenadas
absolutas; un archivo vacío significa una página anotada sin palabras. Un archivo
GT ausente es un error, no una página negativa. Sin `--ground-truth-dir`, las
métricas se guardan como `null`.

Las ejecuciones se guardan en `results/baseline/<id>/`. El ID se genera
automáticamente o se indica con `--run-id`; un ID existente se rechaza.

Archivos principales de cada ejecución:

- `run.json`: entradas y hashes, parámetros, configuración, entorno, duración,
  estado, predicciones y métricas cuando corresponden.
- `inference.log`: salida completa del proceso, incluidos fallos.
- `input/images/` y `input/txt/`: copias de entradas utilizadas; el canal alfa se
  compone sobre blanco sin cambiar resolución ni geometría.
- `params/cage.pkl`: copia del checkpoint CAGE utilizado.
- `output/txt/devanagari/`: cajas `text confianza x y ancho alto`.
- `output/predictions/devanagari/`: imágenes con las detecciones dibujadas.
- `output/coco_output.json`: exportación de cajas con IDs únicos.
- `model_info.json`: arquitecturas, dispositivo y fuentes declaradas por docTR.

`devanagari` es el nombre heredado de la configuración de salida, incluso cuando
se procesan los documentos locales; no identifica el idioma de esos documentos.

## Pruebas técnicas observadas

| Ejecución | Entradas | Cajas detectadas | Resultado |
| --- | --- | --- | --- |
| `mvp0-first-attempt` | `acta.png` | 457 | Terminó con exit 0 |
| `mvp0-local-two` | `acta.png`, `oficio.png` | 457 y 414 | Terminó con exit 0 |

Las cajas de `acta.png` fueron idénticas entre ambas ejecuciones, con SHA-256
`138efe6bfaff5e7044898d0a628806eb9d79edd876d885b141f74d2e5eb14456`.
Esta comprobación muestra estabilidad de esa inferencia y configuración; no
estima variabilidad de entrenamiento ni precisión de detección.

Los dos documentos locales carecen de GT, por lo que sus métricas permanecen
ausentes. El número de cajas no es una medida de calidad.

## Subconjunto anotado de los autores

Se descargaron `0001.jpg`, `0002.jpg` y `0003.jpg` y sus anotaciones del
[dataset oficial](https://huggingface.co/datasets/badrivishalk/TEXTRON_INDIC_DATASETS),
revisión `e62c7e5b264b021ab74be0e31c34e8241d80ea81`.

Ruta remota: `TEXTRON_INDIC_DATASETS/Handwritten/PhDIndic11_Devanagari/`.
Selección: los tres primeros nombres en orden lexicográfico, fijados antes de
inferir. Las anotaciones originales contienen 127, 145 y 101 palabras,
respectivamente. No se modificaron ni se usaron para ajustar parámetros.

Las descargas están en `data/eurekalab/textron-devanagari-3/`. Su `manifest.json`
guarda revisión, nombres, URLs fijadas y SHA-256 de cada archivo. La ejecución se
preparó con:

```bash
.venv/bin/python run_baseline.py --input-dir data/eurekalab/textron-devanagari-3/images --ground-truth-dir data/eurekalab/textron-devanagari-3/txt --run-id mvp0-devanagari-three
```

La ejecución `mvp0-devanagari-three` terminó con código de salida 0 en 120,15 s.

| Métrica | Resultado |
| --- | --- |
| Páginas evaluadas | 3 |
| Palabras anotadas | 373 |
| Cajas predichas | 389 |
| Verdaderos positivos (TP) | 347 |
| Falsos positivos (FP) | 42 |
| Falsos negativos (FN) | 26 |
| Precision | 89,20 % |
| Recall | 93,03 % |
| F1 | 91,08 % |

Estos valores proceden de anotaciones reales y predicciones de TEXTRON. El
registro local íntegro está en `results/baseline/mvp0-devanagari-three/run.json`;
un resumen público y el manifiesto de procedencia se conservan en
`benchmarks/devanagari-three.json`. No se incluye ningún documento personal en
ese resumen.

## Parámetros y entorno

- Python 3.11.15 del entorno `.venv`; el Python general del sistema no tiene
  estas dependencias.
- CPU; semilla 0; una hebra PyTorch.
- docTR 1.1.0: detector explícito `db_resnet50` y reconocedor `crnn_vgg16_bn`.
- Tesseract 5.5.3 ubicado en `.venv/native/bin/tesseract`.
- Las guías de calidad, el orden de las ocho funciones y los parámetros
  geométricos se conservan y se registran en `run.json`.
- El submódulo SPEAR publicado se fija a
  `918e1bb5958a73a03b841a2a33929c86c72be377`, disponible en el repositorio
  original y asociado a su PR 20. Su subárbol de código `spear/` tiene el mismo
  hash Git `5e749a7b0343f38fddfa3be49d3742da52f5353b` que el commit local
  `c3c9ea36ad18f5fd8c823fe6d3d887db952589eb` utilizado en las mediciones.
  El código ejecutado es idéntico; cambia la referencia del historial para que
  una descarga nueva pueda obtenerlo. La copia de trabajo local se conserva.
- La inferencia exige un checkpoint; falla explícitamente si no existe.
- El análisis adicional de funciones se activa con `--analyze-lfs`; está
  desactivado en las primeras mediciones y no cambia las detecciones.

Se descargó por separado el
[checkpoint publicado por TEXTRON](https://github.com/IITB-LEAP-OCR/TEXTRON/releases/download/parameters/SAP_8LF_params.pkl)
y se verificó su identidad byte a byte con el archivo local: SHA-256
`6a64d6eb9a82e18a1127df5e37e034703a796b85d7993df211cda33a718cffe7`.
La evidencia se conserva en `.cache/textron-official/provenance.json`. El campo
genérico de procedencia del runner es conservador para admitir checkpoints
personalizados; esta verificación del archivo concreto queda documentada aquí.

Los pesos de docTR están en `.cache/doctr/`, son comprobados por la biblioteca
contra el hash del nombre y sus SHA-256 completos quedan en el registro. La
primera ejecución incluye tiempo de descarga; no se debe interpretar ese tiempo
como latencia del detector con caché preparada.

## Evaluación y alcance científico

Se usa una clase `text`, cajas absolutas `xywh`, emparejamiento Pascal VOC del
repositorio e IoU 0.5. Para empates de confianza se conserva el orden de filas.
Se conserva la convención de extremos inclusivos del evaluador de referencia.
Cada GT puede emparejarse una sola vez; las detecciones duplicadas cuentan como FP.
Se calculan las métricas globales sobre TP, FP y FN, sin promediar F1 por imagen.

La evaluación separada se puede ejecutar así:

```bash
.venv/bin/python metrics/pascalvoc.py -gt /ruta/gt -det /ruta/predicciones --output /ruta/informe-nuevo.json
```

El informe existente se rechaza; no se borran carpetas. Las opciones de gráficos
de la CLI heredada se sustituyeron por una salida JSON pequeña; se conservó el
emparejamiento del evaluador original.

Este baseline es una comprobación inicial en un subconjunto pequeño. No
reproduce las cifras del artículo ni permite afirmar rendimiento general: faltan
el conjunto completo y la correspondencia del protocolo y de todas las versiones
con las utilizadas por sus autores.

## Verificación del código

```bash
.venv/bin/python -m unittest discover -s tests -v
```

La suite completa contiene 31 pruebas y terminó sin fallos.

Las pruebas de orquestación sustituyen solo la inferencia costosa y no sirven
como evidencia de rendimiento. Las ejecuciones técnicas de la tabla superior
utilizan docTR, Tesseract, las funciones de etiquetado y CAGE reales.

Después de corregir los hallazgos de revisión se ejecutó
`mvp0-final-smoke`: terminó correctamente y las 457 cajas de `acta.png`
volvieron a coincidir byte a byte con la primera ejecución.

La revisión independiente encontró y se corrigieron fallos de cancelación con
SIGTERM, nombres con puntos en la CLI de evaluación, creación de salidas en la
inferencia rápida y persistencia del estado ante errores de lectura de caché.
Queda como mejora menor endurecer la captura de hashes si alguien modifica las
entradas mientras se están preparando; las entradas de estas mediciones se
mantuvieron estables.
