# EurekaLab: MVP 0 — ejecución y evaluación reproducible de TEXTRON

Fecha: 2026-12-01, America/Lima.

Estado: diseño aprobado por el usuario con «oky inicia» el 2026-12-01.
El diagnóstico indicado abajo ya se ejecutó; la implementación está en curso.

## Propósito

Establecer una referencia experimental fiable antes de incorporar el agente de
investigación de EurekaLab. Este primer trabajo debe permitir ejecutar TEXTRON,
conservar sus predicciones y medir detección de palabras contra anotaciones
independientes, con entradas y configuración identificables.

El objetivo acordado en la conversación es comenzar por el MVP 0 del informe
maestro. La estrategia de implementación de este documento es una propuesta de
Codex; no presupone decisiones adicionales del usuario.

## Diagnóstico ejecutado

Se revisaron el código, la configuración, el entorno existente y los archivos
locales. Se ejecutaron comprobaciones de importación y del evaluador; todavía
no se ejecutó el detector completo.

| Elemento | Evidencia observada |
| --- | --- |
| Código principal | TEXTRON, commit `98ba579585c38b68d9d2b7ecc89b79d25c801caa` |
| SPEAR instalado en el repositorio | Commit `c3c9ea36ad18f5fd8c823fe6d3d887db952589eb`; difiere del commit registrado por el repositorio principal |
| Cambios previos del usuario | `src/utils.py` tiene soporte añadido para imágenes RGBA y escala de grises; hay datos, notas y resultados sin seguimiento |
| Intérprete adecuado | `.venv/bin/python`, Python 3.11.15; el `python3` general es 3.14.7 y carece de estas dependencias |
| Importaciones comprobadas | PyTorch, OpenCV, docTR, NumPy, pandas, scikit-image, pytesseract, CAGE y etiquetado de SPEAR cargan correctamente |
| Versiones principales | torch 2.14.0, torchvision 0.29.0, NumPy 1.26.4, pandas 3.0.5, scipy 1.17.1, scikit-image 0.26.0, OpenCV 4.11.0.86, python-doctr 1.1.0 |
| Motor OCR nativo | `.venv/native/bin/tesseract --version` funciona: Tesseract 5.5.3; no está en el PATH general de esta sesión |
| Dispositivo reportado | CUDA y MPS no disponibles en esta ejecución; se propone empezar con CPU |
| Datos locales | Dos imágenes RGBA: `acta.png` (1240 × 1706) y `oficio.png` (1074 × 1510) |
| Anotaciones locales | La carpeta `txt/` del conjunto configurado está vacía; `GROUND_TRUTH_AVAILABLE=False` |
| Parámetros CAGE | Archivo legible con tensores `theta` y `pi` de tamaño `(2, 8)`, dos clases y ocho funciones de etiquetado, en CPU |
| Evaluación | `main.py` apunta a `./iou-results/pascalvoc.py`, que no existe; `metrics/pascalvoc.py --help` falla con `ModuleNotFoundError: No module named 'util'` |
| Compatibilidad pandas | `main.py` utiliza `DataFrame.append`; la clase instalada no dispone de ese método |
| Pesos docTR | No se encontraron archivos en sus ubicaciones de caché predeterminadas inspeccionadas; falta preparar y verificar los pesos requeridos |

SHA-256 de los parámetros CAGE locales:

`6a64d6eb9a82e18a1127df5e37e034703a796b85d7993df211cda33a718cffe7`

La carga y las dimensiones de estos parámetros no prueban su procedencia ni el
orden semántico de las ocho funciones. Se pueden usar para una prueba técnica,
pero su equivalencia con los parámetros publicados requiere verificación.

## Enfoques considerados

1. **Estabilizar esta copia con ajustes mínimos — recomendado.** Reutiliza el
   entorno, las funciones de etiquetado y los parámetros existentes. Cada ajuste
   de compatibilidad queda separado de cualquier cambio del método científico.
   Requiere documentar las diferencias locales y comprobar el evaluador.
2. **Preparar una copia histórica independiente.** Facilita contrastar versiones
   originales, pero exige reconstruir dependencias y datos. Se reserva para
   investigar diferencias con los resultados publicados después de lograr una
   ejecución técnica controlada.

Se propone el primer enfoque para este MVP, porque el entorno ya importa los
componentes necesarios y existen obstáculos concretos y acotados de ejecución.

## Alcance

### Incluido

- Conservar el estado previo del código, SPEAR, datos, notas y resultados.
- Utilizar el entorno Python existente y documentar sus versiones efectivas.
- Hacer explícitos el ejecutable Tesseract, el dispositivo, las rutas y los pesos.
- Corregir incompatibilidades que impiden ejecutar y evaluar, con comprobaciones
  dirigidas a los fallos reproducidos.
- Ejecutar primero una prueba técnica con una imagen local, después con ambas.
- Guardar salidas nuevas en una carpeta independiente para cada ejecución.
- Preparar una evaluación con imágenes y anotaciones reales del conjunto de los
  autores, si se puede obtener y verificar.
- Registrar predicciones, métricas cuando correspondan, configuración y duración.

### Fuera de esta etapa

La generación de hipótesis con LLM, RAG, búsquedas automáticas, entrenamiento de
LLM, cambios de arquitectura, optimización de hiperparámetros, interfaz web y
evaluación de la novedad de propuestas pertenecen a etapas posteriores.

## Dos resultados diferentes

### A. Prueba técnica local

Las dos imágenes locales sirven para verificar la cadena
imagen → funciones de etiquetado → CAGE → cajas de palabras.

Se conservarán las imágenes originales. La normalización necesaria de canales
debe mantener geometría y resolución; cualquier conversión se documentará.
El número de cajas y la duración son medidas de funcionamiento, no de precisión.
Sin anotaciones independientes, Precision, Recall y F1 permanecerán ausentes.

### B. Baseline cuantitativo

Se propone utilizar las imágenes y anotaciones Devanagari publicadas por los
autores. La configuración actual de ocho funciones y sus parámetros geométricos
corresponde a ese dominio en el artículo, pero los dos archivos locales no
constituyen el conjunto de prueba publicado.

Primero se verificará disponibilidad, formato, correspondencia entre imágenes y
anotaciones, y procedencia. Se propone seleccionar un subconjunto pequeño mediante
una lista ordenada y un manifiesto guardado, antes de consultar sus resultados.
Una evaluación de ese subconjunto se etiquetará como baseline local; una
comparación numérica con el artículo requiere igualar el conjunto completo, el
protocolo y los pesos pertinentes.

Las consultas de lectura al repositorio de datos de Hugging Face no pudieron
completarse desde esta sesión. Esto no demuestra que el conjunto haya sido
retirado. Si continúa inaccesible, se entregará la prueba técnica y el informe
del bloqueo; cualquier sustitución por otro conjunto se documentará como un
cambio de protocolo y requerirá decidir su pertinencia.

## Decisiones técnicas propuestas

1. **Compatibilidad y rutas.** Reparar la cadena de imports del evaluador y la
   ruta utilizada para invocarlo; usar el mismo intérprete Python del proceso
   principal. Reemplazar el uso incompatible de pandas conservando los datos y
   el orden de sus filas. Propagar los errores de evaluación al estado final.
2. **Conservación del método.** Mantener las funciones de etiquetado, su orden,
   las guías de calidad y el posprocesamiento en esta primera referencia. No
   corregir silenciosamente posibles problemas metodológicos: registrarlos y
   separar cualquier variante posterior.
3. **Pesos explícitos.** Una ejecución evaluable debe fallar si faltan parámetros
   requeridos; no debe continuar con CAGE recién inicializado. Identificar por
   nombre, versión, origen y hash los pesos CAGE/docTR realmente utilizados.
   Elegir explícitamente la arquitectura docTR al verificar su correspondencia
   con el detector DBNet descrito por los autores, en vez de depender del valor
   por defecto de la versión instalada.
4. **Salidas aisladas.** Cada ejecución tendrá un directorio nuevo; no reutilizará
   detecciones previas solo porque existan archivos con el mismo nombre. Los
   resultados actuales del usuario conservarán su ubicación y contenido.
5. **Registro.** Guardar en el directorio de ejecución un registro JSON con ID,
   fecha, commits y diferencias locales, versiones, dispositivo, hashes de pesos
   e imágenes, orden de las funciones, configuración, semilla cuando aplique,
   duración y estado. JSON es suficiente para esta etapa; SQLite no es necesario.

Estos puntos describen comportamiento requerido, no una orden de ejecutar
comandos de una interfaz que todavía no existe. La organización exacta del
pequeño código auxiliar quedará definida en el plan de implementación.

## Protocolo de evaluación

- Unidad de detección: palabra, mediante cajas en coordenadas absolutas.
- Formato interno identificado: `x, y, ancho, alto`; las conversiones de
  anotaciones deben mantener esa convención de manera verificable.
- Una sola clase evaluada: `text`, con cualquier conversión de clases documentada.
- Umbral principal: IoU 0.5, como en las tablas principales del artículo.
- Correspondencia de una detección con como máximo una anotación; las detecciones
  duplicadas no deben incrementar verdaderos positivos.
- Conservar la regla de emparejamiento del evaluador de referencia al repararlo y
  registrar el orden de detecciones de igual confianza para evitar ambigüedades.
- Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN), agregadas
  sobre las imágenes evaluadas. Documentar los casos sin positivos y denominador
  cero sin confundir un conjunto sin GT con un conjunto anotado sin texto.
- La binarización de la imagen que utiliza `get_label` no es ground truth
  independiente de detección; las métricas internas contra esa señal no serán
  presentadas como F1 de detección de palabras.
- El conjunto de evaluación no se utilizará para ajustar parámetros. Si se
  necesita validación, se reservarán imágenes diferentes con un manifiesto.
- Se repetirá una ejecución de inferencia con configuración y entradas fijas
  para comprobar estabilidad. La variabilidad de entrenamiento se estudiará
  cuando exista entrenamiento nuevo, no repitiendo arbitrariamente una inferencia
  determinista.

## Comprobaciones y aceptación

La implementación incluirá regresiones dirigidas al import del evaluador, al
formato de cajas y a su conteo de TP/FP/FN, incluidas detecciones duplicadas,
imágenes anotadas sin texto y ausencia de anotaciones. También comprobará que
faltan pesos con un error explícito y que las salidas nuevas no reutilizan las
anteriores.

La prueba técnica estará lograda cuando la cadena completa termine con código
de salida cero, produzca cajas e imágenes inspeccionables en un directorio nuevo
y guarde la configuración utilizada. Eso no cierra el baseline cuantitativo.

El MVP 0 estará cerrado cuando exista además una evaluación contra anotaciones
independientes, con listado de imágenes, métricas y artefactos reproducibles,
o se haya registrado de forma explícita que la etapa cuantitativa sigue bloqueada.
Un bloqueo documentado se informa como trabajo pendiente, no como un baseline
completado. No se aceptarán valores inventados ni la promesa de igualar el paper.

## Libertad de implementación y límites

El implementador puede decidir nombres de archivos auxiliares, organización de
pruebas, tamaño inicial del subconjunto y serialización de metadatos. Debe elegir
un tamaño pequeño adecuado a CPU y registrar su decisión antes de medir.
Los ajustes que cambien las detecciones, el origen de los pesos o el conjunto
evaluado deben quedar expuestos en el registro y en el informe del baseline.

Antes de hacer cambios de producto se requiere aprobar este diseño. Después se
preparará el plan detallado de implementación. No se han modificado los archivos
de ejecución ni instalado dependencias durante este diagnóstico.

## Fuentes

- [Código y requisitos locales](../../../README.md).
- [TEXTRON, artículo de WACV 2024](https://arxiv.org/html/2402.09811v1),
  secciones 3–5: composición de las ocho funciones, configuración por dominio y
  evaluación de cajas con IoU 0.5.
- [Dataset enlazado por los autores](https://huggingface.co/datasets/badrivishalk/TEXTRON_INDIC_DATASETS).
- [Parámetros enlazados por los autores](https://github.com/IITB-LEAP-OCR/TEXTRON/releases/tag/parameters).
