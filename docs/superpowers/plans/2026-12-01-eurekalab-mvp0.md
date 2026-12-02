# EurekaLab MVP 0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Ejecutar TEXTRON con salidas nuevas, un registro reproducible y una evaluación de palabras que requiera anotaciones independientes.

**Architecture:** Conservar las funciones de etiquetado y CAGE. Añadir un punto de entrada pequeño que prepare entradas RGB, configure el proceso existente y registre sus artefactos. Reutilizar el emparejamiento Pascal VOC existente mediante una API de evaluación reparada.

**Tech Stack:** Python 3.11 del entorno `.venv`, PyTorch/docTR/SPEAR existentes, unittest y JSON; no incorporar dependencias adicionales.

**Spec:** `docs/superpowers/specs/2026-12-01-eurekalab-mvp0-design.md`

## Global Constraints

- Trabajar sobre esta copia aprobada; conservar el parche previo de `src/utils.py`, SPEAR, los datos y los resultados.
- Rama `codex/eurekalab-mvp0`. Ampliación de alcance del usuario el 2026-12-01:
  publicar el código y documentación en `HEYLER1/eurekalab`, conservando su
  historial inicial y excluyendo documentos personales, datasets y resultados locales.
- Mantener ocho funciones y su orden, guías de calidad, geometría y emparejamiento de referencia.
- Dispositivo CPU inicialmente; detector explícito `db_resnet50`, reconocedor `crnn_vgg16_bn`.
- Salida nueva por ejecución; no sobrescribir ni reutilizar predicciones previas.
- Métricas ausentes sin GT; con GT utilizar cajas absolutas `xywh`, clase `text`, IoU 0.5 y conteos globales TP/FP/FN.
- Descargar datos/pesos solo desde fuentes públicas de los autores; registrar origen y hash; un problema de acceso no autoriza simular resultados.
- La aprobación del usuario comprende implementar y ejecutar. Elegir ejecución en esta sesión evita una segunda solicitud sobre el mismo trabajo.

## Review Focus

- Imágenes RGBA: normalizar canales manteniendo tamaño, transparencia sobre blanco y hash del original.
- Dos archivos con el mismo nombre base: rechazar ambigüedad antes de producir salidas.
- GT incompleto o inexistente: fallar explícitamente, sin convertirlo en una página anotada sin texto.
- Directorio de ejecución existente: rechazarlo, aunque contenga un resultado parcial.
- Proceso de inferencia interrumpido o fallido: conservar registro y log con estado fallido, nunca declarar éxito parcial.

---

### Task 1: Evaluación reproducible de cajas

**Files:**
- Create: `metrics/evaluate.py`, `tests/test_evaluation.py`, `tests/__init__.py`
- Modify: `metrics/pascalvoc.py`, `metrics/_init_paths.py`, imports de `metrics/utils/BoundingBox.py`, `BoundingBoxes.py`, `Evaluator.py`

**Interfaces:**
- Consumes: archivos GT `text x y w h`, predicciones `text confidence x y w h` y orden de imágenes fijado.
- Produces: `evaluate_directories(gt_dir: Path, det_dir: Path, image_names: list[str], iou: float = 0.5) -> dict` con TP/FP/FN, Precision/Recall/F1 y protocolo; interfaz de línea de comandos sin sobrescritura.

- [x] **Step 1:** Crear pruebas con cajas perfectas, duplicadas, disjuntas, cero detecciones, páginas GT vacías, GT ausente, y valores inválidos/no finitos; expectativas literales derivadas a mano.
- [x] **Step 2:** Ejecutar `.venv/bin/python -m unittest tests.test_evaluation -v`. Expected: FAIL porque falta la API/importación funcional.
- [x] **Step 3:** Reparar imports y añadir la API reutilizando `Evaluator.GetPascalVOCMetrics`; conservar el emparejamiento y resolver conteos vacíos sin división por cero. Proporcionar CLI que devuelva error ante entradas incompletas.
- [x] **Step 4:** Ejecutar el comando anterior y `.venv/bin/python metrics/pascalvoc.py --help`. Expected: pruebas PASS y ayuda con exit 0.
- [x] **Step 5:** Registrar cambios y verificaciones de esta tarea en el ledger.

### Task 2: Entradas, configuración y ejecución controlada

**Files:**
- Create: `run_baseline.py`, `src/baseline.py`, `tests/test_baseline.py`
- Modify: `main.py`, `src/config.py`, `src/post_processing.py`, `.gitignore`

**Interfaces:**
- Consumes: `evaluate_directories` de Task 1, imágenes originales, checkpoint CAGE y caché de docTR.
- Produces: `.venv/bin/python run_baseline.py --input-dir PATH --params PATH --output-root PATH [--limit N] [--ground-truth-dir PATH] [--run-id ID]`; directorio con imágenes preparadas, predicciones, log y `run.json`.
- Registro: estado, fechas, duración, configuración, versiones, commits/diff, hashes de imágenes y pesos, normalización, resultados por imagen y `metrics` (null sin GT).

- [x] **Step 1:** Escribir pruebas de CLI/funciones para checkpoint ausente, conservación de RGBA y tamaño, nombres ambiguos, run existente, selección determinista y registro de fallo. Usar imágenes y archivos temporales reales; sustituir únicamente inferencia costosa en pruebas de orquestación.
- [x] **Step 2:** Ejecutar `.venv/bin/python -m unittest tests.test_baseline -v`. Expected: FAIL por comportamiento no implementado.
- [x] **Step 3:** Implementar `run_baseline(argv=None) -> int` y preparación/registro. Aplicar configuración mediante variables `TEXTRON_*` al subproceso, utilizar `sys.executable`, conservar logs y propagar errores.
- [x] **Step 4:** Eliminar carga de modelos y creación de salidas al importar; requerir checkpoint antes de inferir; fijar arquitecturas y CPU; exportar cajas y COCO con IDs únicos. Sustituir `DataFrame.append` manteniendo los datos, y hacer opcional el análisis adicional de funciones sin cambiar las detecciones.
- [x] **Step 5:** Ejecutar `.venv/bin/python -m unittest discover -s tests -v`. Expected: suite completa PASS; verificar CLI con `--help` sin descargar modelos.
- [x] **Step 6:** Registrar la tarea y sus verificaciones en el ledger.

### Task 3: Primera ejecución y documentación del estado real

**Files:**
- Create: `docs/baseline.md`, artefactos ignorados en `results/baseline/`
- Modify: `README.md` (solo instrucciones añadidas), este plan (estado de tareas)

**Interfaces:**
- Consumes: CLI de Task 2 y entradas existentes, checkpoint local de procedencia no verificada.
- Produces: prueba técnica de una imagen y de ambas, si se obtienen los pesos; comparación de estabilidad entre ejecuciones. Evaluación cuantitativa solo con GT real y verificado.

- [x] **Step 1:** Consultar disponibilidad de pesos oficiales y del dataset de autores. Descargar a caché/datos separados si hay acceso; no reemplazar entradas previas.
- [x] **Step 2:** Ejecutar la CLI con `--limit 1`. Expected: exit 0 y artefactos completos, o error explícito y registro de la causa externa si no hay acceso a pesos.
- [x] **Step 3:** Si la primera ejecución termina, ejecutar ambas imágenes y repetir la primera con configuración idéntica. Expected: archivos de cajas idénticos en la repetición; métricas null sin GT.
- [x] **Step 4:** Si se obtiene GT auténtico, fijar y guardar un subconjunto pequeño antes de evaluar. Expected: conteos y métricas reales; de lo contrario documentar el baseline cuantitativo pendiente.
- [x] **Step 5:** Documentar comandos exactos, resultados observados, versión/origen de pesos y limitaciones en `docs/baseline.md`.
- [x] **Step 6:** Ejecutar suite completa, `git diff --check` y revisión independiente del cambio; corregir problemas importantes con regresiones.

## Self-review

Las Tasks 1–2 implementan evaluación y control de ejecución; Task 3 distingue la prueba técnica del baseline cuantitativo. Todas las condiciones de Review Focus corresponden a pruebas de Task 2 salvo GT incompleto, cubierto en Tasks 1–2. Las entradas y salidas compartidas usan la misma convención de nombres y cajas. Los comandos de interfaz se documentarán solo después de implementarse y verificarse.

## Resultado verificado

31 pruebas pasan. Las ejecuciones reales locales terminan y las cajas de acta se repiten sin cambios. El subconjunto oficial de tres páginas obtiene TP 347, FP 42, FN 26 y F1 0.910761154855643, sin ajuste de parámetros. La publicación se prepara sobre el historial inicial de HEYLER1/eurekalab; los documentos personales y salidas locales quedan fuera.
