# Diagnóstico de errores, supresión de cajas anidadas y pilotos de señales

Este documento registra el diagnóstico de errores sobre las 12 páginas públicas guardadas (`0001–0012`) y la evaluación controlada de tres intervenciones: supresión de cajas anidadas, binarización local de Sauvola e idioma Hindi (`hin`) en Tesseract. Ninguna cambia el modo predeterminado de `run_baseline.py`; cada opción se activa explícitamente por bandera.

## 1. Diagnóstico de falsos positivos y falsos negativos (IoU 0,50)

Ejecutamos [scripts/diagnose_errors.py](../scripts/diagnose_errors.py) sobre las cuatro ejecuciones de referencia guardadas:

| Grupo (páginas) | TP / FP / FN | FP: fragmentos | FP: otros | Desglose de fragmentos (`anidada` / `palabra ya acertada` / `palabra partida`) | FN principales |
|:--|:--|--:|--:|:--|:--|
| Desarrollo (`0001–0003`) | 347 / 42 / 26 | 37 | 5 | 12 / 12 / 13 | 10 desplazadas, 8 fusionadas, 7 omitidas, 3 partidas |
| Validación (`0004–0006`) | 312 / 48 / 29 | 42 | 6 | 14 / 15 / 13 | 11 desplazadas, 10 omitidas, 6 fusionadas, 2 partidas |
| Diagnóstico (`0007–0009`) | 307 / 100 / 46 | 99 | 1 | 12 / 17 / 70 | **32 partidas**, 5 fusionadas, 5 omitidas, 4 desplazadas |
| Holdout (`0010–0012`) | 295 / 76 / 48 | **76** | 0 | 8 / 15 / 53 | 17 desplazadas, **16 partidas**, 11 omitidas, 4 fusionadas |

Hallazgos principales:
1. **No hay falsos positivos de ruido de fondo aislado (0 en los 4 grupos).** Entre el 88 % y el 100 % de los FP son **fragmentos** dentro de palabras reales.
2. Una fracción constante (8–14 FP por grupo) son **cajas anidadas** dentro de otra caja predicha, producidas porque `cv2.findContours(..., cv2.RETR_TREE, ...)` extrae huecos y contornos internos como detecciones independientes. (`cv2.RETR_EXTERNAL` sobre la máscara invertida captura el marco exterior de la página y colapsa las detecciones a 0, por lo que el filtrado debe hacerse por contención geométrica entre cajas).
3. El resto de los fragmentos en `0007–0012` proviene de **palabras partidas** (mediana de ancho relativo `0,43–0,45` del ancho anotado): cuando la barra superior (*shirorekha*) se interrumpe en la máscara de CAGE, una palabra genera 1 FN + 2 FP. Una unión horizontal ingenua en posprocesamiento (`merge_line_fragments`) degradó el F1 en desarrollo porque fusiona palabras vecinas en líneas densas.

```bash
.venv/bin/python -m scripts.diagnose_errors \
  results/baseline/cage-score-dev \
  results/baseline/fusion-reference-validation \
  results/baseline/cage-score-holdout \
  results/baseline/cage-connected-holdout
```

## 2. Supresión de cajas anidadas (`--nested-containment 0.6`)

Seleccionamos el umbral de contención (`0,6`, meseta óptima `0,5–0,6` en `0001–0003`) usando exclusivamente el grupo de desarrollo con [scripts/evaluate_postprocessing.py](../scripts/evaluate_postprocessing.py), y luego lo evaluamos sin cambios en los otros tres grupos:

| Grupo | F1 @ 0,50 ref → `nested 0.6` | TP / FP @ 0,50 ref → `nested 0.6` | F1 @ 0,75 ref → `nested 0.6` |
|:--|--:|:--|--:|
| `0001–0003` (desarrollo) | 91,08 % → **92,90 %** (+1,82 pp) | 347 / 42 → 347 / 27 | 70,08 % → **71,49 %** (+1,41 pp) |
| `0004–0006` (validación) | 89,02 % → **91,23 %** (+2,21 pp) | 312 / 48 → 312 / 31 | 73,32 % → **75,15 %** (+1,83 pp) |
| `0007–0009` (diagnóstico) | 80,79 % → **82,20 %** (+1,41 pp) | 307 / 100 → 307 / 87 | 57,37 % → **58,37 %** (+1,00 pp) |
| `0010–0012` (holdout) | 82,63 % → **83,57 %** (+0,94 pp) | 295 / 76 → 295 / 68 | 50,14 % → **50,71 %** (+0,57 pp) |

Elimina entre 8 y 17 falsos positivos por grupo **sin perder un solo verdadero positivo en las 12 páginas**, tanto a IoU 0,50 como a IoU 0,75.

## 3. Pilotos de señales: Sauvola e idioma `hin` en Tesseract

Con [scripts/evaluate_signal_variants.py](../scripts/evaluate_signal_variants.py) verificamos primero que recalcular las señales de referencia reproduce los códigos `.patterns.npy` y las cajas byte a byte, y fijamos en desarrollo `Sauvola (window=25, k=0.3)` y `Tesseract --tesseract-lang hin`:

| Variante (fijada en `0001–0003`) | `0001–0003` F1 @ 0,50 / 0,75 | `0007–0009` F1 @ 0,50 / 0,75 | `0010–0012` F1 @ 0,50 / 0,75 |
|:--|--:|--:|--:|
| Referencia TEXTRON | 91,08 % / 70,08 % | 80,79 % / 57,37 % | 82,63 % / 50,14 % |
| Solo `Sauvola (25, 0.3)` | 91,70 % / 70,36 % | 81,00 % / 57,26 % | 82,96 % / 50,28 % |
| Solo `Tesseract hin` | 91,36 % / 70,16 % | 81,53 % / 57,52 % | 83,15 % / 50,56 % |
| `cage-connected + nested 0.6` | 93,32 % / **73,80 %** | 83,38 % / **58,45 %** | 83,97 % / 51,35 % |
| `cage-connected + hin + nested 0.6` | **93,33 %** / 73,60 % | **83,71 %** / 58,41 % | **84,21 %** / **51,78 %** |
| `cage-connected + Sauvola + hin + nested 0.6` | 93,46 % / 72,90 % | 83,98 % / 57,60 % | 84,78 % / 51,78 % |

Observaciones:
- **`Tesseract hin`** mejora de forma consistente sobre el inglés predeterminado en los tres grupos y en ambos umbrales de IoU.
- **`Sauvola (25, 0.3)`** sube el F1 a IoU 0,50 en todos los grupos, pero pierde localización estricta (IoU 0,75) en `0001–0003` y `0007–0009` cuando se combina con `cage-connected`, porque los pesos del checkpoint `SAP_8LF_params.pkl` fueron entrenados sobre contornos binarizados con Otsu. Para aprovechar Sauvola al máximo conviene reentrenar los pesos de CAGE con esa señal.

## 4. Verificación integrada en `run_baseline.py`

La ejecución completa de extremo a extremo sobre el holdout `0010–0012` terminó en 38,25 s y reprodujo exactamente las métricas del evaluador modular (`TP = 296, FP = 64, FN = 47, F1 @ 0,50 = 84,21 %; F1 @ 0,75 = 51,78 %`):

```bash
.venv/bin/python run_baseline.py \
  --fusion cage-connected \
  --tesseract-lang hin \
  --nested-containment 0.6 \
  --input-dir data/eurekalab/cage-connected-holdout-3/images \
  --ground-truth-dir data/eurekalab/cage-connected-holdout-3/txt \
  --params results/params/SAP_8LF_params.pkl \
  --model-cache .cache/doctr \
  --run-id holdout-connected-hin-nested06
```
