# Piloto de ajuste del borde superior

Revisamos las predicciones de las páginas públicas 0001–0003. De las 347 cajas aceptadas a IoU 0,50, 84 emparejamientos tienen un IoU individual inferior a 0,75. Esta cifra sigue los emparejamientos a 0,50. La diferencia neta en aciertos al reevaluar es 80, porque al cambiar el umbral también pueden cambiar los emparejamientos.

En una muestra visual de 12 casos separados a intervalos regulares hubo cajas demasiado amplias, estrechas y desplazadas. En los 84 casos, el borde superior predicho estaba 3 píxeles más abajo que el anotado en la mediana. El [trabajo de He et al.](https://openaccess.thecvf.com/content_CVPR_2019/papers/He_Bounding_Box_Regression_With_Uncertainty_for_Accurate_Object_Detection_CVPR_2019_paper.pdf) motiva analizar los bordes por separado. La extensión fija de tres píxeles es una hipótesis local de EurekaLab, distinta de la regresión aprendida en ese trabajo.

Probamos solamente subir tres píxeles el borde superior, con recorte al límite de la página. El criterio fue mejorar F1 a IoU 0,75 y conservar el número de aciertos a IoU 0,50. Las páginas 0004–0006 se usaron antes para medir velocidad y quedaron fuera del diagnóstico que eligió el ajuste.

| Grupo | F1 a IoU 0,75 antes → después | Aciertos a IoU 0,50 antes → después |
|---|---:|---:|
| 0001–0003 | 70,08 % → 68,50 % | 347 → 347 |
| 0004–0006 | 73,32 % → 73,61 % | 312 → 311 |

Se descarta la regla fija porque pierde una detección en el segundo grupo y empeora el F1 estricto en el primero. Los resultados sugieren investigar un ajuste condicionado por la geometría de cada caja. La preparación de archivos ajustados llevó menos de 5 ms por grupo en esta ejecución. El experimento reutilizó las predicciones guardadas.

```bash
.venv/bin/python -m scripts.evaluate_box_padding results/baseline/fusion-profile-dev
.venv/bin/python -m scripts.evaluate_box_padding results/baseline/fusion-reference-validation
```

## Segundo piloto con trazos conectados

Conservamos el límite de tres píxeles del primer piloto. En cada página, aplicamos binarización de Otsu y buscamos, dentro del ancho de cada caja, tinta por encima del borde que esté conectada a la primera fila interior. La extensión llega al primer píxel conectado. Conservamos las dimensiones horizontales y el borde inferior.

| Grupo | F1 a IoU 0,75 antes → después | Aciertos a IoU 0,50 antes → después | Tiempo de preparar las cajas |
|---|---:|---:|---:|
| 0001–0003 | 70,08 % → 72,70 % | 347 → 347 | 0,138 s |
| 0004–0006 | 73,32 % → 73,32 % | 312 → 312 | 0,148 s |

El criterio exige elevar el F1 estricto y conservar aciertos a IoU 0,50. El grupo de comprobación reutilizado conserva ambas métricas, pero no mejora el F1 estricto. Dejamos la variante como experimental y reservamos páginas nuevas para un candidato que supere este filtro. Los tiempos incluyen lectura de imágenes, ajuste y escritura de cajas, sin ejecutar OCR ni medir la evaluación.

Para repetir ambos ensayos con trazos conectados, añadir `--connected-ink` a los comandos anteriores.

## Comparación con detectores independientes

Comparamos TEXTRON completo con DBNet y FAST ejecutados en modo solo detección, con sus pesos preentrenados y los ajustes predeterminados de docTR. Convertimos las coordenadas normalizadas a cajas enteras y aplicamos el mismo evaluador a las seis páginas guardadas.

| Método | Desarrollo F1 a IoU 0,50 / 0,75 | Comprobación F1 a IoU 0,50 / 0,75 |
|---|---:|---:|
| TEXTRON | 91,08 % / 70,08 % | 89,02 % / 73,32 % |
| DBNet solo | 88,77 % / 40,42 % | 89,41 % / 47,94 % |
| FAST solo | 80,59 % / 47,37 % | 82,89 % / 46,45 % |

Ambos detectores independientes pierden localización estricta en nuestra muestra. Se conserva TEXTRON como referencia para evaluar un método que modele límites de palabra. Este ensayo no evalúa FAST integrado en CAGE.

```bash
DOCTR_CACHE_DIR="$PWD/.cache/doctr" .venv/bin/python -m scripts.compare_standalone_detector db_resnet50 results/baseline/fusion-profile-dev results/baseline/fusion-reference-validation
DOCTR_CACHE_DIR="$PWD/.cache/doctr" .venv/bin/python -m scripts.compare_standalone_detector fast_base results/baseline/fusion-profile-dev results/baseline/fusion-reference-validation
```

## Prueba de viabilidad con PP-OCRv6 Tiny

Ante el error 401 al descargar los pesos oficiales de Hi-SAM-B, se verificó una alternativa accesible. El modelo ONNX oficial de PaddlePaddle se descargó de la revisión `2ba1506c0380b8f0b03dd142459aac66d4421f6c`, con SHA-256 `193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8`. OpenCV ejecutó el modelo en CPU. Adaptamos sus mapas de probabilidad con contornos y un lado máximo de 736 píxeles. Este es un piloto de exportación de cajas, distinto del pipeline oficial de PaddleOCR.

En la primera página produjo 13 regiones para 127 palabras anotadas. La granularidad de las salidas es diferente, por lo que este piloto no se usó como sustituto del refinamiento por palabra. El evaluador de palabras no encontró emparejamientos válidos a IoU 0,50 en los dos grupos con esta configuración. El resultado está limitado al adaptador y configuración probados.

```bash
.venv/bin/python -m scripts.compare_paddle_detector /ruta/inference.onnx results/baseline/fusion-profile-dev results/baseline/fusion-reference-validation
```

## Evidencia de CAGE para el borde superior

Se evaluó si la puntuación que el checkpoint asigna a texto aporta evidencia adicional cerca de los bordes. Las cuatro señales binarias producen 16 patrones. Calculamos para cada uno la puntuación de texto dividida por la suma de puntuaciones de ambas clases. Es una puntuación normalizada del modelo, sin calibración de confianza comprobada. La variante busca tinta conectada sobre la caja en una franja de tres píxeles, y permite la extensión solo donde CAGE eligió fondo con puntuación de texto de al menos 0,45.

Solo el patrón 1001 superó ese criterio, con 0,493545. Apareció en 100 de 7.502.368 píxeles de desarrollo y en ninguna de las franjas superiores de los 84 emparejamientos antes descritos. La variante no cambió ninguna caja. Exportar los patrones produjo predicciones de referencia idénticas byte a byte.

| Método en 0001–0003 | Aciertos a IoU 0,50 | F1 a IoU 0,75 |
|---|---:|---:|
| TEXTRON | 347 | 70,08 % |
| Extensión fija | 347 | 68,50 % |
| Extensión con evidencia de CAGE | 347 | 70,08 % |

Se descarta esta regla de extensión: la señal cerca del umbral resulta demasiado escasa en las páginas examinadas. Las páginas inéditas se reservan para una variante que pase la comprobación en desarrollo. El resultado se limita al borde superior, al margen explorado y al checkpoint utilizado. Pasaron 51 pruebas del repositorio.

```bash
.venv/bin/python run_baseline.py --fusion patterns --save-patterns --input-dir data/eurekalab/textron-devanagari-3/images --ground-truth-dir data/eurekalab/textron-devanagari-3/txt --run-id cage-score-dev
.venv/bin/python -m scripts.evaluate_box_padding results/baseline/cage-score-dev --cage-evidence
```

## Auditoría de las cuatro señales de TEXTRON

En las páginas 0001–0003, las cajas de referencia omitieron 26 palabras a IoU 0,50. En sus recuadros anotados, una binarización de Otsu marcó 18.777 píxeles como tinta y la máscara de CAGE clasificó 5.345 de ellos como fondo. Estos recuentos usan tinta y cajas como aproximación, sin anotaciones de trazos.

| Señal que sí votó texto | Tinta recuperable en las palabras omitidas | Píxeles añadidos fuera de todas las cajas anotadas |
|---|---:|---:|
| docTR | 1.700 | 326.526 |
| Tesseract | 54 | 1.111 |
| Contornos | 1.127 | 187 |
| Segmentación | 1.614 | 23.134 |

Las filas pueden compartir píxeles. Elegimos una sola combinación en desarrollo: contornos y segmentación votan texto, mientras docTR y Tesseract votan fondo. Este patrón cubrió 1.011 píxeles de tinta omitida y habría añadido 187 píxeles fuera de todas las cajas anotadas. Cambiamos esa decisión a texto y ejecutamos la extracción de cajas original sobre una copia de la máscara.

| Grupo | F1 a IoU 0,50 | F1 a IoU 0,75 | Aciertos a IoU 0,75 |
|---|---:|---:|---:|
| Desarrollo 0001–0003 | 91,08 % → 91,36 % | 70,08 % → 72,25 % | 267 → 276 |
| Páginas reservadas 0007–0009 | 80,79 % → 81,78 % | 57,37 % → 57,14 % | 218 → 218 |

Las páginas 0007–0009 se eligieron por orden de nombre después de fijar la regla en desarrollo y antes de ejecutarla en ese grupo. El [manifiesto](benchmarks/cage-holdout-3.json) registra revisión de origen y hashes. La regla recuperó cinco aciertos a IoU 0,50, pero a IoU 0,75 dejó los aciertos iguales y elevó los falsos positivos de 189 a 192. Se conserva como resultado experimental. Para otra evaluación final hacen falta páginas distintas.

```bash
.venv/bin/python -m scripts.audit_cage_signals results/baseline/cage-score-dev
.venv/bin/python -m scripts.evaluate_cage_agreement results/baseline/cage-score-dev
.venv/bin/python run_baseline.py --fusion patterns --save-patterns --input-dir data/eurekalab/cage-holdout-3/images --ground-truth-dir data/eurekalab/cage-holdout-3/txt --run-id cage-score-holdout
.venv/bin/python -m scripts.evaluate_cage_agreement results/baseline/cage-score-holdout
```

## Acuerdo conectado a la máscara de CAGE

La variante conectada conserva el mismo patrón de votos que la ampliación global. Identifica los componentes de píxeles que votan como el patrón 1100 y añade únicamente los componentes que tocan texto en la máscara original de CAGE, con conectividad de ocho vecinos. Las cajas se extraen con el posprocesamiento de referencia. La hipótesis exige aumentar F1 a IoU 0,75 sin perder aciertos a IoU 0,50.

El grupo 0007–0009 se considera diagnóstico para esta variante porque sus resultados motivaron limitar la ampliación. Las páginas 0010–0012 se seleccionaron por orden de nombre y se descargaron después de fijar la regla. El registro de la prueba incluye las fuentes y hashes de estas páginas.

```bash
.venv/bin/python run_baseline.py --fusion patterns --save-patterns --input-dir data/eurekalab/cage-connected-holdout-3/images --ground-truth-dir data/eurekalab/cage-connected-holdout-3/txt --run-id cage-connected-holdout
.venv/bin/python -m scripts.evaluate_cage_agreement results/baseline/cage-connected-holdout --connected
```

| Grupo | TEXTRON F1 a IoU 0,75 | Regla conectada F1 a IoU 0,75 | Aciertos a IoU 0,50 |
|---|---:|---:|---:|
| Desarrollo 0001–0003 | 70,08 % | 72,54 % | 347 → 349 |
| Diagnóstico 0007–0009 | 57,37 % | 57,52 % | 307 → 311 |
| Prueba 0010–0012 | 50,14 % | 50,77 % | 295 → 297 |

En la prueba, a IoU 0,75 los aciertos pasaron de 179 a 181 y los falsos positivos de 192 a 189. La regla global obtuvo 50,70 % de F1 estricto y 193 falsos positivos. La regla conectada obtuvo 50,77 % y 189 falsos positivos. Aplicar la variante conectada y regenerar las cajas e imágenes de salida tomó 0,48 s para las tres páginas en una ejecución. Ese tiempo incluye la lectura y escritura de archivos. Pasaron las 52 pruebas.

El candidato cumple el criterio en este grupo de tres páginas. La diferencia de F1 frente a la regla global fue de solo 0,07 puntos porcentuales. El [registro numérico](benchmarks/cage-connected-pilot.json) permite comprobar los recuentos y reproducir la selección. La magnitud y estabilidad del efecto requieren una evaluación más amplia.

## Adaptación geométrica del posprocesamiento de TEXTRON

[TEXTRON](https://openaccess.thecvf.com/content/WACV2024/html/Kudale_Textron_Weakly_Supervised_Multilingual_Text_Detection_Through_Data_Programming_WACV_2024_paper.html) combina señales a nivel de píxel. Su posprocesamiento de referencia extiende los rectángulos de los contornos con factores fijos de ancho y alto. [DBNet++](https://arxiv.org/abs/2202.10304) utiliza una distancia proporcional al área dividida por el perímetro para expandir las regiones de texto. Probamos esa distancia sobre el rectángulo de cada contorno de TEXTRON, primero en los cuatro bordes y luego solo hacia la derecha y hacia abajo. Mantuvimos el filtro de contornos de referencia antes de aplicar los márgenes experimentales.

En desarrollo, los mejores F1 estrictos de la expansión simétrica y la anclada entre los valores probados fueron 17,06 % y 61,15 %, respectivamente, frente a 70,08 % de TEXTRON. También probamos un control sencillo que solo modifica la altura, con factores 1,35, 1,40, 1,45 y 1,50. Elegimos 1,40 en desarrollo por mejorar el F1 estricto conservando los 347 aciertos a IoU 0,50. Comparaciones a IoU 0,75:

| Grupo | TEXTRON | Altura 1,40 | Acuerdo conectado | Acuerdo conectado y altura 1,40 |
|---|---:|---:|---:|---:|
| Desarrollo 0001–0003 | 70,08 % | 71,39 % | 72,54 % | 73,59 % |
| Comprobación 0007–0009 | 57,37 % | 57,63 % | 57,52 % | 57,26 % |
| Comprobación 0010–0012 | 50,14 % | 47,06 % | 50,77 % | 47,69 % |

Los grupos de comprobación habían participado en experimentos anteriores. Se descartaron las nuevas variantes como cambios al modo principal por falta de repetición del beneficio. No se gastaron páginas inéditas para confirmar un candidato que falló esta comprobación.

```bash
.venv/bin/python -m scripts.evaluate_cage_agreement results/baseline/cage-score-dev --geometry-only --expansion 0.5
.venv/bin/python -m scripts.evaluate_cage_agreement results/baseline/cage-score-dev --geometry-only --anchored --expansion 1.5
.venv/bin/python -m scripts.evaluate_cage_agreement results/baseline/cage-score-dev --connected --height-scale 1.4
```
