# Fusión de señales por patrones en EurekaLab

La hipótesis del piloto es que se puede reducir el tiempo de inferencia en CPU conservando las máscaras y cajas de TEXTRON. Las ocho funciones activas observan cuatro máscaras binarias, con dos funciones complementarias por máscara. Todos los píxeles con un mismo patrón presentan los mismos votos a CAGE.

El modo experimental calcula las 16 decisiones con la función de probabilidad de SPEAR y los parámetros del checkpoint cargado. Después asigna la decisión a los píxeles mediante operaciones vectorizadas. El antecedente directo es la tabla implícita de reglas fijas de TEXTRON en `fast_inference.py`. La aportación de EurekaLab en este piloto es derivar las decisiones del checkpoint y evaluarlas dentro del mismo flujo de inferencia, con el mismo detector, señales, posprocesamiento y evaluación. La equivalencia se ensaya también con checkpoints distintos en la prueba unitaria.

Para repetir la comparación desde el entorno del baseline, usar los mismos archivos en dos ejecuciones y un identificador nuevo para cada una.

```sh
for mode in reference patterns; do
  .venv/bin/python run_baseline.py --fusion "$mode" --input-dir data/eurekalab/textron-devanagari-3/images --ground-truth-dir data/eurekalab/textron-devanagari-3/txt --run-id "piloto-$mode"
done
```

El registro de cada página en `inference.log` mide generación de señales, fusión incluida la escritura de la máscara y obtención de cajas. El tiempo global de `run.json` incluye arranque del trabajador y preparación de la tabla. Se utilizó una ejecución por método y grupo, con modelos almacenados localmente. Las páginas 0001–0003 se procesaron primero con el método de referencia y 0004–0006 primero con la variante. El segundo grupo utiliza las páginas consecutivas del mismo conjunto y revisión. La inferencia no realiza llamadas a modelos de lenguaje. Las cifras describen esta máquina y esta muestra.

| Tres páginas por grupo | Referencia | Variante | F1 (IoU 0,50 / 0,75) en ambos modos |
|---|---:|---:|---:|
| Desarrollo | 124,23 s | 39,06 s | 91,08 % / 70,08 % |
| Validación | 132,80 s | 37,16 s | 89,02 % / 73,32 % |

Los PNG de las máscaras y los archivos de cajas coincidieron byte a byte en las seis páginas. El [registro del piloto](benchmarks/fusion-pilot.json) incluye las fuentes públicas y las huellas de las predicciones.
