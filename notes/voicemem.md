# VoiceMem

## Referencia

- Título: *VoiceMem: Streaming Dual-Brain Memory for Real-Time Interaction*
- Fecha indicada: 26 de agosto de 2026
- arXiv: https://arxiv.org/abs/2608.26005
- PDF: https://arxiv.org/pdf/2608.26005
- Proyecto: https://xzf-thu.github.io/VoiceMem/
- PDF local: `/Users/jayler/Downloads/VOICEMEM`

## Idea principal

VoiceMem es una arquitectura modular de memoria para asistentes de voz en tiempo real. Divide la memoria en dos componentes paralelos:

- **Cerebro izquierdo:** organiza y recupera hechos, entidades, personas, proyectos y acontecimientos mediante un índice de esquemas y entidades.
- **Cerebro derecho:** conserva preferencias, rasgos de personalidad y emociones, distinguiendo entre características persistentes y reacciones asociadas con entidades o situaciones concretas.

La recuperación se prepara mientras el usuario todavía habla y se completa durante la pausa que utiliza el detector de actividad de voz (VAD). El objetivo es ofrecer respuestas personalizadas y emocionalmente conscientes sin introducir una demora perceptible.

## Arquitectura y proceso

1. Procesamiento continuo del audio: transcripción, reconocimiento emocional, detección de entidades, identificación del hablante y embeddings.
2. Recuperación factual mediante el cerebro izquierdo.
3. Recuperación afectiva y de persona mediante el cerebro derecho.
4. Integración de ambos grupos de recuerdos para generar la respuesta.
5. Actualización asíncrona de la memoria después de cada turno o sesión.
6. Capa de memoria desacoplada del motor subyacente; la implementación del artículo utiliza Mem0, pero admite otros motores.

## Resultados reportados en el artículo

- Memoria factual: VoiceMem obtiene 76,39 de promedio, frente a 52,27 de Mem0.
- Memoria de persona: 74,16 con GPT-4o-mini y 76,56 con el modelo ajustado; la mejora declarada frente al mejor sistema anterior es de **1,89 puntos**.
- ChatMem-Bench: 68,73 de promedio; el benchmark contiene 316 preguntas, 15.314 turnos y 53 horas de audio.
- LoCoMo: 91,2 puntos con cinco recuerdos recuperados, 430 tokens de memoria y 134 ms de búsqueda.
- El índice mejora tres motores de memoria distintos entre 15,8 y 29,5 puntos.

## Precauciones al citarlo

- El resumen compartido menciona una mejora de persona de **4,29 puntos**, pero el PDF afirma **1,89 puntos** frente al mejor sistema anterior.
- El PDF sitúa los 134 ms dentro de una ventana de anticipación disponible antes del umbral VAD de 500 ms; no equivale a costo computacional cero.
- El artículo describe destilación en línea, verificación y ajuste supervisado. No presenta el entrenamiento simplemente como una optimización conjunta de una “pérdida de recuperación” y una “pérdida afectiva”.
- Parte de los datos de entrenamiento es sintética, numerosas respuestas se califican mediante otro modelo de lenguaje y ChatMem-Bench fue creado por los autores.
- El enlace de GitHub incluido en el resumen (`github.com/huggingface`) es genérico y no parece ser el repositorio específico de VoiceMem.
- El trabajo no desarrolla suficientemente privacidad, consentimiento, corrección de recuerdos, errores de atribución emocional ni una evaluación amplia con usuarios reales.

## Resumen en una frase

VoiceMem busca convertir un asistente de voz rápido pero olvidadizo en uno capaz de recordar hechos, preferencias, emociones y señales acústicas del usuario sin romper la fluidez de la conversación.

## Tecnología complementaria

Ver [FunAudioLLM](./funaudiollm.md): SenseVoice puede aportar la comprensión acústica y CosyVoice la generación expresiva, mientras VoiceMem funciona como la capa de memoria de largo plazo situada alrededor del LLM.
