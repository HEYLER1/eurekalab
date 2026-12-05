# FunAudioLLM

## Referencia

- Título: *FunAudioLLM: Voice Understanding and Generation Foundation Models for Natural Interaction Between Humans and LLMs*
- Fecha indicada: 4 de julio de 2024
- arXiv: https://arxiv.org/abs/2407.04051
- PDF: https://arxiv.org/pdf/2407.04051
- Sitio: https://fun-audio-llm.github.io
- Organización y código: https://github.com/FunAudioLLM
- Modelo relacionado: https://huggingface.co/omote-ai/sensevoice-asr
- Demostración de SenseVoice: https://huggingface.co/spaces/FunAudioLLM/SenseVoice
- Fuente del resumen compartido: https://t.me/PaperNexus

## Problema

Los sistemas de interacción por voz suelen estar formados por componentes separados de reconocimiento de voz (ASR) y síntesis (TTS). Esto limita el número de idiomas, la comprensión emocional, el reconocimiento de sonidos ambientales y el control de la voz generada.

## Componentes

### SenseVoice

Front-end de comprensión de audio que combina:

- Reconocimiento automático del habla.
- Compatibilidad multilingüe: cinco idiomas en SenseVoice-Small y más de cincuenta en la variante Large, según el resumen proporcionado.
- Detección de emociones directamente desde la señal acústica.
- Detección de eventos de audio y sonidos de fondo.
- Procesamiento de baja latencia.

### CosyVoice

Back-end de generación de voz que permite controlar:

- Idioma de salida.
- Timbre y estilo de habla.
- Identidad del hablante y clonación de voz sin entrenamiento específico previo.
- Síntesis guiada por instrucciones y aprendizaje en contexto.

### Flujo completo

```text
Voz del usuario
  -> SenseVoice
  -> texto + emoción + eventos acústicos
  -> razonamiento del LLM
  -> CosyVoice
  -> respuesta hablada expresiva
```

## Aplicaciones descritas

- Traducción de voz a voz entre idiomas.
- Conversación sensible al estado emocional del usuario.
- Podcasts interactivos con voz, sonidos ambientales y narración generada.
- Audiolibros expresivos con control de estilo e identidad vocal.
- Clonación de voz y síntesis multilingüe de cero disparos.

## Relación con VoiceMem

FunAudioLLM y VoiceMem cubren capas distintas y potencialmente complementarias:

| Capa del sistema | Tecnología | Función |
| --- | --- | --- |
| Entrada de audio | SenseVoice | Transcribe y detecta emociones y eventos acústicos. |
| Memoria | VoiceMem | Conserva hechos, personas, preferencias, emociones y experiencias a largo plazo. |
| Razonamiento | LLM | Decide el contenido de la respuesta usando el contexto actual y la memoria. |
| Salida de audio | CosyVoice | Convierte la respuesta en voz con idioma, timbre, identidad y estilo controlables. |

Una posible arquitectura de proyecto sería:

```text
Micrófono
  -> SenseVoice
  -> VoiceMem (consulta y actualización)
  -> LLM
  -> CosyVoice
  -> Altavoz
```

En esta combinación, SenseVoice detectaría cómo habla el usuario y qué ocurre en el entorno; VoiceMem relacionaría esas señales con su historial; el LLM elaboraría una respuesta; y CosyVoice expresaría la respuesta con el tono adecuado.

## Aspectos que conviene validar antes de implementarlo

- Latencia total del flujo completo, no solo la de cada modelo por separado.
- Requisitos de GPU y memoria para ejecución local.
- Calidad real por idioma y acento.
- Licencias de modelos, código y uso comercial.
- Consentimiento y seguridad para clonación de voz.
- Privacidad del audio y de la memoria personal.
- Fiabilidad de la detección emocional y mecanismos para evitar inferencias indebidas.

## Nota sobre las fuentes

Esta ficha conserva el resumen proporcionado por el usuario. Las afirmaciones cuantitativas y las capacidades de cada variante deberán comprobarse en el artículo y en los repositorios oficiales antes de utilizarlas en decisiones técnicas. El enlace genérico `github.com/huggingface` incluido en la publicación no es el repositorio específico del proyecto; la referencia útil es la organización `github.com/FunAudioLLM`.

## Resumen en una frase

FunAudioLLM proporciona los sentidos y la voz de un asistente —comprensión acústica mediante SenseVoice y generación expresiva mediante CosyVoice— y puede complementarse con VoiceMem para añadir memoria personal y emocional de largo plazo.
