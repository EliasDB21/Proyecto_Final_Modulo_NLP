# Proyecto Final Integrador — NLP

## Traducción Automática Neuronal: de Cero a Preentrenado

Tecnológico de Monterrey

Procesamiento de Lenguaje Natural (TC3009C)

## Objetivo

Implementar, entrenar y evaluar cuatro arquitecturas de aprendizaje profundo para traducción automática de inglés a español (EN-ES), analizando el impacto de la recurrencia, la autoatención, la capacidad paramétrica y el aprendizaje por transferencia.

## Modelos implementados

| Modelo | Arquitectura | Entrenamiento |
|---|---|---|
| A | BiLSTM Encoder-Decoder con atención Luong | Desde cero |
| B | Transformer Compacto | Desde cero |
| C | Transformer Base | Desde cero |
| D | Helsinki-NLP/opus-mt-en-es | Fine-Tuning |

## Datos y protocolo experimental

- Corpus: Tatoeba/ManyThings (spa.txt).
- Longitud mínima en inglés: 8 palabras.
- Longitud máxima en ambos idiomas: 120 palabras.
- Semilla de partición: 23.
- Entrenamiento: 29,130 pares.
- Validación: 3,641 pares.
- Prueba: 3,642 pares.
- SHA-256 Test Audit ID: dbac04ac5648.

## Resultados preliminares

| Métrica | Modelo A | Modelo B | Modelo C | Modelo D |
|---|---:|---:|---:|---:|
| BLEU Global | 26.74 | 19.96 | 26.00 | 58.70 |
| BLEU Oraciones Medias | 26.93 | 20.17 | 26.17 | 58.66 |
| BLEU Oraciones Largas | 17.71 | 10.22 | 16.00 | 58.71 |

Los resultados iniciales muestran una ventaja del modelo preentrenado frente a las arquitecturas entrenadas desde cero.

El Transformer Base presenta mayor capacidad paramétrica que el Transformer Compacto, acompañada de evidencia de sobreajuste durante el entrenamiento.

Estas métricas corresponden a la versión inicial del experimento y están sujetas a validación metodológica.

## Estructura del repositorio

- notebooks/: Notebook principal con entrenamiento y evaluación.
- src/: Módulos de datos, arquitecturas y utilidades.
- results/: Métricas, historiales y visualizaciones.
- requirements.txt: Dependencias del proyecto.

## Instalación

    git clone https://github.com/EliasDB21/Proyecto_Final_Modulo_NLP.git
    cd Proyecto_Final_Modulo_NLP
    pip install -r requirements.txt

El notebook principal se encuentra en:

    notebooks/01_proyecto_nmt.ipynb

La versión inicial utiliza Google Colab y Google Drive para almacenar checkpoints. La configuración de rutas reproducibles se actualizará en la siguiente revisión.

## Almacenamiento de modelos

Los checkpoints, pesos entrenados y estados de optimizadores se conservan externamente debido a su tamaño.

El repositorio incluye los resultados experimentales ligeros, las curvas de aprendizaje y los mapas de atención.

## Estado del proyecto

Versión inicial: implementación, entrenamiento y evaluación de las cuatro arquitecturas.

Pendiente: validación final de métricas y mejoras de reproducibilidad.
