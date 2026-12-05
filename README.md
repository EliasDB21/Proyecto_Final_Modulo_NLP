# De Cero a Preentrenado: Evaluación Comparativa de Arquitecturas NMT

Proyecto Final Integrador — Procesamiento de Lenguaje Natural (TC3009C).

Concentración en Inteligencia Artificial Avanzada para la Ciencia de Datos.

Tecnológico de Monterrey.

### Integrantes

| Nombre | Matrícula |
|---|---|
| Yamil Elias Del Blanco Chavez | A00838610 |
| Alejandro Rojas Castro | A00839067 |

## 1. Objetivo del proyecto

El objetivo de este proyecto es implementar, entrenar y comparar cuatro modelos de traducción automática neuronal de inglés a español.

Se busca analizar cómo influyen la arquitectura, los mecanismos de atención, la cantidad de parámetros y el aprendizaje por transferencia en la calidad de traducción, el sobreajuste y el costo computacional.

## 2. Modelos implementados

| Modelo | Arquitectura | Entrenamiento | Parámetros |
|---|---|---|---:|
| A | BiLSTM Encoder-Decoder con atención Luong | Desde cero | 14,224,988 |
| B | Transformer Compacto | Desde cero | 3,686,876 |
| C | Transformer Base | Desde cero | 55,159,132 |
| D | Helsinki-NLP/opus-mt-en-es | Fine-Tuning | 77,943,296 |

### Modelo A: BiLSTM

Utiliza un encoder bidireccional y un decoder autorregresivo con atención dinámica de producto punto. El entrenamiento utiliza Teacher Forcing y mecanismos de empaquetamiento y enmascaramiento de secuencias para manejar el padding.

### Modelo B: Transformer Compacto

Utiliza una arquitectura Encoder-Decoder basada en Multi-Head Self-Attention y Cross-Attention, con una configuración reducida para limitar la cantidad de parámetros.

### Modelo C: Transformer Base

Utiliza la misma arquitectura general que el Modelo B, pero con una mayor cantidad de capas, cabezas de atención y dimensiones internas.

En ambos Transformers, la matriz de codificación posicional tiene dimensiones `(1, max_seq_len, d_model)` y se utiliza `x.size(1)` para identificar la longitud de la secuencia, garantizando compatibilidad con `batch_first=True`.

### Modelo D: Fine-Tuning

Utiliza el modelo preentrenado `Helsinki-NLP/opus-mt-en-es`, que se ajusta utilizando el conjunto de entrenamiento del proyecto.

Se evaluaron dos configuraciones de hiperparámetros y se seleccionó aquella con menor pérdida de validación.

## 3. Conjunto de datos

Se utiliza el corpus paralelo inglés-español Tatoeba/ManyThings.

Fuente: https://www.manythings.org/anki/

El procesamiento de los datos sigue el protocolo establecido en las instrucciones del proyecto:

- Lectura de las primeras dos columnas de spa.txt.
- Selección de oraciones en inglés de entre 8 y 120 palabras.
- Selección de oraciones en español de hasta 120 palabras.
- Mezcla determinista utilizando la semilla 23.
- Partición de los datos en 80% entrenamiento, 10% validación y 10% prueba.

### Auditoría de datos

| Partición | Número de observaciones |
|---|---:|
| Entrenamiento | 29,130 |
| Validación | 3,641 |
| Prueba | 3,642 |
| Total | 36,413 |

**SHA-256 Test Audit ID: `dbac04ac5648`**

SHA-256 completo del archivo spa.txt:

`eb9502b1ce4c6f2342795343c1f119f167f48c58af3e45d98a6ae0f16f0984f1`

### Vocabularios

Los vocabularios de los modelos A, B y C se construyen exclusivamente con el conjunto de entrenamiento.

| Característica | Valor |
|---|---:|
| Vocabulario inglés | 5,453 tokens |
| Vocabulario español | 8,028 tokens |
| Frecuencia mínima | 2 |
| Índice de padding | 0 |

Las palabras desconocidas se representan mediante el token `<unk>`.

El conjunto de prueba no se utiliza para entrenar los modelos, seleccionar hiperparámetros ni seleccionar checkpoints.

## 4. Configuración experimental

### Modelos Transformer entrenados desde cero

| Hiperparámetro | Modelo B | Modelo C |
|---|---:|---:|
| d_model | 128 | 512 |
| Cabezas de atención | 4 | 8 |
| d_ff | 512 | 2048 |
| Capas | 2 | 6 |
| Dropout | 0.1 | 0.1 |
| Learning rate | 0.0005 | 0.0001 |
| Batch size | 64 | 64 |
| Épocas | 20 | 20 |

### Configuraciones del Modelo D

| Hiperparámetro | Configuración 1 | Configuración 2 |
|---|---:|---:|
| Learning rate | 0.00002 | 0.00005 |
| Warmup ratio | 0.10 | 0.05 |
| Weight decay | 0.01 | 0.05 |
| Batch size | 32 | 32 |
| Épocas | 3 | 3 |
| Mejor época | 2 | 2 |
| Mejor Validation Loss | 0.551678 | 0.571840 |

Se seleccionó la configuración 1 porque obtuvo una menor pérdida de validación.

Aunque la configuración 2 obtuvo una menor pérdida de entrenamiento, presentó una mayor pérdida de validación.

## 5. Metodología de evaluación

### BLEU

La calidad de traducción se evalúa utilizando Corpus BLEU mediante SacreBLEU.

Se aplica la misma normalización a las traducciones generadas por los cuatro modelos y a las referencias originales, incluyendo la conversión a minúsculas y la eliminación de acentos y signos de puntuación.

Se calculan tres métricas:

- BLEU global sobre las 3,642 oraciones de prueba.
- BLEU de oraciones medias, de 8 a 18 palabras.
- BLEU de oraciones largas, de más de 18 palabras.

| Subconjunto | Observaciones |
|---|---:|
| Oraciones medias | 3,611 |
| Oraciones largas | 31 |

Los modelos A, B y C utilizan decodificación greedy con un máximo de 80 pasos de generación.

El Modelo D utiliza beam search con cuatro haces y un máximo de 128 nuevos tokens.

### Loss y perplejidad

La pérdida se calcula mediante Cross-Entropy Loss, considerando únicamente los tokens válidos y excluyendo padding.

La evaluación utiliza las secuencias objetivo desplazadas y Teacher Forcing cuando corresponde.

La perplejidad se calcula como la exponencial de la pérdida promedio por token.

### Latencia de inferencia

Para comparar los tiempos de inferencia se utiliza el siguiente protocolo:

- GPU Tesla T4.
- Batch size de 1 para los cuatro modelos.
- Las mismas 300 oraciones de prueba.
- Selección determinista con semilla 23.
- Calentamiento con 10 oraciones de validación.
- Sincronización de CUDA antes y después de cada medición.
- Inclusión del tiempo de tokenización, generación y decodificación.
- Exclusión del tiempo de carga de los modelos.

Se reporta la latencia promedio en milisegundos por oración.

Los tiempos por época se obtienen de los historiales originales de entrenamiento en GPU.

## 6. Resultados experimentales

### Cuadro 1. Comparación de los cuatro modelos

| Métrica | Modelo A | Modelo B | Modelo C | Modelo D |
|---|---:|---:|---:|---:|
| BLEU Global | 31.26 | 19.96 | 26.00 | 58.70 |
| BLEU Medias (8-18) | 31.48 | 20.17 | 26.17 | 58.66 |
| BLEU Largas (>18) | 21.17 | 10.22 | 16.00 | 58.71 |
| Test Loss | 1.9491 | 2.3715 | 2.0696 | 0.5286 |
| Perplejidad | 7.02 | 10.71 | 7.92 | 1.70 |
| Parámetros entrenables | 14,224,988 | 3,686,876 | 55,159,132 | 77,943,296 |
| Tiempo por época (s) | 53.15 | 12.85 | 40.13 | 74.64 |
| Latencia (ms/oración) | 70.17 | 46.04 | 140.00 | 119.37 |

Los resultados corresponden a la ejecución final del notebook utilizando los mejores checkpoints seleccionados mediante la pérdida de validación.

### Curvas de aprendizaje

![Curvas de aprendizaje](results/curvas_aprendizaje_4_modelos.png)

| Modelo | Mejor época | Mejor Validation Loss | Diagnóstico |
|---|---:|---:|---|
| A | 11 | 1.946306 | Sobreajuste moderado |
| B | 19 | 2.348517 | Estabilización gradual |
| C | 13 | 2.044100 | Sobreajuste pronunciado |
| D | 2 | 0.551678 | Estabilización rápida y sobreajuste incipiente |

El Modelo A comienza a mostrar señales de sobreajuste después de alcanzar su mejor pérdida de validación.

El Modelo B mantiene una reducción gradual de ambas pérdidas durante prácticamente todo el entrenamiento.

El Modelo C presenta el sobreajuste más evidente. Después de la época 13, su pérdida de entrenamiento disminuye aproximadamente 58.31%, mientras que su pérdida de validación aumenta 7.80%.

El Modelo D alcanza su mejor pérdida de validación en solamente dos épocas de ajuste fino y presenta un incremento marginal durante la tercera época.

### Mapas de atención

#### Modelo A: Atención dinámica Luong

![Atención Modelo A](results/heatmap_modelo_a.png)

#### Modelo C: Cross-Attention

![Atención Modelo C](results/heatmap_modelo_c.png)

Los mapas muestran los pesos de atención entre los tokens de entrada y los tokens generados durante la traducción.

Para el Modelo C se utiliza la atención cruzada de la última capa del decoder, promediada entre sus cabezas.

En el ejemplo seleccionado, el Modelo A presenta pesos de atención más concentrados, mientras que el Modelo C muestra una distribución más dispersa.

Estas diferencias deben interpretarse considerando que ambos modelos utilizan mecanismos de atención diferentes.

### Análisis cualitativo

Se seleccionaron cinco oraciones del conjunto de prueba mediante un criterio determinista basado en su longitud.

Las oraciones contienen 8, 12, 17, 22 y 35 palabras.

Cada oración fue traducida por los cuatro modelos, obteniendo un total de 20 traducciones.

Los resultados completos se encuentran en:

- [Traducciones en CSV](results/qualitative_analysis.csv)
- [Traducciones en JSON](results/qualitative_analysis.json)

En los ejemplos seleccionados, los modelos entrenados desde cero presentan errores relacionados con palabras desconocidas, omisión de información, repetición y pérdida de significado.

El Modelo D conserva mejor el significado y la estructura de las oraciones, incluyendo aquellas de mayor longitud.

## 7. Principales hallazgos

1. El Modelo D obtiene el mejor BLEU global, con 58.70 puntos. Esto muestra la ventaja del aprendizaje por transferencia en nuestro experimento.

2. El Modelo A obtiene el mejor desempeño entre los modelos entrenados desde cero, con un BLEU global de 31.26.

3. El Modelo C contiene aproximadamente 15 veces más parámetros que el Modelo B. Aunque obtiene una mejor calidad de traducción, también presenta mayor sobreajuste.

4. El Modelo B obtiene la menor latencia de inferencia, con 46.04 milisegundos por oración, pero presenta el menor BLEU.

5. Los tres modelos entrenados desde cero muestran una disminución importante de BLEU en las oraciones largas.

6. El Modelo D mantiene resultados similares entre ambos grupos de longitud, aunque el reducido número de oraciones largas limita esta conclusión.

7. Una mayor cantidad de parámetros no garantiza una mejor capacidad de generalización.

## 8. Estructura del repositorio

```
Proyecto_Final_Modulo_NLP/
├── notebooks/
│   └── 01_proyecto_nmt.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   └── utils.py
├── results/
│   ├── cuadro_1_resultados.json
│   ├── cuadro_1_resultados.csv
│   ├── evaluation_audit.json
│   ├── latency_benchmark.json
│   ├── curvas_aprendizaje.png
│   ├── curvas_aprendizaje_4_modelos.png
│   ├── learning_curves_analysis.csv
│   ├── modelo_d_configuraciones.csv
│   ├── heatmap_modelo_a.png
│   ├── heatmap_modelo_c.png
│   ├── attention_analysis.json
│   ├── qualitative_analysis.json
│   ├── qualitative_analysis.csv
│   └── Historiales de entrenamiento
├── requirements.txt
├── .gitignore
└── README.md
```

### Descripción de los archivos principales

- `data.py`: descarga, procesamiento y partición de datos, construcción de vocabularios y preparación de datasets.
- `models.py`: implementación de las arquitecturas entrenadas desde cero.
- `utils.py`: funciones de evaluación, inferencia, almacenamiento de checkpoints y visualización.
- `01_proyecto_nmt.ipynb`: entrenamiento, recuperación de modelos y evaluación experimental.
- `requirements.txt`: dependencias necesarias para ejecutar el proyecto.
- `results/`: resultados, gráficas, historiales y evidencia experimental.

## 9. Instrucciones de reproducción

El proyecto permite dos modalidades de ejecución:

- Recuperar los modelos previamente entrenados y realizar la evaluación.
- Entrenar nuevamente los cuatro modelos.

Se recomienda utilizar una GPU compatible con CUDA.

### 9.1. Clonar el repositorio

```bash
git clone https://github.com/EliasDB21/Proyecto_Final_Modulo_NLP.git
cd Proyecto_Final_Modulo_NLP
```

### 9.2. Instalar las dependencias

```bash
python -m pip install -r requirements.txt
python -m pip install jupyter
```

### 9.3. Recuperar los modelos entrenados

El notebook está configurado inicialmente con:

```python
TRAIN_FROM_SCRATCH = False
```

Esta configuración permite cargar los modelos entrenados sin repetir el entrenamiento.

Los checkpoints se almacenan fuera de GitHub debido a su tamaño.

Para utilizar esta modalidad, descargar los checkpoints y los historiales de entrenamiento desde el siguiente enlace:

**[Descargar checkpoints de los cuatro modelos (Google Drive)](https://drive.google.com/file/d/16riE4CnnZCPo79n_Xrm86-OeSeNZOfD8/view?usp=sharing)**

Instrucciones:

1. Descargar el archivo `proyecto_nmt_checkpoints.zip`.
2. Extraer su contenido en el directorio donde se encuentra el repositorio.
3. Verificar que la carpeta `proyecto_nmt_outputs` quede junto a la carpeta del repositorio.
4. Mantener `TRAIN_FROM_SCRATCH = False`.
5. Ejecutar el notebook completo.

De esta manera es posible reproducir la evaluación experimental sin volver a entrenar los modelos.

La estructura esperada es:

```
directorio_de_trabajo/
├── Proyecto_Final_Modulo_NLP/
└── proyecto_nmt_outputs/
```

La carpeta `proyecto_nmt_outputs` debe contener:

```
proyecto_nmt_outputs/
├── modelo_a_bilstm_best.pt
├── modelo_b_transformer_compacto_best.pt
├── modelo_c_transformer_base_best.pt
├── modelo_d_cfg1_best/
├── modelo_d_cfg2_best/
├── modelo_a_bilstm_history.json
├── modelo_b_transformer_compacto_history.json
├── modelo_c_transformer_base_history.json
├── modelo_d_cfg1_history.json
└── modelo_d_cfg2_history.json
```

Los directorios de los modelos D deben conservar todos sus archivos de configuración, tokenización y pesos.

### 9.4. Configuración de almacenamiento

El proyecto permite utilizar almacenamiento local, Google Drive dentro de Colab o una ruta personalizada.

Las variables de entorno disponibles son:

- `NMT_STORAGE_MODE`: modalidad de almacenamiento.
- `NMT_PROJECT_DIR`: ubicación del repositorio.
- `NMT_OUTPUT_DIR`: ubicación personalizada de los resultados y checkpoints.

Por defecto se utiliza almacenamiento local.

### 9.5. Entrenar los modelos desde cero

Para repetir el entrenamiento, modificar la configuración del notebook:

```python
TRAIN_FROM_SCRATCH = True
```

Debe utilizarse una carpeta de outputs nueva y vacía para evitar sobrescribir resultados anteriores.

Esta modalidad requiere descargar el corpus y el modelo preentrenado de Hugging Face.

### 9.6. Ejecutar el notebook

Desde Google Colab o Jupyter, abrir:

```
notebooks/01_proyecto_nmt.ipynb
```

En Jupyter también puede abrirse mediante:

```bash
jupyter notebook notebooks/01_proyecto_nmt.ipynb
```

Ejecutar las celdas en orden.

El notebook realiza la preparación de datos, el entrenamiento o recuperación de modelos, la evaluación cuantitativa, la generación de mapas de atención y el análisis cualitativo.

Cada nueva evaluación se guarda en una carpeta independiente dentro de:

```
proyecto_nmt_outputs/evaluations/
```

Esto permite conservar los resultados originales sin sobrescribirlos.

## 10. Reproducibilidad

El notebook final fue ejecutado completamente desde un kernel independiente en modo recuperación de checkpoints.

| Característica | Valor |
|---|---|
| GPU | NVIDIA Tesla T4 |
| VRAM total | 14.56 GB |
| PyTorch | 2.14.1+cu130 |
| Tiempo de ejecución | 19.13 minutos |

El repositorio incluye el notebook ejecutado con sus salidas visibles.

El archivo `results/evaluation_audit.json` contiene información sobre la integridad de los datos, los vocabularios, los checkpoints y las funciones de evaluación.

Durante la revisión del proyecto se corrigió la metodología de cálculo de Loss y perplejidad y se estableció un protocolo común para medir la latencia.

La evaluación final del Modelo A obtuvo un BLEU global de 31.26, frente al resultado preliminar de 26.74. Se verificó que la función de decodificación y los historiales de entrenamiento no habían cambiado. No se determinó la causa exacta de esta diferencia y no se realizó un nuevo entrenamiento.

## 11. Limitaciones

- El conjunto de prueba contiene solamente 31 oraciones de más de 18 palabras. Los resultados de este grupo deben interpretarse con cautela.

- El Modelo D utiliza una tokenización diferente a los modelos entrenados desde cero, por lo que sus valores de Loss y perplejidad no son directamente comparables.

- Los modelos utilizan diferentes estrategias de generación. Las comparaciones de latencia y BLEU corresponden a los sistemas implementados y no exclusivamente a sus arquitecturas.

- Los modelos B y C utilizan diferentes tasas de aprendizaje, además de diferentes cantidades de parámetros.

- No se puede descartar que el modelo preentrenado haya tenido exposición previa a oraciones similares a las del conjunto de prueba.

- Los tiempos de inferencia pueden variar dependiendo del hardware y las condiciones de ejecución.

- La modalidad de recuperación fue validada mediante una ejecución integral. No se repitió el entrenamiento completo después de las modificaciones finales de reproducibilidad.

## 12. Referencias

- Vaswani et al. (2017). Attention Is All You Need.
  https://arxiv.org/abs/1706.03762

- Luong et al. (2015). Effective Approaches to Attention-based Neural Machine Translation.
  https://arxiv.org/abs/1508.04025

- Post, M. (2018). A Call for Clarity in Reporting BLEU Scores.
  https://arxiv.org/abs/1804.08771

- Tatoeba/ManyThings Parallel Corpus.
  https://www.manythings.org/anki/

- Helsinki-NLP/opus-mt-en-es.
  https://huggingface.co/Helsinki-NLP/opus-mt-en-es
