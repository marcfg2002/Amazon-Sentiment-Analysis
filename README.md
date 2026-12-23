# 🛒 Análisis de Sentimiento en Reseñas de Amazon

Práctica de **PLN + Transfer Learning + PyTorch + Streamlit**.

Clasificamos reseñas de productos de Amazon en español en **Negativo / Neutro / Positivo**.
Para ello usamos un **backbone Transformer preentrenado** y encima un **cabezal neuronal
hecho a mano** en PyTorch. Comparamos **una línea base clásica y 3 modelos** con el mismo
procedimiento y elegimos el mejor con métricas.

![Aplicación analizando seis reseñas](docs/app.png)

---

## 1. Por qué reseñas de Amazon

| | Proyecto de ejemplo (YouTube) | Este proyecto (Amazon) |
|---|---|---|
| Datos para entrenar | Tuits etiquetados | Reseñas etiquetadas por sus estrellas |
| Datos para predecir | Comentarios de YouTube (sin etiqueta) | Reseñas de Amazon |
| Cambio de dominio (*domain shift*) | **Sí**: entrena con tuits y predice sobre YouTube | **No**: entrena, valida y predice sobre el mismo tipo de texto |
| ¿Se puede medir el acierto real? | Solo sobre tuits | **Sí**, sobre reseñas reales |

Cada reseña trae su puntuación en estrellas, así que **la etiqueta viene gratis y la pone
el propio cliente**. No hace falta etiquetar a mano.

### Dataset

- **Fuente:** *Multilingual Amazon Reviews Corpus* (Keung et al., 2020), parte en español (amazon.es).
  El dataset original `amazon_reviews_multi` fue retirado de Hugging Face, así que usamos
  su copia pública [`SetFit/amazon_reviews_multi_es`](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_es)
  (200.000 reseñas de train, 5.000 de validación y 5.000 de test).
- **De estrellas a clases:** 1–2★ → Negativo · 3★ → Neutro · 4–5★ → Positivo.
- **Equilibrado:** al juntar estrellas, Negativo y Positivo tendrían el doble de ejemplos que
  Neutro. Por eso cogemos **la misma cantidad por clase** (y, dentro de cada clase, mitad
  de cada estrella).
- **Tamaño usado:** 9.000 reseñas de train (3.000 por clase), 1.500 de validación y 3.000 de test.
  Es suficiente para que el cabezal converja y se puede preparar en un portátil sin GPU.
- **Limpieza mínima:** se quitan URLs, espacios repetidos, textos de menos de 10 caracteres
  y duplicados. **Se conservan** acentos, emojis, mayúsculas y signos (`!!!`), porque
  también indican sentimiento.

---

## 2. Qué modelos comparamos y por qué

| # | Modelo | Checkpoint | Parámetros | Por qué lo probamos |
|---|---|---|---|---|
| 0 | **TF-IDF + Regresión Logística** | — | ~decenas de miles de pesos | Línea base de ML clásico: hay que demostrar que el deep learning aporta algo |
| 1 | **BETO** | `dccuchile/bert-base-spanish-wwm-cased` | 110 M | BERT entrenado solo con español. Debería ser el más fino con gramática y textos largos |
| 2 | **DistilBERT español** | `dccuchile/distilbert-base-spanish-uncased` | 67 M | Versión destilada (6 capas): más rápida y ligera a cambio de algo de precisión |
| 3 | **MiniLM multilingüe** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 118 M* | Dimensión oculta de 384 en vez de 768: el más rápido en CPU |

\* La mayoría de sus parámetros son el vocabulario multilingüe (250.000 tokens). La parte que calcula es pequeña.

**Modelos que descartamos y por qué:**

- **robertuito**: está entrenado con tuits (jerga, emojis, ironía). Las reseñas de Amazon
  son más formales, así que en teoría no es su terreno, y además pide GPU. Se puede lanzar como
  experimento de control con `python run_experiments.py --extra` para comprobarlo con datos.
- **xlm-roberta-base**: tiene 270 M de parámetros, demasiado para un portátil sin GPU.

### Montaje igual para todos (para que la comparación sea justa)

```text
reseña → tokenizador (max 128 tokens) → backbone CONGELADO → mean pooling → [768 o 384]
       → LayerNorm → Dropout(0.3) → Linear(→256) → GELU → Dropout(0.3) → Linear(256→3) → logits
```

- **Feature extraction:** el backbone está congelado y solo se entrena el cabezal (~0,1–0,2 % de los parámetros).
- **Embeddings precalculados:** como el backbone no cambia, pasamos cada reseña por él
  **una sola vez** y guardamos el vector en `cache/`. Luego el cabezal entrena en
  segundos por época. El resultado es idéntico a pasar el texto en cada época, pero mucho más rápido.
- **Mean pooling** en vez de [CLS]: hace la media de todos los tokens, así resume el tono
  de la reseña completa.
- **max_length = 128:** las reseñas tienen una media de 28 palabras, así que 128 tokens cubre casi todas sin cortar.
- **Mismo entrenamiento para todos:** AdamW (lr 1e-3, weight decay 0,01), batch 32, gradient
  clipping 1,0, early stopping con paciencia 4 sobre el **F1 macro de validación**, semilla 42.
- **Sin doble softmax:** el modelo devuelve logits y `CrossEntropyLoss` ya aplica log-softmax por dentro.
  La softmax solo se usa al predecir.

### Criterio para elegir el mejor

1. **F1 macro en validación**: decide el ganador. El test no se usa para elegir, solo para confirmar.
2. **F1 de la clase Neutro**: es la clase difícil (una reseña de 3★ mezcla cosas buenas y malas).
3. **Velocidad de inferencia** (ms por 100 reseñas en CPU): desempata y cuenta para la app.

¿Por qué F1 macro y no accuracy? Porque la accuracy puede quedar alta aunque el modelo falle
casi siempre en Neutro. El F1 macro da el mismo peso a las tres clases.

### Último paso: fine-tuning parcial del ganador

Con el mejor modelo descongelamos sus **2 últimas capas** y entrenamos con un learning rate
pequeño (2e-5), para ver si adaptar un poco el backbone al lenguaje de las reseñas mejora el resultado.

---

## 3. Resultados

Todos los experimentos se ejecutaron en CPU (2 núcleos, sin GPU) con los mismos datos:
9.000 reseñas de train, 1.500 de validación y 3.000 de test, equilibradas.

| Experimento | Modo | F1 macro val | **F1 macro test** | F1 Neutro test | Preparación | Inferencia (100 reseñas) |
|---|---|---|---|---|---|---|
| **BETO** ⭐ | Feature extraction | **0,675** | 0,667 | 0,545 | 21 min | 9,0 s |
| BETO + fine-tuning 2 capas | Fine-tuning parcial* | 0,669 | **0,669** | 0,562 | 31 min | 8,7 s |
| DistilBERT-es | Feature extraction | 0,662 | 0,667 | 0,570 | 10 min | 4,6 s |
| MiniLM multilingüe | Feature extraction | 0,654 | 0,633 | 0,491 | 7 min | 2,7 s |
| TF-IDF + Reg. Logística | ML clásico | 0,648 | 0,658 | 0,552 | 8 s | 0,006 s |

\* Con 3.000 reseñas de train y 3 épocas, por lo lento que es en CPU (~10 min por época).

![Comparativa](results/comparativa.png)

### Conclusiones

1. **Ganador: BETO.** Tiene el mejor F1 macro en validación (0,675), que es el criterio
   que fijamos antes de ver el test. Era lo esperable: está entrenado solo con español, igual que las reseñas.
2. **DistilBERT-es empata en test (0,667) siendo el doble de rápido.** Si la app tuviera que
   procesar miles de reseñas en un portátil, sería la opción práctica. Es la mejor alternativa calidad/velocidad.
3. **MiniLM es el más rápido pero el peor**, sobre todo en Neutro (0,49). Su espacio de
   embeddings está pensado para similitud de frases, no para captar matices de opinión.
4. **Con el backbone congelado, el Transformer mejora poco a TF-IDF (+0,9 puntos).** Los
   embeddings de un BERT genérico no están entrenados para sentimiento, y el cabezal solo puede
   aprovechar lo que ya contienen. Además, en reseñas las palabras clave ("roto", "perfecto",
   "devolver") pesan mucho, que es justo lo que TF-IDF capta bien.
5. **El fine-tuning parcial sube un poco el test (0,669) y el F1 de Neutro (+1,7 puntos)**, aunque
   no supera a BETO congelado en validación. Con CPU solo pudimos usar 3.000 reseñas y 3 épocas. Es
   la vía más prometedora para mejorar: más datos, más capas descongeladas y una GPU (por ejemplo, Google Colab).
6. **La clase difícil es Neutro** (ver matriz de confusión). Los errores casi nunca confunden
   Positivo con Negativo (3–5 %). Se concentran entre Neutro y los extremos, lo cual tiene sentido
   porque una reseña de 3★ suele mezclar pros y contras.

![Matriz de confusión BETO](results/beto/matriz_confusion_test.png)


---

## 4. Instalación y uso

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Requiere Python 3.11 o posterior.

```bash
python prepare_data.py                    # 1. descarga y prepara las reseñas → data/
python run_experiments.py                 # 2. línea base + 3 modelos + comparativa → results/
python run_experiments.py --finetune      # 3. (opcional) fine-tuning parcial del ganador
streamlit run app.py                      # 4. dashboard
```

Prueba rápida de que todo funciona (300 ejemplos, ~2 min): `python run_experiments.py --quick`

Experimentos sueltos:

```bash
python train.py --model beto                                 # un modelo
python train.py --model beto --optimizer SGD --name beto_sgd # comparar optimizadores
python train.py --model beto --unfreeze-layers 2 --epochs 3  # fine-tuning parcial
python compare.py                                            # rehacer la tabla
```

### Archivos

| Archivo | Qué hace |
|---|---|
| `config.py` | Rutas, clases, mapeo de estrellas y lista de modelos |
| `prepare_data.py` | Descarga, convierte a 3 clases, equilibra y limpia → `data/amazon_es_3clases.csv` |
| `baseline.py` | TF-IDF + Regresión Logística (C elegido en validación) |
| `model_architecture.py` | Backbone + mean pooling + cabezal MLP; guardar y cargar checkpoints; predicción |
| `train.py` | Embeddings en caché, bucle de entrenamiento, early stopping, métricas y gráficas |
| `run_experiments.py` | Lanza todos los experimentos y la comparativa |
| `compare.py` | Tabla comparativa, gráfica y elección del ganador |
| `visualization.py` | Gráficas en Matplotlib |
| `app.py` | Dashboard en Streamlit |
| `fuentes_url.py` | Lee reseñas desde una URL: página web o fichero CSV, JSON o TXT |

### Salidas (`results/`)

- `<experimento>/report.json`: configuración, métricas de validación y test, tiempos e historial por época.
- `<experimento>/curvas.png` y `matriz_confusion_test.png`.
- `<experimento>/checkpoint.pt`: guarda solo el cabezal y las capas descongeladas (unos 1 MB en feature extraction).
- `comparativa.csv`, `comparativa.md`, `comparativa.png` y `mejor_modelo.txt`.

### La app

Hay dos formas de darle reseñas:

- **Desde una URL** (pestaña por defecto): una página web que marque sus reseñas con
  schema.org (`itemprop="reviewBody"`) o con atributos de reseña, o un fichero público en
  CSV, TSV, JSON o TXT (por ejemplo, un CSV en GitHub o una hoja de Google publicada como CSV).
  Si la página no marca sus reseñas, se analizan sus párrafos de texto. Lo hace `fuentes_url.py`.
- **Pegando reseñas**, una por línea.

La app muestra cuántas reseñas son positivas, neutras y negativas, un gráfico de reparto,
la polaridad media (P(Positivo) − P(Negativo)), las reseñas dudosas (confianza < 0,5) y una
tarjeta por reseña con su confianza, filtrable por sentimiento. Los resultados se pueden
descargar en CSV. El modelo se carga con `@st.cache_resource` y siempre en `model.eval()` +
`torch.no_grad()`, para que el Dropout no dé resultados distintos cada vez.

Si se cambia de modelo en la barra lateral, las mismas reseñas se vuelven a clasificar con el nuevo,
así se pueden comparar. La lectura por URL solo acepta direcciones públicas: rechaza `localhost` y las
redes internas, también cuando se llega a ellas por una redirección.

> Amazon responde con una comprobación anti-bots a las descargas automáticas y sus condiciones
> de uso no permiten el scraping. La app no intenta saltarse esa comprobación: si una URL de
> Amazon llega bloqueada, lo avisa y propone pegar las reseñas a mano.

```bash
python -m pytest tests          # lectura por URL, app y modelo TF-IDF (no necesitan red)
```

---

## 5. Limitaciones

- **El Neutro es ambiguo por naturaleza:** una reseña de 3★ puede ser "bien pero caro" o
  "regular". Hasta una persona dudaría, así que hay un límite de acierto que no depende del modelo.
- **Las estrellas no siempre encajan con el texto:** a veces alguien pone 1★ porque el envío
  llegó tarde y luego elogia el producto. Eso mete ruido en las etiquetas.
- **Solo español de amazon.es:** con reseñas de otras webs o con mucha jerga, el rendimiento puede bajar.
