# Comparativa de modelos

Elección por **F1 macro en validación**; el test es la confirmación final.

| experimento   | modelo                                                      | modo                |   params_entrenables |   f1_macro_val |   f1_macro_test |   acc_test |   f1_negativo_test |   f1_neutro_test |   f1_positivo_test |   tiempo_preparacion_s |   inferencia_ms_100 |   n_train |
|:--------------|:------------------------------------------------------------|:--------------------|---------------------:|---------------:|----------------:|-----------:|-------------------:|-----------------:|-------------------:|-----------------------:|--------------------:|----------:|
| beto          | dccuchile/bert-base-spanish-wwm-cased                       | feature_extraction  |               199171 |         0.6746 |          0.6669 |     0.6657 |             0.7127 |           0.5447 |             0.7434 |                 1255.4 |              8982.9 |      9000 |
| beto_ft2      | dccuchile/bert-base-spanish-wwm-cased                       | fine_tuning_2_capas |             14374915 |         0.6692 |          0.6694 |     0.6657 |             0.7233 |           0.5619 |             0.7229 |                 1842.8 |              8711.8 |      3000 |
| distilbert_es | dccuchile/distilbert-base-spanish-uncased                   | feature_extraction  |               199171 |         0.6622 |          0.6671 |     0.6613 |             0.7101 |           0.5701 |             0.7211 |                  619.4 |              4619.1 |      9000 |
| minilm_multi  | sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | feature_extraction  |               100099 |         0.6536 |          0.6331 |     0.6363 |             0.6861 |           0.4907 |             0.7223 |                  397.1 |              2692.8 |      9000 |
| tfidf_logreg  | TF-IDF (1-2 gramas) + LogisticRegression                    | ml_clasico          |                88890 |         0.6484 |          0.6576 |     0.6577 |             0.6983 |           0.5516 |             0.7228 |                    7.5 |                 5.6 |      9000 |

**Ganador:** `beto` (dccuchile/bert-base-spanish-wwm-cased) · F1 macro val 0.6746 · test 0.6669 · 8983 ms por 100 reseñas

Mejora frente a la línea base TF-IDF: **+0.9 puntos** de F1 macro en test.