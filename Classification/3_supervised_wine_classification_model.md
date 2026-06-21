# Guía de estudio: clasificación supervisada de Wine con XGBoost

Documento asociado a `3_supervised_wine_classification_model.ipynb`.

## 1. Qué aprenderás

Este notebook entrena un modelo supervisado para predecir uno de los tres cultivares del dataset Wine. Estudiarás:

- cómo construir una tabla que reúna características y `target`;
- diferencia entre las variables predictoras `X` y el objetivo `y`;
- división estratificada en entrenamiento y prueba;
- codificación de clases para XGBoost;
- validación cruzada y selección de hiperparámetros;
- evaluación multiclase mediante probabilidades, métricas y matriz de confusión.

## 2. Relación con el notebook no supervisado

El punto de partida coincide con la tabla preparada al inicio de `2_unsupervised_classification_model.ipynb`. Ambos notebooks descargan las mismas 178 observaciones y 13 características químicas de Wine.

La diferencia está en el uso posterior de los datos:

- el notebook 2 usa UMAP y HDBSCAN para buscar agrupaciones sin entregar las clases al algoritmo;
- el notebook 3 utiliza la clase conocida como `target` y entrena XGBoost para predecirla.

UMAP y HDBSCAN pertenecen al análisis no supervisado alternativo. No se importan ni se ejecutan en el notebook 3 y tampoco generan su `target`.

## 3. Dependencias y ejecución

Se requieren `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `xgboost` y `ucimlrepo`. La descarga desde UCI necesita conexión a Internet.

Ejecuta las celdas en orden. `RANDOM_STATE = 42` permite reproducir la partición y las operaciones aleatorias del entrenamiento.

## 4. Construcción de la tabla clasificada

La carga reproduce explícitamente el flujo utilizado en el notebook 2:

```python
wine = fetch_ucirepo(id=109)
df_train_raw = wine.data.features.copy()
df_target_raw = wine.data.targets.copy()

df_train_raw['target'] = df_target_raw['class']
df_train = df_train_raw.copy()
```

`df_train_raw` recibe la etiqueta real descargada por separado. Después, `df_train` se crea como una copia independiente para trabajar sin alterar accidentalmente la referencia inicial.

La dimensión esperada de `df_train` es `(178, 14)`:

- 178 filas u observaciones;
- 13 columnas con características químicas;
- una columna adicional llamada `target`.

El notebook valida estas dimensiones y comprueba que `target` contenga exactamente tres clases.

## 5. Separación entre características y objetivo

En aprendizaje supervisado se distingue entre las entradas y la respuesta que debe aprender el modelo:

```python
X = df_train.drop(columns='target')
y_original = df_train['target'].copy()
```

`X` contiene exclusivamente las 13 propiedades químicas. `y_original` contiene el cultivar conocido de cada observación. Incluir `target` dentro de `X` produciría fuga de información: el modelo recibiría como entrada la respuesta que intenta predecir.

## 6. Análisis exploratorio

`X.describe().T` resume rangos, medias y dispersión. También se cuenta la cantidad de valores ausentes y se estudia la distribución de `target`.

Las tres clases no tienen exactamente la misma frecuencia. Por eso la partición posterior utiliza estratificación: intenta conservar una proporción semejante de cada clase en entrenamiento y prueba.

## 7. Codificación de las clases

Las clases originales de UCI son `1`, `2` y `3`. XGBoost con `multi:softprob` espera índices consecutivos que comiencen en cero. `LabelEncoder` realiza esta transformación:

```python
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_original)
```

El mapeo resultante es:

| Clase original | Índice XGBoost |
|---:|---:|
| 1 | 0 |
| 2 | 1 |
| 3 | 2 |

Este cambio no inventa nuevas clases; solo adapta su representación al formato requerido por el modelo.

## 8. División en entrenamiento y prueba

La tabla se divide antes de ajustar el modelo:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)
```

Con 178 observaciones y un 20 % de prueba se obtienen 142 registros de entrenamiento y 36 de prueba. No se pierden valores:

```text
142 + 36 = 178
```

El notebook muestra esos tamaños y verifica la igualdad. La diferencia en la cantidad visible de valores se debe únicamente a que cada partición contiene una parte de la tabla original.

## 9. Imputación sin fuga de información

Aunque Wine normalmente no contiene valores ausentes, el notebook incorpora una protección:

```python
train_medians = X_train.median(numeric_only=True)
X_train = X_train.fillna(train_medians)
X_test = X_test.fillna(train_medians)
```

Las medianas se calculan solamente con entrenamiento. Usar información del conjunto de prueba para preparar el modelo contaminaría la evaluación.

XGBoost se basa en árboles y no necesita `StandardScaler`: cada división compara el valor de una característica con un umbral, por lo que las diferencias de escala no dominan distancias como sucede en UMAP o HDBSCAN.

## 10. DMatrix y configuración de XGBoost

La API nativa de XGBoost utiliza `DMatrix`:

```python
dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=list(X.columns))
dtest = xgb.DMatrix(X_test, label=y_test, feature_names=list(X.columns))
```

Los parámetros fundamentales son:

- `objective='multi:softprob'`: devuelve una probabilidad para cada clase;
- `num_class=3`: declara las tres clases posibles;
- `eval_metric='mlogloss'`: mide la calidad de las probabilidades multiclase;
- `tree_method='hist'`: usa un algoritmo eficiente para construir los árboles;
- `seed=42`: contribuye a la reproducibilidad.

## 11. Validación cruzada

La selección de hiperparámetros se realiza únicamente con `dtrain`. Se comparan valores de profundidad, tasa de aprendizaje y proporciones de filas y columnas utilizadas por cada árbol.

`xgb.cv` crea cinco pliegues estratificados y `early_stopping_rounds` detiene configuraciones que dejan de mejorar. La configuración seleccionada es la que obtiene el menor `test-mlogloss-mean`.

El conjunto de prueba permanece fuera de esta búsqueda. Así conserva su función de evaluación final independiente.

## 12. Entrenamiento y probabilidades

El modelo final se entrena con la mejor configuración encontrada:

```python
model = xgb.train(
    params=best_params,
    dtrain=dtrain,
    num_boost_round=best_iteration,
)
```

`model.predict(dtest)` produce una matriz de 36 filas y 3 columnas. Cada fila contiene las probabilidades de las clases y debe sumar aproximadamente uno. `argmax` selecciona el índice con mayor probabilidad.

Las predicciones codificadas se transforman nuevamente a las clases originales mediante `label_encoder.inverse_transform` para facilitar su interpretación.

## 13. Métricas multiclase

El notebook calcula:

- **accuracy:** proporción total de predicciones correctas;
- **precision macro:** precisión calculada por clase y promediada con el mismo peso;
- **recall macro:** capacidad media para recuperar observaciones de cada clase;
- **F1 macro:** equilibrio medio entre precision y recall;
- **ROC-AUC one-vs-rest:** capacidad de separar cada clase frente a las restantes usando probabilidades;
- **matriz de confusión:** distribución de clases reales y predichas;
- **classification report:** detalle de precision, recall, F1 y soporte por clase.

Las métricas macro son útiles porque cada clase recibe la misma importancia, aunque sus frecuencias sean diferentes.

## 14. Importancia de características

La importancia por `gain` resume cuánto mejora la función objetivo cuando una característica participa en las divisiones de los árboles.

Es una propiedad del modelo ajustado, no una demostración de causalidad. Una característica importante para predecir el cultivar no necesariamente causa que el vino pertenezca a esa clase.

## 15. Puntos de atención

- Usa `target` como `y`, nunca como parte de `X`.
- Comprueba la tabla completa antes de dividir: debe contener 178 observaciones.
- No interpretes 142 registros de entrenamiento como pérdida de datos; los otros 36 están reservados para prueba.
- Aprende imputaciones y otras transformaciones únicamente con entrenamiento.
- No uses el conjunto de prueba para seleccionar hiperparámetros.
- No confundas las clases reales con los clústeres: UMAP/HDBSCAN no intervienen en este modelo.
- Conserva el mapeo entre las clases originales y los índices internos de XGBoost.

## 16. Resumen

El flujo es: descargar Wine, unir características y `target` en `df_train`, verificar sus 178 observaciones, separar `X` e `y`, codificar las tres clases, dividir con estratificación, seleccionar hiperparámetros mediante validación cruzada, entrenar XGBoost y evaluar sobre prueba.

Este es un problema supervisado porque la clase real ya está tabulada y se entrega al modelo durante el entrenamiento. El análisis UMAP/HDBSCAN del notebook 2 es un enfoque distinto y no genera el objetivo utilizado aquí.
