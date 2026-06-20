# Supervised Wine Data Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Hacer que el notebook supervisado parta explícitamente de la misma tabla clasificada del notebook no supervisado y documentar el flujo completo.

**Architecture:** El notebook seguirá siendo autocontenido: descargará Wine, unirá características y `target` en `df_train`, separará `X` e `y`, y entrenará XGBoost multiclase. UMAP y HDBSCAN solo se mencionarán como contexto y no formarán parte de las dependencias ni de la ejecución.

**Tech Stack:** Jupyter Notebook, Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, ucimlrepo y Markdown.

---

### Task 1: Validar el comportamiento esperado antes del cambio

**Files:**
- Test: `3_supervised_wine_classification_model.ipynb`

- [ ] **Step 1: Ejecutar una validación estructural que exija el flujo acordado**

```bash
python3 - <<'PY'
import json
from pathlib import Path

path = Path('3_supervised_wine_classification_model.ipynb')
notebook = json.loads(path.read_text(encoding='utf-8'))
source = '\n'.join(''.join(cell.get('source', [])) for cell in notebook['cells'])

required = [
    "df_train_raw = wine.data.features.copy()",
    "df_target_raw = wine.data.targets.copy()",
    "df_train_raw['target'] = df_target_raw['class']",
    "df_train = df_train_raw.copy()",
    "X = df_train.drop(columns='target')",
    "y_original = df_train['target'].copy()",
]
missing = [fragment for fragment in required if fragment not in source]
assert not missing, f'Falta el flujo acordado: {missing}'
PY
```

Expected: FAIL porque el notebook actual mantiene características y objetivo en estructuras separadas.

### Task 2: Alinear el notebook y conservar el modelo XGBoost

**Files:**
- Modify: `3_supervised_wine_classification_model.ipynb`

- [ ] **Step 1: Sustituir la carga por la tabla clasificada común**

La celda de carga contendrá exactamente este flujo base y sus validaciones:

```python
wine = fetch_ucirepo(id=109)
df_train_raw = wine.data.features.copy()
df_target_raw = wine.data.targets.copy()

if list(df_target_raw.columns) != ['class']:
    raise ValueError(f"Se esperaba la etiqueta 'class', se obtuvo {list(df_target_raw.columns)!r}")

df_train_raw['target'] = df_target_raw['class']
df_train = df_train_raw.copy()

if df_train.shape != (178, 14):
    raise ValueError(f'Se esperaba una tabla de dimensión (178, 14), se obtuvo {df_train.shape}')
if df_train['target'].nunique() != 3:
    raise ValueError(f"Se esperaban 3 clases, se encontraron {df_train['target'].nunique()}")

X = df_train.drop(columns='target')
y_original = df_train['target'].copy()
```

- [ ] **Step 2: Mostrar y comprobar las dimensiones de las particiones**

Después de `train_test_split`, añadir:

```python
split_sizes = pd.Series({
    'tabla completa': len(df_train),
    'entrenamiento': len(X_train),
    'prueba': len(X_test),
}, name='observaciones')
display(split_sizes.to_frame())

if len(X_train) + len(X_test) != len(df_train):
    raise RuntimeError('La partición no conserva todas las observaciones de df_train')
```

- [ ] **Step 3: Ajustar las explicaciones sin incorporar UMAP/HDBSCAN**

Actualizar las celdas Markdown para declarar que `target` procede de `df_target_raw['class']`, que `df_train` coincide con la tabla inicial del notebook 2 y que UMAP/HDBSCAN son el enfoque no supervisado alternativo, no dependencias ni generadores del objetivo.

- [ ] **Step 4: Ejecutar la validación estructural**

Run: el comando de Task 1.

Expected: PASS sin salida.

- [ ] **Step 5: Validar JSON, sintaxis y limpieza del notebook**

```bash
python3 - <<'PY'
import ast
import json
from pathlib import Path

notebook = json.loads(Path('3_supervised_wine_classification_model.ipynb').read_text(encoding='utf-8'))
for index, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code':
        ast.parse(''.join(cell['source']), filename=f'cell-{index}')
        assert cell.get('execution_count') is None
        assert cell.get('outputs') == []
source = '\n'.join(''.join(cell.get('source', [])) for cell in notebook['cells'])
assert 'import umap' not in source
assert 'import hdbscan' not in source
PY
```

Expected: PASS sin salida.

### Task 3: Crear la guía de estudio

**Files:**
- Create: `3_supervised_wine_classification_model.md`

- [ ] **Step 1: Escribir la guía basada en el notebook final**

Crear una guía en español que cubra: objetivo, dependencias, construcción de `df_train`, dimensiones, separación `X`/`y`, codificación, partición estratificada, imputación, `DMatrix`, validación cruzada, entrenamiento, métricas, importancia y contraste con UMAP/HDBSCAN.

- [ ] **Step 2: Verificar que la guía refleje los elementos críticos**

```bash
rg -n "df_train_raw|df_target_raw|df_train|178|target|XGBoost|UMAP|HDBSCAN" 3_supervised_wine_classification_model.md
```

Expected: cada concepto aparece al menos una vez y la guía afirma que UMAP/HDBSCAN no generan `target`.

### Task 4: Verificación integrada

**Files:**
- Verify: `3_supervised_wine_classification_model.ipynb`
- Verify: `3_supervised_wine_classification_model.md`

- [ ] **Step 1: Ejecutar el notebook si las dependencias están disponibles**

```bash
jupyter nbconvert --to notebook --execute 3_supervised_wine_classification_model.ipynb --output /tmp/3_supervised_wine_classification_model.executed.ipynb --ExecutePreprocessor.timeout=600
```

Expected: ejecución completa con 178 observaciones iniciales, 142 de entrenamiento, 36 de prueba y predicciones de tres clases.

- [ ] **Step 2: Revisar diferencias y espacios inválidos**

```bash
git diff --check -- 3_supervised_wine_classification_model.ipynb 3_supervised_wine_classification_model.md
git diff --stat -- 3_supervised_wine_classification_model.ipynb 3_supervised_wine_classification_model.md
```

Expected: `git diff --check` no informa errores y el resumen incluye únicamente los dos entregables.
