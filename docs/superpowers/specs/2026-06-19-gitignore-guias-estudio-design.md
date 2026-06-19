# Diseño: `.gitignore` y guías de estudio para notebooks

## Objetivo

Facilitar el estudio de los ejemplos prácticos del Máster en Ingeniería de Automatización con IA Agéntica. Cada notebook tendrá una guía independiente que explique su propósito, conceptos y código sin sustituir la ejecución práctica del archivo original.

## Alcance

- Crear un único `.gitignore` en la raíz, aplicable a todas las carpetas.
- Crear una guía Markdown por cada notebook Jupyter existente.
- Mantener cada guía junto al notebook y usar el mismo nombre base.
- No modificar los notebooks.
- No crear una guía para el PDF de la carpeta `ML`.

## Archivos previstos

- `.gitignore`
- `Classification/1_supervised_classification_model.md`
- `Classification/2_unsupervised_classification_model.md`
- `ML/1_manual_neural_network_model.md`
- `ML/1_red_neuronal_desde_cero.md`

## Estructura de las guías

Cada documento se escribirá como material de estudio y contendrá:

1. objetivo y problema que resuelve;
2. conceptos previos necesarios;
3. dependencias y forma de ejecución;
4. recorrido ordenado por las etapas del notebook;
5. fragmentos representativos del código original;
6. explicación de qué hace el código y por qué se usa;
7. interpretación de resultados y métricas;
8. errores o puntos de atención relevantes;
9. preguntas y ejercicios para reforzar el aprendizaje;
10. resumen de los conocimientos adquiridos.

Los fragmentos serán selectivos. No se copiará el notebook completo ni se inventarán resultados que no estén respaldados por su contenido.

## Contenido específico

- La guía de clasificación supervisada explicará el conjunto Adult, preparación de datos, desbalance, XGBoost y métricas de clasificación.
- La guía de clasificación no supervisada explicará el conjunto Wine, escalado, reducción dimensional, HDBSCAN, UMAP y optimización con Optuna.
- La guía de red neuronal manual explicará MNIST binario, sigmoide, propagación, descenso de gradiente, predicción y métricas.
- La guía de red neuronal desde cero explicará tensores, selección de dispositivo, entrenamiento con PyTorch, autograd y el salto de una neurona a una MLP.

## Reglas del `.gitignore`

El archivo ignorará artefactos habituales de Python y Jupyter: bytecode y cachés, entornos virtuales, cachés de pruebas y herramientas, checkpoints de Jupyter, archivos de IDE y sistema operativo, datos descargados localmente, registros, secretos locales y modelos generados. Los notebooks y documentos de estudio permanecerán versionables.

## Verificación

- Confirmar que hay exactamente una guía por cada notebook existente.
- Confirmar que los nombres base de notebook y guía coinciden.
- Revisar que cada guía contiene fragmentos de código válidos y secciones de estudio.
- Comprobar con `git check-ignore` varios artefactos representativos y verificar que los archivos fuente no se ignoran.
- Confirmar que los notebooks y el PDF permanecen sin cambios.
