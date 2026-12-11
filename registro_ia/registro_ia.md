# Registro de uso de IA

**Asignatura:** Técnicas Avanzadas de Predicción en Negocios  
**Trabajo:** predicción de la superficie quemada por incendios forestales en la Comunitat Valenciana  
**Herramienta:** Cursor, con un modelo de lenguaje en el editor  
**Actualizado:** 7 de diciembre de 2026

La IA ha escrito código, textos de cuaderno y borradores. Los cuadernos se han ejecutado en local y las cifras de las tablas salen de esa ejecución, no de un cálculo escrito a mano por el modelo. Este registro acumula las tareas del proyecto. Hay que revisarlo y completar lo que se haya hecho fuera de estas sesiones.

## Sesiones anteriores a la revisión

| Tarea | Qué se pidió | Qué hizo la IA | Dónde quedó |
|---|---|---|---|
| Diccionario de variables | Explicar las columnas de `egif_aemet_unido.csv`, la cobertura y si el problema es viable | Descripción de cada variable y de cuáles se conocen al detectar el incendio | Notas del proyecto y, después, la sección 1 de `hito2.ipynb` |
| Análisis exploratorio | Un primer cuaderno, sencillo y al estilo de clase: tipos, huecos, distribuciones | Cuaderno de exploración y, más tarde, las secciones 1 a 6 de `hito2.ipynb` | `parte_1_analisis_exploratorio.ipynb`, `hito2.ipynb` |
| Modelo base | Recta frente a un modelo nulo, con `Pipeline` y validación cruzada | Código de preprocesado, recta, modelo nulo y RMSE en log(1 + ha) | `hito2.ipynb`, secciones 7 y `hito2_base.ipynb` |
| Ensambles | Random forest y XGBoost frente a la recta, en el mismo test, con importancias y valores de Shapley, al estilo de los temas 4 | Búsquedas con `GridSearchCV`, tabla de validación, tabla de test, importancias y Shapley | `hito2.ipynb`, sección 8 |
| Modelo más sólido | Probar más parámetros y explicar por qué un XGBoost grande quedaba peor que la recta | Validación que aparta años enteros y árboles pequeños (poca profundidad, mínimo de incendios por hoja, penalización) | `hito2.ipynb`, sección 9 |
| Dos preguntas | Primero si el incendio será grande y después cuántas hectáreas | Clasificación de 1 ha, regresión solo en los grandes y combinación de las dos. La combinación no mejora al XGBoost directo | `hito2.ipynb`, sección 10 |
| Alerta | Elegir un corte de probabilidad con costes, como en el tema 2, y probar también 5 ha, con bosque y XGBoost | `TunedThresholdClassifierCV`, tablas de sensibilidad, precisión y coste | `hito2.ipynb`, sección 11 |
| Columnas nuevas | Revisar el fichero por si había variables útiles que no estábamos usando | Prueba de la mezcla de combustibles, la comarca y las coordenadas. Se dejaron fuera la llegada de medios y el tiempo del parte, porque se conocen tarde o no mejoraban | `hito2.ipynb` (función `preparar` y predictores) |
| Textos del cuaderno | Explicar cada bloque con vocabulario sencillo y por preguntas | Reescritura de los textos de las secciones 7, 10 y 11. El código no se cambió | `hito2.ipynb` |
| Lectura de otro cuaderno | Opinión sobre `03_ensambles.ipynb` | Comentario: el bosque mejora en la validación mezclada, pero ese cuaderno no mide el test de 2020–2023 | Solo en el chat. El fichero no se modificó |

## 25 de noviembre de 2026 · revisión intermedia

| Tarea | Qué se pidió | Qué hizo la IA | Dónde quedó |
|---|---|---|---|
| Tabla de comparación | La tabla de ensambles de la revisión del 26 de noviembre, con el estilo de clase | Cuaderno corto: nulo, recta, ridge, random forest y XGBoost. Validación por años y una sola medición en 2020–2023. Ejecutado en local | `revision_intermedia.ipynb` |
| Borrador de memoria | Redactar el borrador a partir de esa tabla y del trabajo ya hecho | Borrador con pregunta, datos, modelos, tabla, lectura y límites | `memoria_borrador.md` |
| Este registro | Dejar por escrito el uso acumulado de la IA | Este fichero | `registro_ia.md` |

## 26 de noviembre de 2026 · SVM

| Tarea | Qué se pidió | Qué hizo la IA | Dónde quedó |
|---|---|---|---|
| SVM para las hectáreas | Partir de `hito2.ipynb`, quedarse en la primera pregunta y añadir la SVM al estilo de la sesión | Copia de las secciones 0 a 9 y sección 10 con `SVR` de núcleo RBF, malla de `C` y `gamma`, y comparación solo en el entrenamiento | `04_svm.ipynb` |

## 7 de diciembre de 2026 · redes neuronales

| Tarea | Qué se pidió | Qué hizo la IA | Dónde quedó |
|---|---|---|---|
| Redes para las hectáreas | Partir de `04_svm.ipynb`, quedarse en la primera pregunta y añadir redes Keras al estilo del tema 6; dejar el repo limpio | Copia de las secciones 0 a 9 y sección 10 con tres conjuntos por años, red grande, parada temprana, arquitecturas, L2, dropout y test. Se borraron `4_svm.ipynb` y `hito2_backup.ipynb` | `05_redes.ipynb` |

## Qué no ha decidido la IA

- La pregunta del trabajo y el corte por años.
- Qué columnas no se pueden usar porque se conocen demasiado tarde.
- Que, para las hectáreas, el modelo de referencia de la revisión es el XGBoost pequeño de `revision_intermedia.ipynb`, porque es el de menor RMSE de validación y también el de menor RMSE en el test.

## Pendiente de completar a mano

- Nombres de quienes firman el trabajo.
- Usos de otras herramientas de IA que no hayan pasado por estas sesiones.
- Cambios que se hagan en la memoria después de este borrador.
