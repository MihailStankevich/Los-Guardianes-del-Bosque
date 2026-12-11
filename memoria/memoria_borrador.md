# Borrador de memoria

**Técnicas Avanzadas de Predicción en Negocios**  
Predicción de la superficie quemada por incendios forestales en la Comunitat Valenciana  
Revisión intermedia · 26 de noviembre de 2026

Este texto es un borrador. La tabla de modelos está calculada en `revision_intermedia.ipynb`. El detalle del análisis exploratorio y de las pruebas posteriores está en `hito2.ipynb`.

## 1. Pregunta

Cuando se detecta un incendio, ¿cuántas hectáreas acabará quemando?

La superficie final no se conoce en ese momento. Usamos lo que sí se conoce: el tiempo de la estación AEMET más cercana ese día, la distancia a esa estación, los días desde la última lluvia, la provincia, la comarca, el punto de inicio, el nivel de peligro y el combustible del monte.

## 2. Datos

Los datos son los partes de la Estadística General de Incendios Forestales (2000–2023) unidos con la meteorología de AEMET. Hasta 2009 solo una parte de los incendios tiene dato de estación. Desde 2010 lo tiene casi todos. Nos quedamos con 2010–2023 y con Alicante, Castellón y Valencia.

El corte es temporal, porque el modelo se usará con incendios futuros:

- entrenamiento: 2010–2019, 3 713 incendios;
- test: 2020–2023, 880 incendios.

El test no se usa para elegir el modelo. Se abre una vez, al final.

La superficie está muy concentrada en incendios pequeños. La mediana del entrenamiento es 0,10 ha y el 82 % quema menos de 1 ha. Unos pocos incendios enormes tiran de la media. Por eso la respuesta del modelo es log(1 + hectáreas), y el error es el RMSE en esa escala. Un RMSE más bajo es un modelo mejor.

## 3. Variables que entran y variables que no

Entran la temperatura máxima, la lluvia, la humedad y el viento de la estación, la distancia a la estación, los días sin llover, la provincia, la comarca, la latitud, la longitud, el nivel de peligro y el combustible. El combustible puede venir mezclado. Guardamos el primer tipo y, además, un sí o un no por cada tipo y el número de tipos. Con un solo tipo, el 3,6 % de los incendios del entrenamiento llega a 5 ha. Con tres tipos, el 15 %.

No entran la superficie desglosada, el número de municipios afectados ni las horas de llegada, control y extinción. Esas cifras se conocen cuando el incendio ya ha crecido o ha terminado. Usarlas sería anticipar el resultado con información que aún no existe. Tampoco entra el tiempo anotado en el propio parte: a veces se mide más de una hora después de la detección.

Los huecos numéricos se rellenan con la media dentro del modelo, para que el test no intervenga en esa cuenta. Las categorías entran como columnas de sí o no.

## 4. Modelos

Comparamos cinco modelos, con las mismas columnas y la misma división:

1. **Nulo.** Predice a todos la mediana del entrenamiento. Es la referencia: si un modelo no lo mejora, no sirve.
2. **Regresión lineal.** El modelo base.
3. **Ridge.** La misma recta, encogida. Se busca el grado de encogimiento.
4. **Random forest.** Muchos árboles que votan. Se busca la profundidad, el mínimo de incendios por hoja y la fracción de columnas de cada corte.
5. **XGBoost.** Árboles en cadena. Cada uno corrige al anterior, con una tasa pequeña. Se busca la tasa, la profundidad, el mínimo de incendios para abrir una hoja y la penalización.

La elección se hace con validación cruzada que aparta años enteros. En cada trozo se reservan dos años de 2010–2019. Así no se predice un incendio de agosto con otro incendio del mismo mes. El error típico es la desviación típica de los cinco errores, dividida entre la raíz de 5. Una mejora más pequeña que ese margen puede ser ruido.

## 5. Resultados

Tabla del cuaderno `revision_intermedia.ipynb`, redondeada a tres decimales.

| Modelo | RMSE validación | Error típico | RMSE test | R² test |
|---|---:|---:|---:|---:|
| Nulo (mediana) | 0,955 | 0,048 | 0,944 | −0,082 |
| Regresión lineal | 0,865 | 0,034 | 0,867 | 0,087 |
| Ridge (alpha 100) | 0,860 | 0,037 | 0,860 | 0,103 |
| Random forest | 0,852 | 0,035 | 0,817 | 0,190 |
| XGBoost | 0,845 | 0,029 | 0,799 | 0,225 |

El bosque elegido no tiene tope de profundidad, mira el 30 % de las columnas en cada corte y pide al menos 5 incendios por hoja. El XGBoost elegido tiene tasa 0,08, profundidad 2, al menos 10 incendios para abrir una hoja y penalización 1.

En la validación por años, XGBoost solo baja 0,020 respecto a la recta. Eso cabe en el error típico. Apartar dos años es un corte duro y no separa bien una recta de un árbol pequeño. Todos los modelos con variables mejoran al nulo por más de un error típico.

En el test de 2020–2023 el orden es el mismo, y las distancias son más claras. XGBoost baja el error de la recta de 0,867 a 0,799 y explica el 22,5 % de las diferencias. El bosque también mejora a la recta (0,817). Ridge se queda al lado de la recta. El modelo de menor error de validación es también el de menor error en el test, así que no cambiamos la elección después de abrir el test.

## 6. Lectura

Las columnas informan, pero poco para acertar el número exacto de hectáreas. Explicar un 22,5 % quiere decir que la mayor parte de la diferencia entre un incendio y otro no está en el tiempo de la estación, el lugar ni el combustible. Al detectar el fuego no sabemos el relieve, la hora ni cuándo llegan los medios.

Un bosque sin límite de hoja se aprende los incendios del entrenamiento: el error de entrenamiento puede bajar mucho y el de los años nuevos no. Por eso los árboles de esta comparación son pequeños. Con profundidad 2, cada árbol solo combina dos variables, por ejemplo comarca y humedad.

## 7. Qué queda fuera de esta tabla

En el hito 2 se probaron otras dos preguntas, que no cambian el modelo de las hectáreas:

- ¿Pasará el incendio de 1 ha, o de 5 ha? Una probabilidad de regresión logística ordena los incendios. En 2020–2023, el grupo de más probabilidad tiene unos siete veces más incendios de 1 ha que el de menos. Para 5 ha el orden es algo mejor.
- ¿Avisamos o no? Hace falta un corte sobre esa probabilidad. El corte se elige con el coste de una falsa alarma y el coste de dejar pasar un incendio grande. El bosque y XGBoost no mejoran esa alerta.

Juntar las dos preguntas para volver a predecir las hectáreas no mejora al XGBoost de esta tabla.

## 8. Límites

El test son cuatro años, y dos incendios suman la mayor parte de las hectáreas de ese periodo. El RMSE en log(1 + ha) no dice cuántas hectáreas totales habrá en una campaña. El 36 % de los niveles de peligro falta en el entrenamiento y no falta en el test. Algunas estaciones están a decenas de kilómetros del incendio. La distancia entra en el modelo para que eso pese, pero no sustituye a una medición en el propio monte.
