# Conversacion: Hito 4 (SVM)

_Exportacion de mensajes de usuario y asistente. Se omiten los comandos, resultados tecnicos y datos sensibles._

---

**User prompt:** estamos haciendo para la asignatura en tecnicas avanzadas de predicción en negocios un proyecto en el que vamos a predecir la superficie final que puede quemar un incendio forestal en la Comunidad Valenciana, utilizando variables meteorológicas, geográficas y características del terreno. El hito anterior está en el archivo que te voy a subir ahora (`hito2.ipynb`), leetelo bien y mira bien lo que hemos hecho y ahora nos pondremos con la cuarta tarea (SVM). no hace falta que me respondas mucha cosa

**Response:** Leído y entendido. Ya tengo el contexto de `hito2.ipynb`:

- **Pregunta:** cuando se detecta un incendio, ¿cuántas hectáreas quemará? La respuesta es `log(1 + ha)`.
- **Datos:** EGIF + AEMET, 2010–2023. Entrenamiento 2010–2019 (3.713 incendios) y test 2020–2023 (880). El test se mira una vez al final.
- **Modelo que os quedasteis:** un XGBoost pequeño (tasa 0,08, profundidad 2, mínimo 10 incendios por hoja). En validación que aparta años enteros, RMSE 0,845; en test, 0,799.
- **Referencias:** nulo (mediana), recta, Ridge, random forest restringido. La validación seria es `GroupKFold` por año, no el `KFold` barajado de las primeras secciones.
- **Lo que no entra en este hito:** la segunda pregunta (¿será grande?) ni el umbral de alerta. Eso se queda en las secciones 10–11 de `hito2.ipynb`.

Listo para el hito de la SVM. ¿Por dónde empezamos?

---

**User prompt:** estas son las instrucciones, leetelas y no me contestes aun. hay que partir de hito2, quedarnos en la primera pregunta y añadir una SVM al estilo de la sesion (tema 5): SVR con nucleo RBF, malla de C y gamma, comparar solo en el entrenamiento, el test una vez al final.

**Response:** Leídas. El cuaderno nuevo (`04_svm.ipynb`) copia las secciones 0 a 9 de `hito2.ipynb` y añade una sección 10 con la SVM. No toco nada hasta que me indiques.

---

**User prompt:** hemos planteado que tendra: copiar el trabajo hasta el XGBoost pequeño, luego SVR con RBF, estandarizar predictores y respuesta, GridSearchCV con C y gamma, y una tabla frente a nulo / recta / bosque / XGBoost. dime si encaja

**Response:** Encaja con el tema 5 y con vuestro hito 2:

1. **Misma pregunta y mismos datos.** No se cambia `preparar()`, ni los predictores, ni `log_superficie`.
2. **Preprocesado de la recta, no el de los árboles.** La SVM necesita escala: huecos con la media, numéricas con `StandardScaler`, categóricas con `OneHotEncoder`.
3. **Respuesta estandarizada** con `TransformedTargetRegressor`. Así `epsilon=0.1` es una décima de la desviación de `log(1+ha)`, no “0,1 hectáreas”.
4. **Malla:** cuatro `C` y cuatro `gamma` (factor 10) → 16 combinaciones × 5 particiones = 80 ajustes. `epsilon` se deja en 0,1, como en clase.
5. **Validación:** las particiones de la sección 9 (`GroupKFold` por año y `groups=grupos`). Si usáis el `cv5` barajado, la SVM no es comparable con el XGBoost que ya elegisteis.
6. **Test:** una sola medición después de elegir `C` y `gamma`. No se decide con 2020–2023.
7. **Submuestra:** en clase se recorta a 10.000 si el entrenamiento es enorme. Aquí hay 3.713, así que se ajusta con todos. No hace falta una fila extra “modelo base en submuestra”.

¿Empezamos celda a celda o quieres primero que te explique qué es cada parámetro?

---

**User prompt:** espera, yo se lo que es una svm para clasificar mas o menos (el margen y todo eso) pero aqui es regresion. explicamelo como si lo tengo que defender yo, sin copiar la diapositiva

**Response:** En clasificación, la SVM busca una frontera y un **margen**: una franja alrededor de la frontera. Los puntos que tocan el borde o se cuelan dentro son los **vectores de soporte**; el resto no mueve la frontera.

En **regresión** (`SVR`) no hay clases. Hay una función `f(x)` que predice `log(1+ha)` y, alrededor, un **tubo** de semianchura `epsilon`.

- Si el incendio cae **dentro del tubo** (`|y − f(x)| < epsilon`), el error de esa observación **no cuenta**. La SVM no se esfuerza en acertar el conato al milímetro.
- Si cae **fuera**, paga lo que se sale del tubo, en línea recta (no al cuadrado, como la recta de mínimos cuadrados).
- Los vectores de soporte son los incendios **fuera o en el borde** del tubo. Los de dentro no influyen.

Para incendios esto importa: el 82 % quema menos de 1 ha y hay unos pocos gigantes. La recta se deja arrastrar por esos gigantes porque eleva el residuo al cuadrado. La SVR los tiene en cuenta, pero **no al cuadrado**, y además ignora los residuos pequeños. En la práctica, con tantos conatos, una parte grande del entrenamiento ni siquiera mueve la función.

El **núcleo RBF** es lo que convierte esa función en una curva, no en una recta. Mide si dos incendios se parecen (meteo, lugar, combustible). Incendios parecidos se empujan la predicción entre sí. No construyes a mano productos “viento × sequía”: el núcleo hace el efecto de subir de dimensión.

---

**User prompt:** vale ahora los parametros uno a uno que significan C, gamma, epsilon, kernel rbf. y por que no tocamos epsilon

**Response:** Cuatro palancas, tres se entienden y una se deja fija:

- **`kernel="rbf"`** (función de base radial). En vez de una recta en las columnas originales, la semejanza entre dos incendios es `exp(−gamma · distancia²)`. Distancia pequeña → semejanza cerca de 1; distancia grande → casi 0. Es el “núcleo” de la sesión, no el núcleo de un ordenador.

- **`gamma`**. Controla **hasta dónde llega** esa semejanza.
  - `gamma` pequeño (0,001): dos incendios siguen pareciéndose aunque el viento o la humedad no coincidan del todo. Función suave, casi global.
  - `gamma` grande (1): solo se parecen incendios casi idénticos. Función muy local, fácil de memorizar un verano concreto.
  - En vuestros datos, `gamma=1` con `C` alto deja el RMSE de entrenamiento en 0,104 y el de validación en 0,90: memoriza y no generaliza.

- **`C`**. Coste de salirse del tubo. Es el **margen blando**.
  - `C` pequeño (0,1): poco coste por error → función plana, se parece al nulo (en la malla, `C=0.1` y `gamma=0.001` da validación 0,931, cerca del nulo 0,955).
  - `C` grande (100): insiste en meter casi todos los incendios en el tubo → más vectores de soporte, más flexibles, más sobreajuste.
  - `C=1` (el que gana) es un término medio.

- **`epsilon=0.1`**. Anchura del tubo, **en las unidades de la respuesta que ve la SVR**. Como estandarizáis `y`, 0,1 es una décima de desviación típica de `log(1+ha)`, no 0,1 ha. En clase se deja fijo y se buscan solo `C` y `gamma`. Si también metéis `epsilon` en la malla, el número de ajustes se dispara (p. ej. 4×4×4=64 combinaciones × 5 = 320) y la SVM ya es lenta. Con 3.713 filas, 80 ajustes bastan para el hito.

Regla para el examen: **predictores y respuesta se estandarizan**; `C` y `gamma` se eligen juntos; `epsilon` se queda en 0,1.

---

**User prompt:** por que hay que estandarizar tambien la y? en la recta solo escalabamos las X.no? y eso de TransformedTargetRegressor no lo pillo tmp

**Response:** Tres capas distintas:

1. **Escalar las X** (el `StandardScaler` del `ColumnTransformer`). El núcleo RBF usa distancias. Si dejas `tempmaxima` en °C (valores tipo 20–40) y `latitud` en grados (38–40) junto a dummies 0/1, la distancia la gana la variable con números más grandes. Los árboles no lo necesitan (un corte solo mira el orden). La SVM sí, igual que la recta.

2. **Escalar la y.** `C` y `epsilon` están en las unidades de `y`. Si `y` es `log(1+ha)` en bruto, un tubo de 0,1 puede ser razonable. Si alguien olvidara el log y usara hectáreas (0 a 20.000), `epsilon=0.1` dejaría **a todos fuera del tubo** y `C=1` apenas movería la función: el modelo se queda casi plano, peor que el nulo. En el tema 5 lo veis con salarios en euros vs salarios estandarizados. Aquí ya estáis en log, pero estandarizar `y` pone `epsilon=0.1` en la misma escala que en clase y hace comparables `C` y `gamma`.

3. **`TransformedTargetRegressor`.** Es un envoltorio:
   - Antes de ajustar: estandariza `y_train` (media 0, desviación 1, **solo con el fold de entrenamiento**).
   - Ajusta el `Pipeline` (preprocesado + `SVR`) sobre esa `y` ya escalada.
   - Al predecir: **deshace** el escalado y te devuelve otra vez `log(1+ha)`.
   - El RMSE que calcula `GridSearchCV` es en `log(1+ha)`, comparable con la recta y el XGBoost. No tienes que deshacer nada a mano.

Por eso las claves de la malla se llaman `regressor__modelo__C`: hay que bajar dos pisos (`regressor` = el pipeline de dentro; `modelo` = el paso `SVR`).

---

**User prompt:** hemos planteado este codigo para la svm , podrias explicarmelo de manera que sepa hacerlo yo mismo sin su ayuda

**Response:** El bloque hace tres cosas: montar el modelo, buscar `C` y `gamma`, y avisar si el óptimo se ha ido a un extremo de la malla.

**1. El modelo (de dentro hacia fuera)**

```python
pipeline_svr = Pipeline([
    ("preprocesado", crear_preprocesador()),  # escala X; por defecto escalar=True
    ("modelo", SVR(kernel="rbf", epsilon=0.1)),
])
svm = TransformedTargetRegressor(
    regressor=pipeline_svr,
    transformer=StandardScaler(),  # escala y
)
```

`crear_preprocesador()` es la misma función de la recta del hito 2. No uses `crear_preprocesador(escalar=False)`: eso era para árboles.

**2. La malla y el camino de los nombres**

```python
malla_svm = {
    "regressor__modelo__C": [0.1, 1, 10, 100],
    "regressor__modelo__gamma": [0.001, 0.01, 0.1, 1],
}
```

Si pones `"C"` a secas, `GridSearchCV` busca un parámetro `C` en el `TransformedTargetRegressor`, no lo encuentra, y falla. Los dos `__` son “entra en este paso”.

**3. La búsqueda**

```python
busqueda_svm = GridSearchCV(
    svm,
    malla_svm,
    scoring="neg_root_mean_squared_error",  # scikit-learn maximiza; el RMSE va en negativo
    cv=cv_anios,                            # GroupKFold de la sección 9, no cv5
    return_train_score=True,                # para ver sobreajuste
    n_jobs=N_NUCLEOS,
)
busqueda_svm.fit(X_train, y_train, groups=grupos)
```

`groups=grupos` es obligatorio con `GroupKFold`. Si se te olvida, o peta o, peor, parte mal. `grupos` son los años de 2010–2019.

El signo menos: `mean_test_score` está en negativo. El RMSE de verdad es `-malla["mean_test_score"]`.

**4. El aviso de los extremos**

Si gana `C=100` o `gamma=1` (o los mínimos), el mejor valor podría estar **fuera** de lo que habéis probado. Entonces ampliaríais la malla (p. ej. `C=1000` o `gamma=3`). En vuestro caso gana `C=1`, `gamma=0.1`, que están **dentro**. Ampliar no es el siguiente paso automático.

Dos detalles que tiene que tener el cuaderno **antes** de esta celda (vienen de `hito2.ipynb`, no los reescribas):

- `X_train`, `y_train`, `grupos`, `cv_anios` ya creados.
- `crear_preprocesador` definida.
- No hace falta submuestrear.

---

**User prompt:** dime si lo he hecho bien. he usado cv5 como en el hito 2 del modelo lineal y no he puesto TransformedTargetRegressor porque y ya es log. tambien he puesto kernel linear que sera mas rapido

**Response:** El código “corre”, aunque hay un pero. Tres cambios y uno opcional:

1. **`cv=cv_anios` y `groups=grupos`, no `cv5`.** El `KFold` barajado mezcla incendios del mismo verano entre ajuste y validación. En el hito 2 eso hinchaba al random forest (0,819 en CV barajada) y luego en test ganaba el XGBoost. Si validáis la SVM con `cv5`, no podéis ponerla en la misma tabla que el XGBoost de la sección 9.

2. **Sí hay que envolver con `TransformedTargetRegressor`.** Que `y` sea log no sustituye estandarizar. `epsilon=0.1` y `C=1` están pensados para una respuesta de desviación 1. Sin el envoltorio estás en otra escala de hiperparámetros y no es el diseño de la sesión.

3. **Núcleo `rbf`, no `linear`.** Una SVM lineal es, en espíritu, una recta con otra pérdida (el tubo). Ya tenéis `LinearRegression` y Ridge. El hito pide la curva flexible. Que sea más lenta (≈1,5 s por ajuste frente a 0,03 s de la recta) es el precio; con 3.713 filas es asumible.

4. **Opcional, no lo hagáis ahora:** `LinearSVR` o `kernel="linear"` como control, para ver si el RBF aporta algo. En vuestra tabla final el RBF **no** mejora a la recta, así que ese control habría dicho lo mismo. No hace falta para entregar.

Corrige esos tres y vuelve a ejecutar.

---

**User prompt:** he cambiado el codigo. me sale esto: elegida C=1 gamma=0.1, y en la malla cuando C=100 y gamma=1 el train es 0.104 y la validacion 0.904. esta bien?

**Response:** Sí: es exactamente el patrón que tenéis que saber explicar.

- **Gana el interior de la malla** (`C=1`, `gamma=0.1`): RMSE validación **0,889**, entrenamiento **0,781**. Hay algo de sobreajuste (0,108 de hueco), pero no es el desastre de las combinaciones más flexibles.
- **El extremo flexible** (`C=100`, `gamma=1`): entrenamiento **0,104** (casi memoriza) y validación **0,904** (peor que la ganadora). Subir `C` o `gamma` no ayuda; por eso el print de “no quedan en un extremo” es la conclusión correcta.
- **El extremo rígido** (`C=0.1`, `gamma=0.001`): validación **0,931**, cerca del nulo **0,955**. Poca capacidad.

Orden de la malla por validación (los que os salen): 0,889 → 0,891 → … → 1,070. Fijaos en `C=100`, `gamma=0.1`: train 0,209 y validación **1,070**, peor que el nulo. Un `C` grande con un `gamma` intermedio también revienta. No es un bug: es sobreajuste.

Siguiente paso: tabla de comparación con los cuatro modelos ya elegidos, **sin volver a buscar** sus hiperparámetros. Reutilizad `resumen_anios` y `tabla_reg` de la sección 9.


---

**User prompt:** que inconveniente podriamos tener con la svm en este problema concreto

**Response:** Cinco, y casi todos os van a salir en la defensa:

- **Pérdida que ignora conatos.** El tubo de 0,1 (en `y` estandarizada) deja sin peso a muchos incendios pequeños. Como son la mayoría, la función se sostiene sobre menos puntos. Eso no es malo del todo (robustez), pero podéis estar modelando sobre todo la cola, con pocos grandes incendios por año de validación.
- **No captura bien interacciones “de árbol”.** El RBF es suave y local. Un XGBoost de profundidad 2 hace cortes del tipo “esta comarca **y** esta humedad”. Eso encaja con fuego (umbral de sequía, no un efecto suave). La SVM no hace umbrales; hace campanas.
- **Escala y one-hot.** Tras el `OneHotEncoder` hay muchas columnas 0/1 (comarcas, peligro, combustibles). En distancias euclídeas, dos incendios de la misma comarca se parecen, pero las dummies “estiradas” a la misma escala que temperatura pueden diluir el núcleo. Los árboles se saltan eso.
- **Coste computacional.** 80 ajustes × ~1,5 s. Si mañana entran 50.000 partes, la SVM clásica no escala (`O(n²)`–`O(n³)`). El XGBoost sí. Por eso en clase recortan a 10.000.
- **Poca trazabilidad para emergencias.** No hay importancias ni Shapley tan directos como en el bosque. Un técnico de la Generalitat entiende “esta comarca y esta humedad suben el riesgo”. Entender un núcleo RBF, no.

Ninguno de estos es un error de código. Son motivos para **no** sustituir al XGBoost aunque la SVM hubiera empatado.

---

**User prompt:** me salen estos en la tabla

| modelo | RMSE ent. | RMSE val. | RMSE test | error típico | tiempo (s) |
|---|---|---|---|---|---|
| nulo (mediana) | 0,964 | 0,955 | 0,944 | 0,048 | 0,000 |
| regresión lineal | 0,838 | 0,865 | 0,867 | 0,034 | 0,026 |
| random forest restringido | 0,653 | 0,852 | 0,817 | 0,035 | 1,665 |
| XGBoost restringido | 0,725 | 0,845 | 0,799 | 0,029 | 0,209 |
| SVM (núcleo RBF) | 0,781 | 0,889 | 0,868 | 0,043 | 1,735 |

**Response:** Esos números cierran el hito. Lectura corta, la que tiene que salir de memoria:

1. **¿Mejora al nulo?** Sí. 0,889 frente a 0,955 en validación; 0,868 frente a 0,944 en test.
2. **¿Mejora a la recta?** No de forma clara. Validación: 0,889 vs 0,865 (la SVM **empeora** 0,024). Test: 0,868 vs 0,867 (empate). El 0,024 es menor que el error típico de la SVM (0,043) y del orden del de la recta (0,034): **esta validación no las distingue**, y desde luego no favorece a la SVM.
3. **¿Mejora al XGBoost?** No. 0,889 vs 0,845 (hueco 0,044, por encima del error típico del XGBoost, 0,029). En test el hueco es mayor: 0,868 vs 0,799.
4. **¿Sobreajusta?** Un poco: 0,781 vs 0,889. El bosque sobreajusta más en entrenamiento (0,653) pero generaliza mejor. El XGBoost está más equilibrado (0,725 / 0,845) y es el más rápido de los flexibles (0,2 s vs 1,7 s).
5. **Decisión:** nos quedamos con el **XGBoost pequeño**. La SVM cumple el tema 5 y no entra en el modelo de las hectáreas.

Advertencia (la misma del hito 2): el RMSE de test está en la tabla **después** de elegir. No volváis atrás a cambiar la malla porque el test de la SVM haya empatado con la recta. Eso ya sería mirar 2020–2023 para diseñar.

---

**User prompt:** hemos usado este codigo para meter la svm en la tabla, esta bien o lo cambio? no entiendo lo de fila_busqueda ni por que a los otros les hago cross_validate otra vez

**Response:** La idea es correcta; el detalle es no **re-elegir** hiperparámetros.

- **Nulo, recta, bosque, XGBoost:** sus `C`/`profundidad`/`tasa` ya están fijados en la sección 9. `cross_validate` aquí **no busca nada**: solo vuelve a medir el RMSE de entrenamiento y el tiempo de ajuste con `cv_anios`, para que esas dos columnas se calculen igual que las de la SVM. El RMSE de validación y el de test **los copiáis** de `resumen_anios` y `tabla_reg`. Si volvierais a hacer `GridSearchCV` del bosque, estaríais reabriendo una decisión ya cerrada.
- **SVM:** `fila_busqueda(busqueda_svm)` (o el equivalente: RMSE = `-best_score_`, error típico = `std_test_score / sqrt(5)` de la mejor fila de `cv_results_`) aprovecha la búsqueda que ya habéis corrido. No hace falta un segundo `cross_validate` de la SVM: serían otros 5 ajustes para el mismo modelo.
- **Test de la SVM:** `best_estimator_.predict(X_test)` **una vez**. `best_estimator_` ya está reajustado con todo 2010–2019, que es lo que hace `GridSearchCV` al final.

Si el código os duplica trabajo pero los números coinciden con la tabla de arriba, para entregar vale. Si queréis dejarlo más limpio, para los cuatro primeros no hace falta ni el `cross_validate`: el tiempo y el train score también podrían haberse guardado en la sección 9. Recalcularlos es pedagógicamente más claro (“misma función para todos”) y sale barato.

Un cambio que sí haría: no mezclar el nulo de **media** (hito del modelo base, coherente con RMSE) con el de **mediana** sin decirlo. En `04_svm.ipynb` el nulo es mediana porque así está en `hito2.ipynb` a partir de la revisión. Dejad el mismo nulo que en la sección 9, no inventéis uno nuevo.

---

**User prompt:** redáctame mejor el markdown de la seccion 10, que me ha quedado muy de diapositiva y el profesor quiere vocabulario sencillo y por preguntas

**Response:** Texto listo para pegar (ajuste fino al estilo de vuestras secciones 7–9):

**Sección 10. SVM con núcleo RBF**

¿Qué añadimos? Una curva flexible para la misma pregunta: el `log(1+ha)` del incendio. No cambiamos los predictores ni el test.

¿Hace falta recortar los datos? No. Hay 3.713 incendios de entrenamiento, por debajo de 10.000. Ajustamos con todos.

¿Por qué escalamos? Los árboles no lo necesitan. La SVM sí: le importa la distancia entre incendios. El preprocesado es el de la recta (media, `StandardScaler`, una columna por categoría). La respuesta también se escala, con `TransformedTargetRegressor`, para que el tubo `epsilon=0.1` esté en desviaciones típicas, no en hectáreas.

¿Qué se busca y qué se deja fijo? Se buscan `C` (lo caro que es salirse del tubo) y `gamma` (lo local que es la curva). `epsilon` se queda en 0,1. La malla son 4 × 4 = 16 combinaciones y 5 particiones: 80 ajustes. Las particiones son las de la sección 9: años enteros. Las claves se llaman `regressor__modelo__` porque hay que entrar primero en el envoltorio de la respuesta y luego en el paso `modelo`.

¿Cuándo se mira el test? Después. `C` y `gamma` se eligen sin 2020–2023. El RMSE de test de la tabla es una sola medición, como en los otros modelos.

**Sección 10.1.** Las cuatro primeras filas no se vuelven a sintonizar. La quinta es la SVM. El error típico es la desviación de las cinco particiones, dividida por raíz de 5. El tiempo es el de un ajuste.

**Sección 10.2.** Por validación el orden es XGBoost 0,845, bosque 0,852, recta 0,865, SVM 0,889, nulo 0,955. En test, XGBoost 0,799, bosque 0,817, recta 0,867, SVM 0,868, nulo 0,944. La SVM no mejora a la recta y queda 0,044 por encima del XGBoost en validación. Nos quedamos con el XGBoost pequeño. Ampliar la malla no ayuda: en `C=100`, `gamma=1` el entrenamiento baja a 0,104 y la validación se queda en 0,904.
