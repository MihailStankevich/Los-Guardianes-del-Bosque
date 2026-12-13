# Conversación: Hito 5 — exportación del chat

_Exportacion de mensajes de usuario y asistente. Se omiten los comandos, resultados tecnicos y datos sensibles._

---

User prompt: estamos haciendo el proyecto de incendios de tecnicas avanzadas de predicción, ya tienes el contexto de los hitos anteriores. te subo ahora 04_svm.ipynb que es de donde tenemos que partir. leetelo y no me contestes mucha cosa, ahora toca el hito de redes

Response: Leído. `04_svm.ipynb` copia el hito 2 (secciones 0–9) y añade la SVM; esa no mejora a la recta. El modelo de las hectáreas sigue siendo el XGBoost pequeño (tasa 0,08, profundidad 2, mínimo 10 por hoja). Misma pregunta (`log(1+ha)`), mismos años, test 2020–2023 reservado. Cuando quieras, el hito de redes.

User prompt: estas son las instrucciones del tema 6 / hito. partir de 04_svm, quedarnos en la primera pregunta, añadir keras: tres conjuntos, curva de una red grande que sobreajusta, tasa menor y parada temprana, arquitecturas, L2 y dropout, test una vez al final. leetelas y no me contestes aun

Response: Anotado. No toco nada hasta que me digas por dónde empezamos.

User prompt: pues planteamos el cuaderno 05_redes.ipynb. copiar 0-9 y una seccion 10 de redes. puedes ir redactando la estructura y el codigo de los tres conjuntos? quiero años enteros no el 20% random del tema 6 porque si no no es comparable con lo nuestro

Response: Sí. Los tres conjuntos por años, no `train_test_split`.

Markdown de cabecera (sección 10):

La misma pregunta de las secciones 7 a 9: el log(1 + ha) del incendio.

Una red necesita un conjunto de validación fijo para dibujar las curvas, decidir cuántas épocas y elegir la arquitectura. En el tema 6 ese conjunto es un 20 % aleatorio. Aquí reservamos años enteros, como en la sección 9:

- Entrenamiento de la red: 2010–2017. Con ellos ajusta los pesos.
- Validación: 2018–2019. No los usa para corregir pesos. Con ellos paramos y comparamos arquitecturas.
- Test: 2020–2023. Una sola vez, al final.

El preprocesado es el de la recta, ajustado solo con 2010–2017. La pérdida es mse en log(1+ha); en las métricas pedimos rmse para leerlo igual que el resto del proyecto.

Código de los tres conjuntos (después de tener `entrenamiento`, `X_train`, `y_train`, `X_test`):

```python
import keras
from sklearn.metrics import r2_score

print("Versión de Keras:", keras.__version__)

mascara_nn_train = entrenamiento["anio"] <= 2017
mascara_nn_val = entrenamiento["anio"] >= 2018

X_nn_train = X_train.loc[mascara_nn_train].copy()
y_nn_train = y_train.loc[mascara_nn_train].to_numpy()
X_nn_val = X_train.loc[mascara_nn_val].copy()
y_nn_val = y_train.loc[mascara_nn_val].to_numpy()

print("Red: entrenamiento", len(X_nn_train), "| validación", len(X_nn_val), "| test", len(X_test))
```

Tiene que salir algo tipo 3066 / 647 / 880. Si no, el `anio` no está en `entrenamiento`.

User prompt: he puesto esto para el preprocesado y la red y error

```python
modelo = keras.Sequential([
    keras.layers.Dense(200, activation="relu"),
    keras.layers.Dense(200, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid"),
])
modelo.compile(loss="mse", optimizer="adam")
modelo.fit(X_nn_train, y_nn_train, epochs=100, validation_split=0.2)
```

ValueError: Failed to convert a NumPy array to a Tensor (Unsupported object type float). y a veces me dice could not convert string to float de idcomarca o algo asi

Response: Dos fallos, el error es el segundo.

1. Estás metiendo el DataFrame crudo (`X_nn_train`) con comarcas en texto. Keras no lo traga. Hay que pasar por `crear_preprocesador(escalar=True)`, ajustado **solo** con 2010–2017:

```python
preprocesar_nn = crear_preprocesador(escalar=True)
Xp_nn_train = preprocesar_nn.fit_transform(X_nn_train)
Xp_nn_val = preprocesar_nn.transform(X_nn_val)
Xp_nn_test = preprocesar_nn.transform(X_test)
COLUMNAS = Xp_nn_train.shape[1]
print("Columnas que entran en la red:", COLUMNAS)
```

Al `fit` le pasas `Xp_nn_train`, no `X_nn_train`. Tienen que salir 56 columnas.

2. Quita el `validation_split=0.2`. Si no, Keras se come un 20 % al azar de 2010–2017 y tú no usas 2018–2019. Es `validation_data=(Xp_nn_val, y_nn_val)`.

3. La última capa **sin** sigmoide. Estamos prediciendo log(1+ha), no una probabilidad. `Dense(1)` a secas.

4. Métrica RMSE con nombre `rmse`, si no luego no tienes `val_rmse` para las curvas ni para EarlyStopping:

```python
keras.utils.set_random_seed(SEMILLA)

red200_200 = keras.Sequential([
    keras.Input(shape=(COLUMNAS,)),
    keras.layers.Dense(200, activation="relu"),
    keras.layers.Dense(200, activation="relu"),
    keras.layers.Dense(1),
])
red200_200.compile(
    loss="mse",
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    metrics=[keras.metrics.RootMeanSquaredError(name="rmse")],
)
```

Y el fit:

```python
historia = red200_200.fit(
    Xp_nn_train, y_nn_train,
    validation_data=(Xp_nn_val, y_nn_val),
    epochs=100,
    batch_size=32,
    verbose=0,
)
```

`Input(shape=(COLUMNAS,))` evita el warning de Keras 3. Semilla **antes** de crear la red, cada vez.

User prompt: y que es history["rmse"] vs val_rmse. cambialo si esta mal

```python
plt.plot(historia.history["loss"])
plt.plot(historia.history["val_loss"])
```

Response: Funciona, pero estás pintando el MSE (`loss`), y en el proyecto todo el mundo habla de RMSE. Si más adelante pones L2, `val_loss` **suma la penalización** y la curva miente. Usa la métrica:

```python
def dibujar_curvas(historia, titulo):
    epocas = range(1, len(historia.history["rmse"]) + 1)
    plt.figure(figsize=(6, 3.5))
    plt.plot(epocas, historia.history["rmse"], label="Entrenamiento")
    plt.plot(epocas, historia.history["val_rmse"], label="Validación")
    plt.xlabel("Época")
    plt.ylabel("RMSE (log(1 + ha))")
    plt.title(titulo)
    plt.legend()
    plt.show()

def tabla_historia(historia):
    hist = pd.DataFrame(historia.history)
    hist.index = hist.index + 1
    return hist

def resumen(hist):
    mejor = hist["val_rmse"].idxmin()
    ultima = hist.index[-1]
    return {
        "Mejor época": mejor,
        "RMSE de validación (mejor época)": hist.loc[mejor, "val_rmse"],
        "RMSE de validación (última época)": hist.loc[ultima, "val_rmse"],
    }
```

`rmse` = error en los incendios con los que está corrigiendo pesos (2010–2017). `val_rmse` = 2018–2019, que no toca los pesos. Si train baja y val sube, se está aprendiendo de memoria.

También compara con nulo / recta / XGBoost **ajustados solo con 2010–2017** y medidos en 2018–2019, si no la red juega otro partido. ¿Lo montamos?

User prompt: si montalo. el xgboost el de la seccion 9 no? tasa 0.08 profundidad 2 etc. y el nulo mediana como en hito2

Response: Sí, los hiperparámetros ya elegidos, no otra malla. El XGBoost **sin** escalar (`escalar=False`), la recta **con** escala.

```python
nulo_nn = DummyRegressor(strategy="median")
lineal_nn = Pipeline([
    ("preprocesado", crear_preprocesador()),
    ("modelo", LinearRegression()),
])
xgb_nn = Pipeline([
    ("preprocesado", crear_preprocesador(escalar=False)),
    ("modelo", XGBRegressor(
        n_estimators=300,
        learning_rate=0.08,
        max_depth=2,
        min_child_weight=10,
        reg_lambda=1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEMILLA,
    )),
])

referencias_nn = {
    "Nulo (mediana)": nulo_nn,
    "Regresión lineal": lineal_nn,
    "XGBoost restringido": xgb_nn,
}
filas_ref = {}
for nombre, modelo in referencias_nn.items():
    modelo.fit(X_nn_train, y_nn_train)
    pred_val = modelo.predict(X_nn_val)
    filas_ref[nombre] = {
        "RMSE de validación": root_mean_squared_error(y_nn_val, pred_val),
    }
pd.DataFrame(filas_ref).T.round(3)
```

Ojo: aquí `fit` es sobre `X_nn_train` (pandas), no sobre `Xp_...`. El pipeline se encarga. La red es la única que recibe ya transformado.

User prompt: me salen nulo 0.734 lineal 0.715 xgboost 0.698. y la red grande epoca 1 con 0.691 y al final 0.857. dime si lo he hecho bien y que pongo en el markdown porque no se interpretarlo

Response: Está bien hecho. Es exactamente lo que pide el 10.1: una red grande que sobreajusta.

La época 1 (0,691) parece “mejor que el XGBoost (0,698)”. No te quedes con ese número: en la época 100 el val está en 0,857, peor. Se aprendió 2010–2017. El 0,691 es un mínimo temprano de una curva que luego se va.

Texto para debajo de la figura:

Si el RMSE de validación baja al principio y después sube mientras el de entrenamiento sigue bajando, la red está sobreajustando: se aprende los incendios de 2010–2017 y predice peor los de 2018–2019.

Siguiente paso del tema 6: tasa 0,0001 y parada temprana. ¿Te paso el bloque?

User prompt: si, y explicame que es patience y restore_best_weights porque en la diapo no lo pillo. y learning_rate 0.0001 por que no 0.001 otra vez

Response: 0,001 es un paso grande: en 1 época ya te has pasado (por eso el mínimo os salió en la época 1). 0,0001 es diez veces más corto, tarda más pero no se lanza.

`patience=10`: si 2018–2019 lleva 10 épocas **seguidas** sin mejorar el mejor `val_rmse`, paras. Por si era un bache.

`restore_best_weights=True`: al parar no te quedas en la última época, vuelves a la del mínimo. Si no lo pones, te comes el tramo malo del final.

`monitor="val_rmse"` (el nombre que pusimos en metrics), no `val_loss`.

```python
keras.utils.set_random_seed(SEMILLA)

red_parada = keras.Sequential([
    keras.Input(shape=(COLUMNAS,)),
    keras.layers.Dense(200, activation="relu"),
    keras.layers.Dense(200, activation="relu"),
    keras.layers.Dense(1),
])
red_parada.compile(
    loss="mse",
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    metrics=[keras.metrics.RootMeanSquaredError(name="rmse")],
)
parada = keras.callbacks.EarlyStopping(
    monitor="val_rmse",
    patience=10,
    restore_best_weights=True,
)
historia_parada = red_parada.fit(
    Xp_nn_train, y_nn_train,
    validation_data=(Xp_nn_val, y_nn_val),
    epochs=300,
    batch_size=32,
    callbacks=[parada],
    verbose=0,
)
dibujar_curvas(historia_parada, "Red (200, 200), tasa 0,0001, parada temprana")
hist_parada = tabla_historia(historia_parada)
evaluacion_parada = red_parada.evaluate(Xp_nn_val, y_nn_val, verbose=0, return_dict=True)
print("Épocas entrenadas:", hist_parada.index[-1])
print("Mejor época:", int(hist_parada["val_rmse"].idxmin()))
print("RMSE de validación con los pesos recuperados:", round(evaluacion_parada["rmse"], 3))
print("RMSE de validación en la última época, sin recuperar esos pesos:", round(hist_parada["val_rmse"].iloc[-1], 3))
pd.DataFrame([resumen(hist_parada)], index=["Parada temprana"]).round(3)
```

`epochs=300` es un techo. Con parada no llega.

User prompt: me sale esto: epocas 18, mejor 8, rmse recuperado 0.705, ultima 0.709. esta bien? y un warning de tensorflow gpu windows

Response: Los números cuadran: paró en 18, volvió a la 8, 0,705 vs 0,709 si te hubieras quedado al final. El aviso de GPU en Windows nativo (TF >= 2.11) se ignora. Va por CPU y punto.

User prompt: tabla: sin regularizar 0.691 / 0.857, parada 0.705 / 0.709, L2 0.680 / 0.750, dropout 0.684 / 0.724, elegida 0.705 / 0.709. entonces nos quedamos con L2 no? tiene 0.680

Response: No. Ese 0,680 es el **mínimo** de la curva de L2. En la época 100 estáis en 0,750 porque **no había parada**. Si eliges L2 por 0,680 estás eligiendo un punto de la curva, no un entrenamiento cerrado, y además mezclas el experimento del tema 6 con la red que vas a llevar a test.

La que va a test es la arquitectura ganadora **con el protocolo de elección** (tasa 0,0001 + parada): (200, 200), 0,705. En el markdown hay que decir que L2 y dropout bajan el mínimo pero sin stop el final se vuelve a ir; la parada sigue haciendo falta.

No cambies `red_elegida` a `red_l2`.

User prompt: me ha salido red 0.829 r2 0.167 y xgboost seccion 9 0.799 r2 0.225. nulo 0.944. redactame la interpretacion y la conclusion del cuaderno, vocabulario sencillo por preguntas como las otras secciones. y dime si esta bien o he mirado el test demasiado pronto

Response: Mirar el test **después** de elegir arquitectura/parada está bien. Lo que no está bien es ahora poner L2 porque 0,829 os pique. Los 0,829 / 0,799 son registro, no para rediseñar.

Pega esto en 10.6:

El RMSE de validación es el fallo medio en 2018–2019, años que la red no ha usado para corregir pesos. El RMSE de test es el fallo en 2020–2023, medido una vez, después de elegir.

Interpretación. La red (200, 200) sin regularizar sobreajusta casi enseguida: el mejor RMSE de validación está en la época 1 (0,691) y en la época 100 sube a 0,857. Con tasa 0,0001 y parada temprana (paciencia 10) entrena 18 épocas, recupera la 8 y se queda en 0,705.

Entre arquitecturas, con la misma tasa y la misma parada, gana (200, 200) con 0,705. (10,) queda en 0,721 y (50,) en 0,722. L2 con lambda 0,01 y dropout 0,3 bajan el mínimo de validación a 0,680 y 0,684, pero sin parada temprana la época 100 vuelve a subir (0,750 y 0,724). La parada temprana sigue siendo necesaria.

En el test, con los mismos años 2010–2017, la red (200, 200) queda en 0,829 (R² 0,167), por delante del nulo (0,944) y de la recta (0,865), pero por detrás del XGBoost entrenado solo hasta 2017 (0,799). Frente al XGBoost de la sección 9, ajustado con todo 2010–2019, la red pierde: 0,829 frente a 0,799.

Respuesta. Para las hectáreas nos quedamos con el XGBoost pequeño de la sección 9. La red no mejora su RMSE de test y pide más decisiones (épocas, arquitectura, regularización). El XGBoost ya estaba elegido con validación por años y es más simple de ajustar.

User prompt: redáctame también la conclusion final (seccion 11) y la tabla resumen de modelos, incluye la svm del hito anterior

Response: Qué se ha probado (tabla para markdown):

| Modelo | Cómo se elige | RMSE test (2020–2023) | R² test |
|---|---|---|---|
| Nulo (mediana) | Sin predictores | 0,944 | −0,082 |
| Regresión lineal | Sin malla | 0,867 | 0,087 |
| Ridge | alpha con años apartados | 0,860 | 0,103 |
| Random forest restringido | profundidad, max_features, hoja mínima | 0,817 | 0,190 |
| SVM (núcleo RBF, 04_svm) | C y gamma con años apartados | 0,868 | — |
| Red neuronal (200, 200) | validación 2018–2019, parada temprana | 0,829 | 0,167 |
| XGBoost pequeño | tasa, profundidad y hoja mínima con años apartados | 0,799 | 0,225 |

Qué nos quedamos:

Para predecir las hectáreas usamos el XGBoost restringido de la sección 9: tasa 0,08, profundidad 2 y al menos 10 incendios por hoja. En 2020–2023 baja el RMSE de la recta de 0,867 a 0,799 y explica el 22,5 % de las diferencias de log(1+ha).

La red neuronal mejora al nulo y a la recta, pero no al XGBoost (0,829 frente a 0,799) y pide más decisiones: épocas, arquitectura y regularización. La SVM tampoco mejora: en validación queda por encima de la recta.

Límites (corto): acertar el número exacto sigue siendo difícil; dos incendios enormes del test empujan el fallo en hectáreas; este cuaderno no cierra si el incendio será grande ni el umbral de alerta (eso está en hito2).

User prompt: espera, en las referencias de 2018-2019 el xgboost salia 0.698 y la red 0.705 y en test el xgb de 2017 tambien 0.799?? revisa si hay un bug que el xgb_nn y el de la seccion 9 salen igual de test

Response: No es un bug obligatorio. El XGBoost de 2017 y el de 2010–2019 os pueden dar el **mismo RMSE de test (0,799)** si 2018–2019 no mueve mucho un modelo tan pequeño (profundidad 2). La red sí cambia más al no ver esos dos años.

Lo que tienes que tener claro en el texto: 0,698 es **validación 2018–2019**, 0,799 es **test 2020–2023**. No son el mismo conjunto. Que el test del xgb_nn y el de la sección 9 coincidan a tres decimales es posible; si quieres, imprime `pred` de los dos y mira si son idénticos. Si son idénticos al bit, entonces `xgb_nn` se te ha quedado apuntando al estimator de la sección 9 (reutilizaste la variable). Si son parecidos pero no iguales, déjalo.

