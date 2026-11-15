import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# Configuracion general
st.set_page_config(
    page_title="Simulador - Regresión logística multinomial",
    layout="wide"
)

st.title("Simulador de regresión logística multinomial")
st.write(
    "La aplicación entrena modelos de regresión logística multinomial con los datos de CLV. "
    "Se incluyen dos análisis: la predicción de la marca a partir de variables numéricas "
    "y la predicción del desenlace de los negocios del CRM."
)

ARCHIVO_MARCAS = "Datos_Complementarios_CLV.xlsx"
ARCHIVO_CRM = "Datos_CLV_2026_Tec_v2.xlsx"


# ---------------------------------------------------------
# Datos de marcas (Datos_Complementarios_CLV.xlsx)
# ---------------------------------------------------------
# Cada hoja tiene su variable de marca, sus variables numericas
# y las variables que se transforman con logaritmo.
HOJAS = {
    "Existencias": {
        "hoja": 0,
        "marca": "marca",
        "variables": ["existencias", "valor_inventario"],
        "log": ["existencias", "valor_inventario"],
        "objetivo": "Marca_Existencias",
    },
    "Salidas de almacén": {
        "hoja": 1,
        "marca": "MARCA",
        "variables": ["ANO", "MES", "SALIDAS"],
        "log": ["SALIDAS"],
        "objetivo": "Marca_Salidas",
    },
    "Ventas": {
        "hoja": 2,
        "marca": "marc",
        "variables": ["precio_unitario", "total_unidades", "total_neto", "cp"],
        "log": ["precio_unitario", "total_unidades", "total_neto"],
        "objetivo": "Marca_Ventas",
    },
}


def transformar_marcas(datos, config):
    # Aplica logaritmo a las variables asimetricas
    X = datos[config["variables"]].astype(float).copy()
    for col in config["log"]:
        X[col] = np.log1p(X[col])
    return X


@st.cache_data(show_spinner="Cargando datos de marcas...")
def cargar_marcas(nombre):
    config = HOJAS[nombre]
    df = pd.read_excel(ARCHIVO_MARCAS, sheet_name=config["hoja"])
    df.columns = [c.strip() for c in df.columns]
    df[config["marca"]] = df[config["marca"]].astype(str).str.strip().str.upper()

    # En ventas: cp con mediana, sin duplicados y sin precios en 0
    if nombre == "Ventas":
        df["cp"] = df["cp"].fillna(df["cp"].median())
        df = df.drop_duplicates()
        df = df[df["precio_unitario"] > 0]

    # Outliers con IQR x3 sobre las variables en logaritmo
    X = transformar_marcas(df, config)
    ok = pd.Series(True, index=df.index)
    for col in config["log"]:
        q1, q3 = X[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        ok &= X[col].between(q1 - 3 * iqr, q3 + 3 * iqr)
    df = df[ok].copy()

    # Marcas con menos de 10 registros pasan a OTRAS
    conteo = df[config["marca"]].value_counts()
    raras = conteo[conteo < 10].index
    df["objetivo"] = df[config["marca"]].where(~df[config["marca"]].isin(raras), "OTRAS")
    return df


# ---------------------------------------------------------
# Datos del CRM (hoja Negocios_CRM)
# ---------------------------------------------------------
CRM_NUMERICAS = ["numero_actividades", "log_valor", "tiene_valor", "antiguedad_dias", "mes_creacion"]
CRM_CATEGORICAS = ["tipo_negocio", "nombre_pipeline", "oportunidad_ruta", "nombre_zona", "vendedor"]


@st.cache_data(show_spinner="Cargando datos del CRM...")
def cargar_crm():
    df = pd.read_excel(ARCHIVO_CRM, sheet_name="Negocios_CRM")
    df = df.drop(columns=["Unnamed: 19"], errors="ignore")

    # Registros desalineados
    actividades = pd.to_numeric(df["numero_actividades"], errors="coerce")
    fechas = pd.to_datetime(df["fecha_creacion"], errors="coerce", utc=True, format="ISO8601")
    desalineados = (actividades.isna() & df["numero_actividades"].notna()) | fechas.isna()
    df = df.loc[~desalineados].copy()

    # Columnas numericas y fechas
    df["numero_actividades"] = pd.to_numeric(df["numero_actividades"], errors="coerce").fillna(0)
    df["valor_previsto"] = pd.to_numeric(df["valor_previsto"], errors="coerce").fillna(0)
    df["fecha_creacion"] = pd.to_datetime(df["fecha_creacion"], errors="coerce", utc=True, format="ISO8601")

    # Variables derivadas
    fecha_corte = df["fecha_creacion"].max()
    df["antiguedad_dias"] = (fecha_corte - df["fecha_creacion"]).dt.total_seconds() / 86400
    df["mes_creacion"] = df["fecha_creacion"].dt.month
    df["log_valor"] = np.log1p(df["valor_previsto"])
    df["tiene_valor"] = (df["valor_previsto"] > 0).astype(int)

    # Solo categorias validas
    validas = {
        "tipo_negocio": ["Cliente existente", "Cliente nuevo"],
        "nombre_pipeline": ["Pipeline De Ventas", "Ventas - Main", "Mapeo En Ruta", "Educación Contínua"],
        "oportunidad_ruta": ["No", "Si", "Mapeo En Ruta"],
        "nombre_zona": ["Zona Metropolitana", "Zona Sur Este Golfo de México", "Zona Bajío",
                        "Zona Occidente Pacífico", "Zona Noreste"],
    }
    for col, valores in validas.items():
        df[col] = df[col].where(df[col].isin(valores)).fillna("Sin dato")

    # Vendedores con menos de 30 negocios pasan a Otros
    conteo = df["vendedor"].value_counts()
    frecuentes = conteo[conteo >= 30].index
    df["vendedor"] = df["vendedor"].where(df["vendedor"].isin(frecuentes), "Otros")

    # Variable objetivo: desenlace del negocio
    mapa = {
        "Cierre Ganado": "Ganado",
        "Ganado": "Ganado",
        "Recepción De Pago": "Ganado",
        "Cierre Perdido": "Perdido",
        "Perdido": "Perdido",
    }
    df["objetivo"] = df["nombre_etapa"].map(mapa)
    df.loc[df["nombre_etapa"].notna() & df["objetivo"].isna(), "objetivo"] = "En proceso"
    df = df.dropna(subset=["objetivo"]).copy()

    for col in ["numero_actividades", "antiguedad_dias", "mes_creacion", "log_valor"]:
        df[col] = df[col].fillna(df[col].median())
    return df


def transformar_crm(datos):
    X = datos[CRM_NUMERICAS + CRM_CATEGORICAS]
    return pd.get_dummies(X, columns=CRM_CATEGORICAS, drop_first=True).astype(float)


# ---------------------------------------------------------
# Entrenamiento y metricas
# ---------------------------------------------------------
ANALISIS = list(HOJAS.keys()) + ["CRM"]


def datos_analisis(nombre):
    if nombre == "CRM":
        df = cargar_crm()
        X = transformar_crm(df)
    else:
        df = cargar_marcas(nombre)
        X = transformar_marcas(df, HOJAS[nombre])
    return df, X, df["objetivo"]


@st.cache_resource(show_spinner="Entrenando el modelo...")
def entrenar(nombre, balanceado):
    df, X, y = datos_analisis(nombre)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    modelo = Pipeline(steps=[
        ("escalador", StandardScaler()),
        ("clasificador", LogisticRegression(
            solver="lbfgs",
            max_iter=3000,
            class_weight="balanced" if balanceado else None
        ))
    ])
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)

    metricas = {
        "Exactitud": accuracy_score(y_test, y_pred),
        "Precisión ponderada": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Sensibilidad ponderada": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1 ponderado": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1 macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "Clase mayoritaria": y_test.value_counts(normalize=True).max(),
    }
    reporte = pd.DataFrame(classification_report(y_test, y_pred, zero_division=0, output_dict=True)).transpose()
    return {
        "modelo": modelo,
        "columnas": list(X.columns),
        "y_test": y_test,
        "y_pred": y_pred,
        "metricas": metricas,
        "reporte": reporte,
        "registros": len(df),
        "entrenamiento": len(X_train),
        "prueba": len(X_test),
        "clases": modelo.named_steps["clasificador"].classes_,
    }


def mostrar_metricas(res):
    m = res["metricas"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Exactitud", f"{m['Exactitud']:.2%}")
    c2.metric("Precisión ponderada", f"{m['Precisión ponderada']:.2%}")
    c3.metric("Sensibilidad ponderada", f"{m['Sensibilidad ponderada']:.2%}")
    c4.metric("F1 ponderado", f"{m['F1 ponderado']:.2%}")
    c5, c6, c7, _ = st.columns(4)
    c5.metric("F1 macro", f"{m['F1 macro']:.2%}")
    c6.metric("Clase mayoritaria", f"{m['Clase mayoritaria']:.2%}")
    ganancia = (m["Exactitud"] - m["Clase mayoritaria"]) * 100
    c7.metric("Ganancia sobre la clase mayoritaria", f"{ganancia:+.1f} pts")
    st.caption(
        "La clase mayoritaria es la exactitud que se obtiene si siempre se predice la categoría más frecuente. "
        "Un modelo útil debe superarla."
    )


def mostrar_matriz(res, maximo=10):
    clases = list(res["clases"])
    y_test = res["y_test"]
    if len(clases) > maximo:
        clases = list(y_test.value_counts().index[:maximo])
        st.caption(f"Se muestran las {maximo} categorías con más registros en prueba.")
    matriz = confusion_matrix(y_test, res["y_pred"], labels=clases)
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=clases).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False
    )
    ax.set_title("Matriz de confusión")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def mostrar_probabilidades(modelo, fila):
    clase = modelo.predict(fila)[0]
    prob = modelo.predict_proba(fila)[0]
    st.success(f"Categoría predicha: {clase}")
    df_prob = pd.DataFrame({
        "Categoría": modelo.named_steps["clasificador"].classes_,
        "Probabilidad": prob
    }).sort_values("Probabilidad", ascending=False).head(8)

    st.write("**Probabilidades más altas:**")
    for _, f in df_prob.iterrows():
        st.write(f"{f['Categoría']}: {f['Probabilidad']:.2%}")
        st.progress(float(f["Probabilidad"]))
    st.caption("La categoría predicha es la de mayor probabilidad. Es una estimación, no un resultado seguro.")


def elegir_variante(nombre):
    # Se elige el modelo con mayor F1 macro que supere a la clase mayoritaria.
    # Si ninguno la supera, se elige el de mayor exactitud.
    opciones = {"Sin ponderación": entrenar(nombre, False), "Clases balanceadas": entrenar(nombre, True)}
    validas = {k: v for k, v in opciones.items()
               if v["metricas"]["Exactitud"] > v["metricas"]["Clase mayoritaria"]}
    if validas:
        elegido = max(validas, key=lambda k: validas[k]["metricas"]["F1 macro"])
    else:
        elegido = max(opciones, key=lambda k: opciones[k]["metricas"]["Exactitud"])
    return elegido, opciones


tab_marcas, tab_crm, tab_mejores = st.tabs(["Predicción de marca", "Desenlace de negocios CRM", "Mejores modelos"])


# ---------------------------------------------------------
# Pestaña 1: prediccion de marca
# ---------------------------------------------------------
with tab_marcas:
    st.header("Predicción de la marca")
    st.write(
        "Se predice la marca en cada hoja de Datos_Complementarios_CLV.xlsx usando solo sus variables numéricas. "
        "Las marcas con menos de 10 registros se agrupan en OTRAS."
    )

    col_a, col_b = st.columns(2)
    hoja = col_a.selectbox("Hoja", list(HOJAS.keys()), index=2)
    variante = col_b.radio("Modelo", ["Sin ponderación", "Clases balanceadas"], horizontal=True, key="var_marcas")
    config = HOJAS[hoja]
    res = entrenar(hoja, variante == "Clases balanceadas")
    datos = cargar_marcas(hoja)

    st.subheader("Información del modelo")
    c1, c2, c3 = st.columns(3)
    c1.metric("Registros utilizados", f"{res['registros']:,}")
    c2.metric("Número de marcas", len(res["clases"]))
    c3.metric("Variables independientes", len(config["variables"]))
    st.caption(
        f"Variables: {', '.join(config['variables'])} | "
        f"Entrenamiento: {res['entrenamiento']:,} | Prueba: {res['prueba']:,}"
    )

    st.subheader("Desempeño del modelo")
    mostrar_metricas(res)

    with st.expander("Consultar reporte de clasificación"):
        st.dataframe(res["reporte"].style.format(precision=3), use_container_width=True)
    with st.expander("Consultar matriz de confusión"):
        mostrar_matriz(res)
    with st.expander("Consultar distribución de las marcas"):
        dist = datos["objetivo"].value_counts().rename_axis("Marca").reset_index(name="Registros")
        st.dataframe(dist, use_container_width=True)

    st.divider()
    st.subheader("Simulador de predicción")
    col_entrada, col_resultado = st.columns([1, 1.25])
    with col_entrada:
        valores = {}
        for var in config["variables"]:
            serie = datos[var].astype(float)
            minimo, maximo = float(serie.min()), float(serie.max())
            if maximo <= minimo:
                maximo = minimo + 1.0
            paso = 1.0 if var in ["ANO", "MES", "cp", "existencias", "SALIDAS", "total_unidades"] else 10.0
            valores[var] = st.number_input(
                var,
                min_value=minimo,
                max_value=maximo,
                value=float(serie.median()),
                step=paso,
                key=f"{hoja}_{var}"
            )
        predecir = st.button("Predecir marca", type="primary", use_container_width=True)

    with col_resultado:
        if predecir:
            fila = transformar_marcas(pd.DataFrame([valores]), config)
            mostrar_probabilidades(res["modelo"], fila)
        else:
            st.info("Ajusta los valores y presiona Predecir marca.")


# ---------------------------------------------------------
# Pestaña 2: desenlace de negocios CRM
# ---------------------------------------------------------
with tab_crm:
    st.header("Desenlace de negocios del CRM")
    st.write(
        "Se predice si un negocio termina Ganado, Perdido o En proceso con la hoja Negocios_CRM "
        "de Datos_CLV_2026_Tec_v2.xlsx. No se usan estatus, motivo_cierre_perdido ni fecha_cierre "
        "porque se capturan después del cierre."
    )

    variante_crm = st.radio("Modelo", ["Sin ponderación", "Clases balanceadas"], horizontal=True, key="var_crm")
    res_crm = entrenar("CRM", variante_crm == "Clases balanceadas")
    crm = cargar_crm()

    st.subheader("Información del modelo")
    c1, c2, c3 = st.columns(3)
    c1.metric("Registros utilizados", f"{res_crm['registros']:,}")
    c2.metric("Número de clases", len(res_crm["clases"]))
    c3.metric("Variables independientes", len(res_crm["columnas"]))
    st.caption(
        "Numéricas: numero_actividades, log_valor, tiene_valor, antiguedad_dias, mes_creacion. "
        "Categóricas: tipo_negocio, nombre_pipeline, oportunidad_ruta, nombre_zona, vendedor."
    )

    st.subheader("Desempeño del modelo")
    mostrar_metricas(res_crm)

    with st.expander("Consultar reporte de clasificación"):
        st.dataframe(res_crm["reporte"].style.format(precision=3), use_container_width=True)
    with st.expander("Consultar matriz de confusión"):
        mostrar_matriz(res_crm)
    with st.expander("Consultar coeficientes principales"):
        clf = res_crm["modelo"].named_steps["clasificador"]
        coef = pd.DataFrame(clf.coef_.T, index=res_crm["columnas"],
                            columns=[f"Coeficiente {c}" for c in clf.classes_])
        coef["Peso máximo"] = coef.abs().max(axis=1)
        st.dataframe(coef.sort_values("Peso máximo", ascending=False).head(10).round(3), use_container_width=True)
        st.caption("Un coeficiente positivo aumenta la probabilidad de esa clase frente a las demás.")

    st.divider()
    st.subheader("Simulador de predicción")
    col_entrada, col_resultado = st.columns([1, 1.25])
    with col_entrada:
        actividades = st.number_input("Número de actividades", min_value=0, max_value=int(crm["numero_actividades"].max()),
                                      value=0, step=1)
        valor = st.number_input("Valor previsto", min_value=0.0, max_value=float(crm["valor_previsto"].max()),
                                value=0.0, step=1000.0)
        antiguedad = st.number_input("Antigüedad en días", min_value=0.0,
                                     max_value=float(crm["antiguedad_dias"].max()), value=30.0, step=1.0)
        mes = st.number_input("Mes de creación", min_value=1, max_value=12, value=6, step=1)
        entradas = {}
        for col in CRM_CATEGORICAS:
            opciones = crm[col].value_counts().index.tolist()
            entradas[col] = st.selectbox(col, opciones, key=f"crm_{col}")
        predecir_crm = st.button("Predecir desenlace", type="primary", use_container_width=True)

    with col_resultado:
        if predecir_crm:
            nuevo = pd.DataFrame([{
                "numero_actividades": actividades,
                "log_valor": np.log1p(valor),
                "tiene_valor": int(valor > 0),
                "antiguedad_dias": antiguedad,
                "mes_creacion": mes,
                **entradas
            }])
            fila = pd.get_dummies(nuevo, columns=CRM_CATEGORICAS).astype(float)
            fila = fila.reindex(columns=res_crm["columnas"], fill_value=0.0)
            mostrar_probabilidades(res_crm["modelo"], fila)
        else:
            st.info("Ajusta los valores y presiona Predecir desenlace.")


# ---------------------------------------------------------
# Pestaña 3: mejores modelos
# ---------------------------------------------------------
with tab_mejores:
    st.header("Mejores modelos")
    st.write(
        "Para cada análisis se entrenaron dos versiones: sin ponderación y con clases balanceadas. "
        "Se elige la de mayor F1 macro, siempre que su exactitud supere a la clase mayoritaria. "
        "Si ninguna la supera, se elige la de mayor exactitud."
    )

    variables_txt = {k: ", ".join(v["variables"]) for k, v in HOJAS.items()}
    variables_txt["CRM"] = ("numero_actividades, valor previsto (log y si tiene valor), antigüedad, mes de creación, "
                            "tipo de negocio, pipeline, oportunidad en ruta, zona y vendedor")
    objetivo_txt = {k: v["objetivo"] for k, v in HOJAS.items()}
    objetivo_txt["CRM"] = "Desenlace (Ganado, Perdido, En proceso)"
    fuente_txt = {
        "Existencias": "Datos_Complementarios_CLV.xlsx, hoja Existencias",
        "Salidas de almacén": "Datos_Complementarios_CLV.xlsx, hoja Histórico_Entradas_SAlidas",
        "Ventas": "Datos_Complementarios_CLV.xlsx, hoja Histórico_Ventas",
        "CRM": "Datos_CLV_2026_Tec_v2.xlsx, hoja Negocios_CRM",
    }

    filas = []
    todas = []
    elegidos = {}
    for nombre in ANALISIS:
        elegido, opciones = elegir_variante(nombre)
        elegidos[nombre] = (elegido, opciones[elegido])
        r = opciones[elegido]
        m = r["metricas"]
        filas.append({
            "Análisis": nombre,
            "Variable a predecir": objetivo_txt[nombre],
            "Modelo elegido": elegido,
            "Clases": len(r["clases"]),
            "Registros": r["registros"],
            "Exactitud": m["Exactitud"],
            "Clase mayoritaria": m["Clase mayoritaria"],
            "Precisión pond.": m["Precisión ponderada"],
            "Sensibilidad pond.": m["Sensibilidad ponderada"],
            "F1 pond.": m["F1 ponderado"],
            "F1 macro": m["F1 macro"],
        })
        for var, rr in opciones.items():
            todas.append({"Análisis": nombre, "Modelo": var, **rr["metricas"]})

    resumen = pd.DataFrame(filas)
    st.subheader("Resumen")
    st.dataframe(
        resumen.style.format({c: "{:.2%}" for c in resumen.columns[5:]} | {"Registros": "{:,}"}),
        use_container_width=True, hide_index=True
    )

    # Grafica comparativa
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(resumen))
    w = 0.2
    for i, met in enumerate(["Exactitud", "Precisión pond.", "Sensibilidad pond.", "F1 macro"]):
        ax.bar(x + i * w, resumen[met], w, label=met)
    ax.scatter(x + 1.5 * w, resumen["Clase mayoritaria"], color="black", marker="_", s=900, label="Clase mayoritaria")
    ax.set_xticks(x + 1.5 * w)
    ax.set_xticklabels(resumen["Análisis"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Valor")
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Detalle por análisis")
    for nombre in ANALISIS:
        elegido, r = elegidos[nombre]
        m = r["metricas"]
        rep = r["reporte"].drop(index=["accuracy", "macro avg", "weighted avg"], errors="ignore")
        rep = rep[rep["support"] > 0]
        mejor = rep["f1-score"].idxmax()
        peor = rep["f1-score"].idxmin()
        with st.container(border=True):
            st.markdown(f"**{nombre}: {objetivo_txt[nombre]}**")
            st.write(f"Fuente: {fuente_txt[nombre]}.")
            st.write(f"Variables predictoras: {variables_txt[nombre]}.")
            st.write(f"Modelo elegido: regresión logística multinomial, {elegido.lower()}.")
            ganancia = (m["Exactitud"] - m["Clase mayoritaria"]) * 100
            st.write(
                f"Exactitud de {m['Exactitud']:.1%} contra {m['Clase mayoritaria']:.1%} de la clase mayoritaria "
                f"({ganancia:+.1f} puntos)."
            )
            st.write(
                f"Mejor categoría: {mejor} (F1 {rep.loc[mejor, 'f1-score']:.2f}). "
                f"Peor categoría: {peor} (F1 {rep.loc[peor, 'f1-score']:.2f})."
            )

    with st.expander("Consultar todas las versiones entrenadas"):
        tabla = pd.DataFrame(todas)
        st.dataframe(tabla.style.format({c: "{:.2%}" for c in tabla.columns[2:]}),
                     use_container_width=True, hide_index=True)

    st.subheader("Conclusiones")
    st.write("- El modelo del CRM es el más útil: supera a la clase mayoritaria y usa variables del proceso de venta.")
    st.write("- En salidas de almacén el modelo no supera a la clase mayoritaria: año, mes y cantidad no sirven para predecir la marca.")
    st.write("- En marcas, las variables numéricas solo identifican bien a las marcas con un perfil de precio o cantidad muy marcado.")
    st.write("- Las marcas pequeñas casi no se detectan. Balancear las clases mejora su sensibilidad pero baja la exactitud.")
    st.write("- Siempre hay que comparar la exactitud contra la clase mayoritaria, porque los datos están desbalanceados.")

st.divider()
st.caption("Modelos de regresión logística multinomial entrenados con 70% de los datos y evaluados con el 30% restante.")
