import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Configuración general de la página
st.set_page_config(
    page_title="Dashboard de Rotación de Personal",
    page_icon="📊",
    layout="wide"
)

# Estilo visual limpio para los gráficos
sns.set_theme(style="whitegrid")


@st.cache_data
def cargar_datos():
    """Carga el dataset de IBM HR Analytics desde el archivo CSV local."""
    return pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")


df = cargar_datos()

# ==============================================================================
# TÍTULO PRINCIPAL
# ==============================================================================
st.title("Análisis de Rotación de Personal — IBM HR Analytics")
st.markdown(
    "Dashboard interactivo basado en el Análisis Exploratorio de Datos (EDA) de la Tarea 3. "
    "Permite explorar cómo varía la salida de empleados según el departamento, la edad y el ingreso mensual."
)

# ==============================================================================
# BARRA LATERAL (SIDEBAR) - FILTROS INTERACTIVOS
# ==============================================================================
with st.sidebar:
    st.header("Filtros de exploración")

    # Filtro categórico (st.selectbox)
    opciones_depto = ["Todos"] + sorted(df["Department"].unique().tolist())
    depto_seleccionado = st.selectbox(
        "Departamento:",
        options=opciones_depto,
        index=0
    )

    # Segundo filtro categórico para mayor detalle
    opciones_horas_extra = ["Todos", "Yes", "No"]
    horas_extra = st.selectbox(
        "¿Trabaja horas extra (OverTime)?:",
        options=opciones_horas_extra,
        index=0
    )

    # Filtro numérico (st.slider)
    edad_min = int(df["Age"].min())
    edad_max = int(df["Age"].max())
    rango_edad = st.slider(
        "Rango de edad (años):",
        min_value=edad_min,
        max_value=edad_max,
        value=(edad_min, edad_max)
    )

# Aplicar filtros al DataFrame
df_filtrado = df.copy()
if depto_seleccionado != "Todos":
    df_filtrado = df_filtrado[df_filtrado["Department"] == depto_seleccionado]

if horas_extra != "Todos":
    df_filtrado = df_filtrado[df_filtrado["OverTime"] == horas_extra]

df_filtrado = df_filtrado[
    (df_filtrado["Age"] >= rango_edad[0]) & (df_filtrado["Age"] <= rango_edad[1])
]

# Verificar que existan registros tras filtrar
if df_filtrado.empty:
    st.warning("No hay empleados que coincidan con los filtros seleccionados. Ajusta los controles de la barra lateral.")
    st.stop()

# ==============================================================================
# SECCIÓN 1: EXPLORACIÓN DE DATOS (MÉTRICAS Y TABLA)
# ==============================================================================
st.header("1. Exploración de datos")

total_registros = len(df_filtrado)
salidas = (df_filtrado["Attrition"] == "Yes").sum()
tasa_rotacion = (salidas / total_registros) * 100
edad_media = df_filtrado["Age"].mean()
edad_std = df_filtrado["Age"].std()
ingreso_medio = df_filtrado["MonthlyIncome"].mean()
ingreso_std = df_filtrado["MonthlyIncome"].std()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Empleados filtrados", f"{total_registros:,}")
col2.metric("Tasa de rotación", f"{tasa_rotacion:.1f}%", f"{salidas} salidas")
col3.metric("Edad promedio", f"{edad_media:.1f} años", f"DE: {edad_std:.1f} años")
col4.metric("Ingreso mensual promedio", f"${ingreso_medio:,.0f}", f"DE: ${ingreso_std:,.0f}")

st.subheader("Vista previa de los registros filtrados")
columnas_vista = [
    "Department", "JobRole", "Attrition", "Age",
    "MonthlyIncome", "OverTime", "YearsAtCompany", "JobSatisfaction"
]
st.dataframe(df_filtrado[columnas_vista], use_container_width=True, height=280)

# ==============================================================================
# SECCIÓN 2: VISUALIZACIONES INTERACTIVAS
# ==============================================================================
st.header("2. Visualizaciones del análisis")

graf_col1, graf_col2 = st.columns(2)

# Gráfico 1: Porcentaje de rotación por departamento
with graf_col1:
    st.subheader("Porcentaje de rotación por departamento")
    resumen_depto = (
        df_filtrado.groupby("Department")["Attrition"]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .reset_index(name="Porcentaje_Rotacion")
        .sort_values("Porcentaje_Rotacion", ascending=False)
    )
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    sns.barplot(
        data=resumen_depto,
        x="Department",
        y="Porcentaje_Rotacion",
        palette="Blues_d",
        ax=ax1
    )
    ax1.set_title("Porcentaje de empleados que dejaron la empresa")
    ax1.set_xlabel("Departamento")
    ax1.set_ylabel("Rotación (%)")
    ax1.set_ylim(0, max(resumen_depto["Porcentaje_Rotacion"].max() * 1.2, 5))
    for p in ax1.patches:
        ax1.annotate(
            f"{p.get_height():.1f}%",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center", va="bottom", fontsize=10
        )
    plt.xticks(rotation=10)
    plt.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

# Gráfico 2: Distribución de la edad según rotación
with graf_col2:
    st.subheader("Distribución de edad según permanencia")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.histplot(
        data=df_filtrado,
        x="Age",
        hue="Attrition",
        kde=True,
        bins=15,
        palette={"No": "#2b7bba", "Yes": "#d95f02"},
        ax=ax2
    )
    ax2.set_title("Edad de quienes permanecen vs. quienes se van")
    ax2.set_xlabel("Edad (años)")
    ax2.set_ylabel("Cantidad de empleados")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

# Gráfico 3: Comparación de ingreso mensual según rotación
st.subheader("Comparación de ingreso mensual según permanencia")
fig3, ax3 = plt.subplots(figsize=(10, 4))
sns.boxplot(
    data=df_filtrado,
    x="Department",
    y="MonthlyIncome",
    hue="Attrition",
    palette={"No": "#2b7bba", "Yes": "#d95f02"},
    ax=ax3
)
ax3.set_title("Ingreso mensual por departamento según si dejó o no la empresa")
ax3.set_xlabel("Departamento")
ax3.set_ylabel("Ingreso mensual (USD)")
plt.tight_layout()
st.pyplot(fig3)
plt.close(fig3)

# ==============================================================================
# SECCIÓN 3: VALIDACIÓN ESTADÍSTICA (TAREA 3 PARTE 1)
# ==============================================================================
st.header("3. Validación estadística")

edad_si = df_filtrado[df_filtrado["Attrition"] == "Yes"]["Age"]
edad_no = df_filtrado[df_filtrado["Attrition"] == "No"]["Age"]

if len(edad_si) >= 2 and len(edad_no) >= 2:
    t_stat, p_valor = stats.ttest_ind(edad_si, edad_no, equal_var=False)
    val_c1, val_c2, val_c3 = st.columns(3)
    val_c1.metric("Edad promedio (se fueron)", f"{edad_si.mean():.1f} años")
    val_c2.metric("Edad promedio (permanecen)", f"{edad_no.mean():.1f} años")
    val_c3.metric("Diferencia estadísticamente clara", "Sí" if p_valor < 0.05 else "No")

    if p_valor < 0.05:
        st.info(
            f"La diferencia de edad entre ambos grupos es real y no producto del azar: "
            f"en los datos filtrados, quienes dejan la empresa tienen en promedio {edad_si.mean():.1f} años, "
            f"frente a {edad_no.mean():.1f} años de quienes permanecen (prueba t de Welch: t = {t_stat:.2f}, p = {p_valor:.4f})."
        )
    else:
        st.info(
            f"Con los filtros actuales no se observa una diferencia concluyente en la edad promedio "
            f"entre quienes se van ({edad_si.mean():.1f} años) y quienes se quedan ({edad_no.mean():.1f} años) "
            f"(t = {t_stat:.2f}, p = {p_valor:.4f})."
        )
else:
    st.warning("Se necesitan al menos 2 empleados en cada grupo ('Yes' y 'No') dentro del filtro actual para ejecutar la comparación de edades.")

# ==============================================================================
# SECCIÓN 4: HALLAZGOS (NARRATIVA PARA AUDIENCIA NO TÉCNICA)
# ==============================================================================
st.header("4. Hallazgos principales para la toma de decisiones")

st.markdown("""
### ¿Qué analicé?
Se estudió la información laboral de **1,470 empleados** de la compañía registrados en la base de recursos humanos, comparando las características de quienes decidieron dejar la empresa frente a quienes continúan trabajando en ella, con especial énfasis en el departamento al que pertenecen, su edad y su nivel de ingresos.

### ¿Qué encontré?
En términos generales, aproximadamente **16 de cada 100 empleados (16.1%)** dejaron la organización. Sin embargo, la salida de personal no ocurre por igual en todas las áreas: el departamento de **Ventas** presenta la rotación más alta con un **20.6%**, seguido por **Recursos Humanos** con un **19.0%**, mientras que **Investigación y Desarrollo** muestra la mayor estabilidad con un **13.8%** de salidas. Además, se observó que las personas que renuncian suelen ser más jóvenes (alrededor de 34 años en promedio frente a 38 años de quienes permanecen) y perciben ingresos mensuales considerablemente más bajos.

### ¿Qué significa?
**Ingreso mensual según el nivel del cargo**

En los datos analizados, las personas con cargos de mayor nivel tendían a recibir ingresos mensuales más altos. También había diferencias de sueldo entre empleados del mismo nivel. Para revisar esas diferencias, la empresa podría comparar los sueldos de personas con funciones similares dentro de cada nivel.

Este análisis compara a distintos empleados. Para saber cuánto cambió el sueldo de una persona al ascender, habría que revisar su ingreso antes y después del ascenso.

### ¿Qué se recomendaría?
1. **Revisar los esquemas de compensación e incentivos en Ventas y Recursos Humanos**, priorizando a los perfiles jóvenes con alto potencial.
2. **Implementar planes de carrera y mentoría temprana** para fortalecer el vínculo de los empleados menores de 35 años con la organización.
3. **Monitorear las cargas de horas extra** mediante encuestas periódicas de clima laboral para prevenir el desgaste antes de que se traduzca en renuncias.
""")

# Dos visualizaciones ejecutivas en lenguaje no técnico para respaldar la narrativa
nar_col1, nar_col2 = st.columns(2)

with nar_col1:
    resumen_global_depto = (
        df.groupby("Department")["Attrition"]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .reset_index(name="Rotacion")
        .sort_values("Rotacion", ascending=False)
    )
    fig4, ax4 = plt.subplots(figsize=(6, 3.8))
    sns.barplot(data=resumen_global_depto, x="Department", y="Rotacion", palette="Oranges_d", ax=ax4)
    ax4.set_title("Ventas concentra la mayor salida de personal")
    ax4.set_xlabel("Área de la empresa")
    ax4.set_ylabel("Porcentaje de salidas (%)")
    ax4.set_ylim(0, 26)
    for p in ax4.patches:
        ax4.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2.0, p.get_height()), ha="center", va="bottom")
    plt.xticks(rotation=10)
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close(fig4)

with nar_col2:
    ingreso_grupo = (
        df.groupby("Attrition")["MonthlyIncome"]
        .mean()
        .reset_index()
        .replace({"No": "Permanece", "Yes": "Dejó la empresa"})
    )
    fig5, ax5 = plt.subplots(figsize=(6, 3.8))
    sns.barplot(data=ingreso_grupo, x="Attrition", y="MonthlyIncome", palette=["#2b7bba", "#d95f02"], ax=ax5)
    ax5.set_title("Quienes dejan la empresa tenían ingresos más bajos")
    ax5.set_xlabel("Situación del empleado")
    ax5.set_ylabel("Ingreso mensual promedio (USD)")
    ax5.set_ylim(0, 8200)
    for p in ax5.patches:
        ax5.annotate(f"${p.get_height():,.0f}", (p.get_x() + p.get_width() / 2.0, p.get_height()), ha="center", va="bottom")
    plt.tight_layout()
    st.pyplot(fig5)
    plt.close(fig5)