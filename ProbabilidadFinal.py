import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import requests
import json
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score

st.set_page_config(
    page_title="Analizador Bayesiano con Miku",
    page_icon="https://i.pinimg.com/originals/d8/1f/e6/d81fe6d70a185a7db799198796b149ff.jpg",
    layout="wide"
)

def main():
    st.markdown(
        """
        <style>
            [data-testid="stHeader"] {
                background-color: rgba(0,0,0,0);
                display: none;
            }
            .miku-header {
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100px;
                background-color: white; 
                z-index: 999999;
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 0 5% 0 5%;
                border-bottom: 2px solid #00D1FF;
                box-shadow: 0px 2px 5px rgba(0,0,0,0.1);
            }
            @media (prefers-color-scheme: dark) {
                .miku-header {
                    background-color: #0e1117;
                    border-bottom: 2px solid #32CD32;
                }
            }
            .main .block-container {
                padding-top: 120px !important;
            }

            .header-text {
                font-family: 'sans-serif';
                font-weight: bold;
                font-size: 24px;
                margin: 0;
            }
        </style>
        <div class="miku-header">
            <div class="header-text">SISTEMA ANALÍTICO BAYESIANO</div>
            <img src="https://i.postimg.cc/d1ncVS5G/MK.png" height="80">
        </div>
        """,
        unsafe_allow_html=True
    )
    archivo = st.file_uploader("Suba su archivo CSV de la encuesta", type=["csv"])

    if archivo is not None:
        df = pd.read_csv(archivo)
        df.columns = df.columns.str.strip()
        tipos = detectar_columnas(df)

        st.sidebar.title("Navegación")
        seccion = st.sidebar.radio("Ir a:", ["Visualización", "Análisis Bayesiano e IA"])

        if seccion == "Visualización":
            st.subheader("Distribución de Datos")
            visualizacion_Graficas(df)

            if tipos['date']:
                tablas_tiempo(df, tipos)
        else:
            ModuloBayesianoCompleto(df, tipos)

def tablas_tiempo(df, tipos):
    if tipos['date']:
        col_fecha = tipos['date'][0]
        df_plot = df.sort_values(col_fecha)
        df_plot['Cantidad de personas'] = range(1, len(df_plot) + 1)
        fig_linea = px.line(
            df_plot,
            x=col_fecha,
            y='Cantidad de personas',
            title="Evolución de Participación (Acumulada)",
            template="plotly_dark"
        )
        fig_linea.update_traces(line_shape='spline')
        st.plotly_chart(fig_linea, use_container_width=True)

        st.write("**Distribución por Hora del Día**")
        df['Hora'] = df[col_fecha].dt.hour
        fig_hora = px.histogram(
            df,
            x='Hora',
            nbins=24,
            title="Momentos de mayor actividad",
            color_discrete_sequence=['#32CD32']
        )
        fig_hora.update_layout(xaxis_title="Hora (0-23)", yaxis_title="Cantidad de Registros")
        st.plotly_chart(fig_hora, use_container_width=True)

        st.subheader("Análisis de Participación Temporal")

        df_temporal = df[col_fecha].dt.date.value_counts().reset_index()
        df_temporal.columns = ['Fecha', 'Frecuencia']
        df_temporal = df_temporal.sort_values('Fecha')

        fig_temp = px.area(
            df_temporal,
            x='Fecha',
            y='Frecuencia',
            title="Volumen de Respuestas Recibidas",
            labels={'Frecuencia': 'Número de Encuestados'},
            color_discrete_sequence=['#00D1FF']
        )

        fig_temp.update_traces(mode="lines+markers")
        st.plotly_chart(fig_temp, use_container_width=True)

def detectar_columnas(df):
    ignorar = ["Nombre de usuario"]
    columnas = [col for col in df.columns if col not in ignorar]
    df_filtrado = df[columnas]
    cols = {
        'num': df_filtrado.select_dtypes(include=[np.number]).columns.tolist(),
        'cat': df_filtrado.select_dtypes(include=['object', 'category']).columns.tolist(),
        'date': df.select_dtypes(include=['datetime64']).columns.tolist(),
        'bin': [col for col in columnas if df[col].nunique() == 2]
    }
    for col in df.columns:
        if 'fecha' in col.lower() or 'marca temporal' in col.lower():
            try:
                df[col] = pd.to_datetime(df[col])
                if col not in cols['date']: cols['date'].append(col)
            except:
                pass

    return cols
def columnas_a_numerico(df):
    df_num = df.copy()
    for col in df_num.columns:
        df_num[col] = pd.to_numeric(df_num[col], errors='coerce')
    return df_num

def calcular_probabilidades_bayes(df, target, evidencia_col):
    P_A = df[target].mean()

    moda = df[evidencia_col].mode()
    if len(moda) > 0:
        valor_evidencia = moda.iloc[0]
    else:
        valor_evidencia = None

    P_B = (df[evidencia_col] == valor_evidencia).mean() if valor_evidencia is not None else 0

    df_fallo = df[df[target] == 1]
    P_B_A = (df_fallo[evidencia_col] == valor_evidencia).mean() if len(
        df_fallo) > 0 and valor_evidencia is not None else 0
    P_A_B = (P_B_A * P_A) / P_B if P_B > 0 else 0

    return P_A, P_B_A, P_A_B, valor_evidencia


def generar_insights_ia(prior, posterior, acc=None, sens=None):
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent"
    api_key = "AIzaSyBkpDKJ_DM9chQuR3NMyCYocNfjPQTQ-MQ"

    acc_text = f"{acc:.2%}" if acc is not None else "N/A"
    prior_text = f"{prior:.2%}"
    post_text = f"{posterior:.2%}"

    texto_prompt = f"""
        Eres Miku Nakano. Eres tímida, usas un tono suave, sueles dudar un poco de ti misma pero eres muy inteligente en historia y datos. 
        Algunas veces usas expresiones como "Umm...", "bueno...", o "Supongo que...".

        Analiza estos resultados (sé técnica pero con esa personalidad):
        - Probabilidad Inicial: {prior_text}
        - Probabilidad con Evidencia: {post_text}
        - Exactitud (Accuracy): {acc_text}

        Dime 3 conclusiones breves. no te presentes al inicio.
        """

    payload = {"contents": [{"parts": [{"text": texto_prompt}]}]}
    headers = {'Content-Type': 'application/json'}

    try:
        response = requests.post(f"{url}?key={api_key}", headers=headers, data=json.dumps(payload))
        res_json = response.json()

        if 'error' in res_json:
            return f"Error de la API: {res_json['error']['message']}"

        if 'candidates' not in res_json:
            return f"Miku fue censurada o bloqueada. Respuesta cruda: {res_json}"

        return res_json['candidates'][0]['content']['parts'][0]['text']
    except Exception as e:
        return f"Error de conexión: {str(e)}"

def ModuloBayesianoCompleto(df, tipos):
    st.header("Inferencia Bayesiana")

    opciones = tipos['cat'] + tipos['num']
    target = st.selectbox("Variable Objetivo (Evento Anómalo)", opciones)

    posibles_evidencias = [c for c in opciones if c != target]
    evidencia_col = st.selectbox("Variable de Evidencia (Causa posible)", posibles_evidencias)

    df_bayes = columnas_a_numerico(df)
    tipos_bayes = detectar_columnas(df_bayes)

    for col in tipos['cat']:
        df_bayes[col] = LabelEncoder().fit_transform(df[col].astype(str))

    if df[target].dtype == 'object':
        valor_positivo = st.selectbox("Seleccione el valor positivo del target", df[target].unique())
        df_bayes[target] = df[target].apply(lambda x: 1 if x == valor_positivo else 0)
        st.info(f"Calculando probabilidad para: **{valor_positivo}**")

    p_a, p_b_a, p_a_b, val_ev = calcular_probabilidades_bayes(df_bayes, target, evidencia_col)

    m1, m2, m3 = st.columns([1, 1, 0.5])
    m1.metric("P(A) Prior(Probabilidad de la teoria inicial)", f"{p_a:.2%}")
    m2.metric(f"P(A|B) Posterior(Probabilidad después de la evidencia)", f"{p_a_b:.2%}")
    m3.write(f"Evidencia analizada: **{val_ev}**")

    fig = px.bar(x=['Antes de la evidencia', 'Después de la evidencia'],
                 y=[p_a, p_a_b],
                 title="Impacto del Teorema de Bayes",
                 labels={'x': 'Estado', 'y': 'Probabilidad'},
                 color_discrete_sequence=['#32CD32'])
    st.plotly_chart(fig)

    st.divider()
    st.subheader("Clasificador y Métricas Técnicas")
    if tipos_bayes['num']:
        VPredictoras = st.multiselect(
            "Variables numéricas para el modelo",
            tipos_bayes['num'],
            default=tipos_bayes['num'][:1]
        )
        if VPredictoras:
            X = df_bayes[VPredictoras].fillna(0)
            y = df_bayes[target].fillna(0)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

            model = GaussianNB().fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred)

            if cm.size == 4:
                tn, fp, fn, tp = cm.ravel()
                sens = tp / (tp + fn) if (tp + fn) > 0 else 0
                espec = tn / (tn + fp) if (tn + fp) > 0 else 0
            else:
                sens, espec = 0, 0

            col_m1, col_m2, col_m3 = st.columns(3)
            col_m1.metric("Exactitud (Accuracy)", f"{acc:.2%}")
            col_m2.metric("Sensibilidad", f"{sens:.2%}")
            col_m3.metric("Especificidad", f"{espec:.2%}")

            st.plotly_chart(px.imshow(
                cm, text_auto=True,
                title="Matriz de Confusión (Predicciones)",
                labels=dict(x="Predicción", y="Valor Real"),
                color_continuous_scale='Blues'
            ))

            if st.button("Generar Insights con Miku"):
                with st.spinner("Miku está analizando..."):
                    st.image("https://i.postimg.cc/HsM6mWTL/mkp-removebg-preview.png", width=300)
                    res_ia = generar_insights_ia(p_a, p_a_b, acc, sens)
                    if res_ia:
                        st.markdown("Miku a concluido que:")
                        st.write(res_ia)
                        col1, col2, col3 = st.columns([0.2, 0.2, 0.1])
                        with col3:
                            st.image("https://i.postimg.cc/HWc20Wcw/mkc-removebg-preview.png", width=200)


def visualizacion_Graficas(df):
    ignorar = ["Nombre de usuario"]
    columnas = [col for col in df.columns if col not in ignorar]
    col_v1, col_v2 = st.columns(2)

    with col_v1:
        tipo_grafico = st.selectbox(
            "Tipo de Gráfico",
            ["Histograma", "Burbujas de Frecuencias", "Caja (Boxplot)", "Pastel"]
        )
        columna_x = st.selectbox("Seleccione la variable principal", columnas)
    with col_v2:
        Graf1V = (tipo_grafico == "Pastel" or tipo_grafico == "Burbujas de Frecuencias")

        columna_segunda = st.selectbox(
            "Variable secundaria (Color/Eje Y)",
            [None] + list(columnas),
            disabled=Graf1V,
            help="Deshabilitado para gráfico de pastel porque solo requiere una variable."
        )
    if tipo_grafico == "Histograma":
        fig = px.histogram(df, x=columna_x, color=columna_segunda, barmode='group',
                           color_discrete_sequence=px.colors.qualitative.Safe)

    elif tipo_grafico == "Burbujas de Frecuencias":
        df_counts = df[columna_x].value_counts().reset_index()
        df_counts.columns = [columna_x, 'Cantidad']

        fig = px.scatter(
            df_counts,
            x=columna_x,
            y='Cantidad',
            size='Cantidad',
            color='Cantidad',
            text='Cantidad',
            size_max=60,
            template="plotly_dark",
            title=f"Distribución de: {columna_x}"
        )
        fig.update_traces(
            textposition='top center',
            marker=dict(
                line=dict(width=2, color='white'),
            )
        )

        fig.update_layout(
            xaxis_title="Respuesta seleccionada",
            yaxis_title="Número de Alumnos",
            showlegend=False,
            xaxis=dict(tickangle=45)
        )

    elif tipo_grafico == "Caja (Boxplot)":
        fig = px.box(df, y=columna_x, color=columna_segunda,
                     color_discrete_sequence=['#00D1FF', '#32CD32'])

    elif tipo_grafico == "Pastel":
        df_pie = df[columna_x].value_counts().reset_index()
        df_pie.columns = [columna_x, 'Cantidad']
        fig = px.pie(df_pie, values='Cantidad', names=columna_x,
                     title=f"Distribución de {columna_x}",
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_traces(textposition='inside', textinfo='percent+label')

    st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()