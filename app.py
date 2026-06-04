import streamlit as st
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer

from sklearn.metrics.pairwise import cosine_similarity

# ==================================================
# CONFIGURACION
# ==================================================

st.set_page_config(
    page_title="Búsqueda Semántica",
    page_icon="🔍",
    layout="wide"
)

# ==================================================
# CARGA RECURSOS
# ==================================================

@st.cache_resource
def cargar_modelo():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

@st.cache_data
def cargar_datos():

    df = pd.read_csv(
        "data/df_news.csv"
    )

    embeddings = np.load(
        "data/embeddings.npy"
    )

    return df, embeddings

modelo = cargar_modelo()

df, embeddings = cargar_datos()

# ==================================================
# FUNCION DE BUSQUEDA
# ==================================================

def buscar_noticias(
    consulta,
    model,
    embeddings,
    df,
    top_k=5
):

    embedding_consulta = model.encode(
        [consulta]
    )

    scores = cosine_similarity(
        embedding_consulta,
        embeddings
    ).flatten()

    indices = np.argsort(
        scores
    )[::-1][:top_k]

    return indices, scores

# ==================================================
# INTERFAZ
# ==================================================

st.title(
    "🔍 Búsqueda Semántica de Noticias"
)

st.markdown(
"""
Ejemplo de NLP utilizando:

- Embeddings
- Sentence Transformers
- Similitud del Coseno

La búsqueda se realiza por significado y no únicamente por palabras.
"""
)

st.markdown("---")

consulta = st.text_input(
    "Escribe tu consulta",
    placeholder="Ejemplo: innovación tecnológica en bancos"
)

top_k = st.slider(
    "Número de resultados",
    min_value=1,
    max_value=10,
    value=5
)

# ==================================================
# BUSQUEDA
# ==================================================

if st.button("Buscar"):

    if consulta.strip() == "":

        st.warning(
            "Introduce una consulta."
        )

    else:

        indices, scores = buscar_noticias(
            consulta,
            modelo,
            embeddings,
            df,
            top_k
        )

        st.success(
            f"Se encontraron {len(indices)} resultados."
        )

        st.markdown("---")

        for rank, idx in enumerate(
            indices,
            start=1
        ):

            with st.container():

                st.subheader(
                    f"Resultado {rank}"
                )

                st.write(
                    f"📊 Similitud: {scores[idx]:.4f}"
                )

                st.write(
                    f"🏷️ Categoría: {df.iloc[idx]['Type']}"
                )

                noticia = str(
                    df.iloc[idx]["news"]
                )

                st.write(
                    noticia[:1200]
                )

                st.markdown("---")

# ==================================================
# EJEMPLOS
# ==================================================

st.sidebar.header(
    "Consultas sugeridas"
)

st.sidebar.markdown("""
- innovación tecnológica en bancos
- problemas regulatorios de empresas chinas
- inteligencia artificial
- mercados financieros
- crecimiento económico
- automatización empresarial
""")

