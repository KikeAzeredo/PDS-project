import numpy as np
import pandas as pd
import streamlit as st
import html 
# ------------------------------------------------------------------
# CONFIGURAÇÃO: muda aqui os nomes se as tuas colunas forem diferentes
# ------------------------------------------------------------------
DATA_FILE = "artists_streams_info.csv"      # o ficheiro que o notebook grava no fim do scraping

COL = {
    "name":      "Artist Name",
    "image":     "Artist Image",     # link da foto do artista
    "spotify":   "Spotify Profile",  # link do perfil no Spotify
    "song":      "Top Song Name",    # nome da música com mais streams
    "song_url":  "Top Song",         # link dessa música no Spotify
    "song_streams": "Top Song Streams",   # opcional: se não existir, não aparece
    "song_preview": "Top Song Preview"
}


N_RECS = 4          # quantos recomendados mostrar (3, 4 ou 5)
SHORTLIST = 20      # quantos "mais parecidos" antes de escolher popular / hidden gems

# têm de somar 1, para a semelhança ficar entre 0 e 1
WEIGHTS = {"genre": 0.35, "language": 0.20, "decade": 0.15, "collab": 0.10, "type": 0.10, "sex": 0.10 }
assert abs(sum(WEIGHTS.values()) - 1) < 1e-9, "os pesos têm de somar 1"

PLACEHOLDER_IMG = "https://placehold.co/300x300?text=No+image"

st.set_page_config(page_title="Artist Recommender", page_icon="🎵", layout="wide")

st.markdown(
    """
    <style>
    /* Reduz a margem vazia no topo da página */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 1rem !important;
    }

    /* Esconde a barra transparente do topo do Streamlit (onde está o Deploy) */
    [data-testid="stHeader"] {
        background: transparent;
        height: 2rem;
    }

    /* Reduz o espaço gigante antes e depois da linha divisória (st.divider) */
    hr {
        margin-top: 0.75rem !important;
        margin-bottom: 0.75rem !important;
    }

    /* Spotify Green buttons (for both st.link_button and st.button) */
    [data-testid="stLinkButton"] a,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"] {
        background-color: #1DB954 !important;
        color: #000000 !important;
        border: none !important;
        border-radius: 999px !important; /* Spotify pill shape */
        font-weight: 700 !important;
    }
        /* Aumenta a descrição no topo (st.caption) */
    [data-testid="stCaptionContainer"] p {
        font-size: 1.05rem !important;
    }

    /* Aumenta os títulos "Artista" e "Recomendações" */
    [data-testid="stWidgetLabel"] p {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
    }

    /* Aumenta o texto dentro da barra de pesquisa e das opções (Popular / Hidden gems) */
    [data-testid="stSelectbox"] div,
    [data-testid="stRadio"] label p {
        font-size: 1.05rem !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)




def fill(fn, *args, **kwargs):
    """Chama um elemento do Streamlit a ocupar a largura toda (o parâmetro mudou entre versões)."""
    for extra in ({"width": "stretch"},                # versões recentes
                  {"use_container_width": True},       # versões intermédias
                  {"use_column_width": "always"}):     # versões antigas (só imagens)
        try:
            return fn(*args, **extra, **kwargs)
        except Exception:
            continue
    return fn(*args, **kwargs)


# ------------------------------------------------------------------
# DADOS
# ------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)
    df = df.dropna(subset=[COL["name"], "Total Streams"]).drop_duplicates(COL["name"])
    df = df.reset_index(drop=True)
    df["collab_share"] = (df["Collaborative Streams"] / df["Total Streams"]).fillna(0)
    # posição percentual (0 a 1): "parecido" é relativo aos outros artistas
    df["collab_rank"] = df["collab_share"].rank(pct=True)
    if "Debut Decade" not in df.columns and "Debut Year" in df.columns:
        df["Debut Decade"] = df["Debut Year"] // 10 * 10
    return df


def get(row, key):
    """Devolve o valor de uma coluna opcional, ou None se não existir / estiver vazio."""
    col = COL.get(key, key)
    if col in row and pd.notna(row[col]) and str(row[col]).strip():
        return row[col]
    return None


# ------------------------------------------------------------------
# RECOMENDAÇÃO
# ------------------------------------------------------------------
def similarity(df, me):
    """Semelhança (0 a 1) entre cada artista de df e o artista escolhido."""
    decade = (1 - (df["Debut Decade"] - me["Debut Decade"]).abs() / 20).clip(lower=0)
    collab = (1 - (df["collab_rank"] - me["collab_rank"]).abs()) ** 2

    # Só conta o sexo se ambos forem artistas a solo (não grupos)
    is_solo = (df["Artist Type"] == "Solo") & (me["Artist Type"] == "Solo")
    sex_score = np.where(is_solo, (df["Sex"] == me["Sex"]).astype(float), 0.0)

    raw_score = (
        WEIGHTS["genre"]      * (df["Primary Genre"] == me["Primary Genre"])
        + WEIGHTS["language"] * (df["Primary Language"] == me["Primary Language"])
        + WEIGHTS["decade"]   * decade.fillna(0)
        + WEIGHTS["collab"]   * collab.fillna(0)
        + WEIGHTS["type"]     * (df["Artist Type"] == me["Artist Type"])
        + WEIGHTS["sex"]      * sex_score
    )

    # Redistribui os 10% do sexo pelos outros critérios quando há grupos (0.90 -> 1.00)
    active_weight = np.where(is_solo, 1.0, 1.0 - WEIGHTS["sex"])
    return raw_score / active_weight



def recommend(df, name, mode = "popular", n=N_RECS):
    me = df[df[COL["name"]] == name].iloc[0]
    others = df[df[COL["name"]] != name].copy()
    others["similarity"] = similarity(others, me)
    similar = others[others["similarity"] >= 0.85]
    sort = similar.sort_values(by=["similarity", "Total Streams"], ascending=[False, mode == "hidden"])
    return me, sort.head(n)


# ------------------------------------------------------------------
# COMPONENTES
# ------------------------------------------------------------------
def link_buttons(row, key_prefix, vertical = True):
    """Botões para abrir o perfil e a música mais ouvida no Spotify."""
    if vertical:
        b1 = b2 = b3 = st
    else:
        b1, b2, b3 = st.columns(3)
    spotify = get(row, "spotify")
    song_url = get(row, "song_url")
    song_preview = get(row, "song_preview")
    if spotify:
        fill(b1.link_button, "🎧 Spotify Profile", spotify)
    else:
        fill(b1.button, "🎧 Spotify Profile", disabled=True, key=f"{key_prefix}_p")
    if song_url:
        fill(b2.link_button, "🎵 Most Streamed Song", song_url)
    else:
        fill(b2.button, "🎵 Most Streamed Song", disabled=True, key=f"{key_prefix}_s")
    if song_preview:
        fill(b3.link_button, "▶️ Most Streamed Song Preview", song_preview)
    else:
        fill(b3.button, "▶️ Most Streamed Song Preview", disabled=True, key=f"{key_prefix}_s")




def artist_panel(me):
    """Painel da esquerda: o artista escolhido."""
    fill(st.image, get(me, "image") or PLACEHOLDER_IMG)
    st.markdown(
    f"<h2 style='margin:0;'>{html.escape(str(me[COL['name']]))}</h2>",
    unsafe_allow_html=True, anchors=False)

    c1, c2 = st.columns(2)
    c1.metric("Total streams", f"{me['Total Streams']:.0f} M")
    c2.metric("Debut Year", f"{me['Debut Year']:.0f}")

    st.markdown(
        f"""
        - **Gender:** {me['Primary Genre']}
        - **Type:** {me['Artist Type']}
        - **Country:** {me['Country of Origin']}
        - **Language:** {me['Primary Language']}
        """
    )

    song = get(me, "song")
    if song:
        streams = get(me, "song_streams")
        extra = f" — {streams:.0f} M streams" if isinstance(streams, (int, float)) else ""
        st.markdown(f"**Most streamed song:** {song}{extra}")

    link_buttons(me, "main", vertical = True)


def rec_card(row, i):
    """Cartão de um artista recomendado (painel da direita)."""
    with st.container(border=True):
        img_col, info_col = st.columns([1, 3], gap="medium")
        fill(img_col.image, get(row, "image") or PLACEHOLDER_IMG)
        with info_col:
            st.markdown(
                f"<h3 style='margin:0;'>{html.escape(str(row[COL['name']]))}</h3>",
                unsafe_allow_html=True, anchors=False)
            st.caption(f"{row['Primary Genre']} · {row['Artist Type']} · {row['Country of Origin']}")
            st.write(f"**Total Streams:** {row['Total Streams']:.0f} M")
            st.write(f"**Similarity** {row['similarity']:.0%}")
            st.write(f"**Debut Year:** {row['Debut Year']:.0f}")
            song = get(row, "song")
            if song:
                st.write(f"**Most streamed song:** {song}")
        # fora de info_col: versões antigas do Streamlit só aceitam um nível de colunas dentro de colunas
        link_buttons(row, f"rec{i}", vertical = False)


# ------------------------------------------------------------------
# PÁGINA
# ------------------------------------------------------------------
df = load_data()

st.title("🎵 Artist Recommender", anchor=False)
st.caption("Choose an artist and find similar ones — populares ou hidden gems.")

with st.expander("ℹ️ How does this recommender work?"):
    st.markdown(
        """
        1. **Pick an artist:** Type or select a name in the search bar on the left.
        2. **Choose a mode:**
           - ⭐ **Popular:** Shows the closest matches ranked by total streams.
           - 💎 **Hidden gems:** Shows similar artists with fewer streams to help you discover new music.
        3. **Listen & explore:** Click the green buttons to open the artist's Spotify profile, play their top song, or listen to a preview.
        
        *Similarity is calculated based on primary genre, language, debut decade, artist type, and collaboration rate.*
        """
    )



top1, top2 = st.columns([3, 2])
with top1:
    # selectbox do Streamlit já permite fazer scroll OU escrever para filtrar a lista
    name = st.selectbox(
        "Artista",
        options=sorted(df[COL["name"]]),
        index=None,
        placeholder="Escreve ou escolhe um artista…",
    )
with top2:
    mode = st.radio(
        "Recomendações",
        options=["popular", "hidden"],
        format_func=lambda m: "⭐ Popular" if m == "popular" else "💎 Hidden gems",
        horizontal=True,
    )

if name is None:
    st.info("👆 Choose one artist.")
    st.stop()

me, recs = recommend(df, name, mode)

st.divider()

# Linha de cabeçalho: deixa a esquerda vazia e coloca o título apenas na direita
_, h_right = st.columns([1, 2], gap="large")
h_right.subheader(
    "💡 You may also like" if mode == "popular" else "💎 Hidden gems for you",
    anchor=False,
)

# Linha do conteúdo: a imagem da esquerda e o 1.º cartão da direita começam juntos
left, right = st.columns([1, 2], gap="large")

with left:
    artist_panel(me)

with right:
    for i, (_, row) in enumerate(recs.iterrows()):
        rec_card(row, i)
