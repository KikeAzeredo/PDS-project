import numpy as np
import pandas as pd
import streamlit as st
import html   # used to escape artist names before they go inside raw HTML

# ------------------------------------------------------------------
# SETTINGS: change the column names here if yours are different
# ------------------------------------------------------------------
DATA_FILE = "artists_streams_info.csv"      # the file the notebook saves at the end of the scraping

# Maps the app's internal keys to the column names in the CSV
COL = {
    "name":         "Artist Name",
    "image":        "Artist Image",       # link to the artist's photo
    "spotify":      "Spotify Profile",    # link to the artist's Spotify profile
    "song":         "Top Song Name",      # title of the most streamed song
    "song_url":     "Top Song",           # link to that song on Spotify
    "song_streams": "Top Song Streams",   # optional: hidden if the column does not exist
    "song_preview": "Top Song Preview",   # link to the song's embed preview (plays without logging in)
}

N_RECS = 4          # how many recommendations to show (3, 4 or 5)

# How much each criterion counts in the similarity score. They must add up to 1,
# so that the similarity stays between 0 and 1.
WEIGHTS = {"genre": 0.40, "language": 0.20, "decade": 0.20, "type": 0.10, "sex": 0.10}

PLACEHOLDER_IMG = "https://placehold.co/300x300?text=No+image"   # shown when an artist has no photo

# Must be the first Streamlit command in the script
st.set_page_config(page_title="Artist Recommender", page_icon="🎵", layout="wide")

# Custom CSS (Streamlit has no built-in option for these tweaks)
st.markdown(
    """
    <style>
    /* Reduce the empty margin at the top of the page */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 1rem !important;
    }

    /* Make the transparent top bar of Streamlit (where "Deploy" lives) smaller */
    [data-testid="stHeader"] {
        background: transparent;
        height: 2rem;
    }

    /* Reduce the big space before and after the divider line (st.divider) */
    hr {
        margin-top: 0.75rem !important;
        margin-bottom: 0.75rem !important;
    }

    /* Spotify green buttons (for both st.link_button and st.button) */
    [data-testid="stLinkButton"] a,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"] {
        background-color: #1DB954 !important;
        color: #000000 !important;
        border: none !important;
        border-radius: 999px !important; /* Spotify pill shape */
        font-weight: 700 !important;
    }

    /* Bigger description at the top (st.caption) */
    [data-testid="stCaptionContainer"] p {
        font-size: 1.05rem !important;
    }

    /* Bigger widget titles ("Artist") */
    [data-testid="stWidgetLabel"] p {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
    }

    /* Bigger text inside the search box */
    [data-testid="stSelectbox"] div,
    [data-testid="stRadio"] label p {
        font-size: 1.05rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def fill(fn, *args, **kwargs):
    """Call a Streamlit element so that it fills the full width of its column.

    The name of that parameter changed across Streamlit versions, so we try
    the newest one first and fall back to the older ones if it is rejected.
    """
    for extra in ({"width": "stretch"},                # recent versions
                  {"use_container_width": True},       # intermediate versions
                  {"use_column_width": "always"}):     # old versions (images only)
        try:
            return fn(*args, **extra, **kwargs)
        except Exception:
            continue
    return fn(*args, **kwargs)


def heading(tag, text):
    """Show `text` as an HTML heading (h2, h3...) with no margin and no anchor link.

    html.escape protects against odd characters in artist names. Only recent
    Streamlit versions accept `anchors=False`; older ones raise a TypeError,
    so in that case we simply show the heading with the anchor.
    """
    body = f"<{tag} style='margin:0;'>{html.escape(str(text))}</{tag}>"
    try:
        st.markdown(body, unsafe_allow_html=True, anchors=False)
    except TypeError:
        st.markdown(body, unsafe_allow_html=True)


# ------------------------------------------------------------------
# DATA
# ------------------------------------------------------------------
@st.cache_data   # reads and cleans the CSV once, instead of on every click
def load_data():
    df = pd.read_csv(DATA_FILE)
    # Drop rows without a name or streams, and keep one row per artist
    df = df.dropna(subset=[COL["name"], "Total Streams"]).drop_duplicates(COL["name"])
    df = df.reset_index(drop=True)
    # If the CSV has no decade column, derive it from the debut year (1994 -> 1990)
    if "Debut Decade" not in df.columns and "Debut Year" in df.columns:
        df["Debut Decade"] = df["Debut Year"] // 10 * 10
    return df


def get(row, key):
    """Return the value of an optional column, or None if it is missing or empty."""
    col = COL.get(key, key)     # translate the internal key into the real column name
    if col in row and pd.notna(row[col]) and str(row[col]).strip():
        return row[col]
    return None


# ------------------------------------------------------------------
# RECOMMENDATION
# ------------------------------------------------------------------
def similarity(df, me):
    """Similarity (0 to 1) between every artist in df and the chosen artist `me`."""
    # Same decade = 1, neighbouring decade = 0.5, 20+ years apart = 0
    decade = (1 - (df["Debut Decade"] - me["Debut Decade"]).abs() / 20).clip(lower=0)

    # Sex only counts when both artists are solo (a group has no sex)
    is_solo = (df["Artist Type"] == "Solo") & (me["Artist Type"] == "Solo")
    sex_score = np.where(is_solo, (df["Sex"] == me["Sex"]).astype(float), 0.0)

    # Weighted sum: each criterion gives 1 (match) or 0 (no match), times its weight
    raw_score = (
        WEIGHTS["genre"]      * (df["Primary Genre"] == me["Primary Genre"])
        + WEIGHTS["language"] * (df["Primary Language"] == me["Primary Language"])
        + WEIGHTS["decade"]   * decade
        + WEIGHTS["type"]     * (df["Artist Type"] == me["Artist Type"])
        + WEIGHTS["sex"]      * sex_score
    )

    # When sex does not apply (groups), spread its 10% over the other criteria
    # by dividing by the weight that is actually active (0.90 -> back to a 0-1 scale)
    active_weight = np.where(is_solo, 1.0, 1.0 - WEIGHTS["sex"])
    return raw_score / active_weight


def recommend(df, name, n=N_RECS):
    """Return the chosen artist and its n most similar artists."""
    me = df[df[COL["name"]] == name].iloc[0]                 # the chosen artist (one row)
    others = df[df[COL["name"]] != name].copy()              # everyone else
    others["similarity"] = similarity(others, me)
    # Most similar first; ties are broken by total streams (most streamed first)
    sort = others.sort_values(by=["similarity", "Total Streams"], ascending=[False, False])
    return me, sort.head(n)


# ------------------------------------------------------------------
# COMPONENTS
# ------------------------------------------------------------------
def link_buttons(row, key_prefix, vertical=True):
    """Buttons to open the artist's profile, their top song and its preview on Spotify.

    vertical=True stacks the buttons (left panel); vertical=False puts them side by
    side (recommendation cards). key_prefix keeps the disabled buttons' keys unique.
    """
    if vertical:
        b1 = b2 = b3 = st                    # all three go straight into the page, one under the other
    else:
        b1, b2, b3 = st.columns(3)           # three columns, one button in each
    spotify = get(row, "spotify")
    song_url = get(row, "song_url")
    song_preview = get(row, "song_preview")
    # If a link is missing, show a disabled button instead of hiding it (keeps the layout stable)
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
        fill(b3.button, "▶️ Most Streamed Song Preview", disabled=True, key=f"{key_prefix}_prev")


def artist_panel(me):
    """Left panel: the artist the user chose."""
    fill(st.image, get(me, "image") or PLACEHOLDER_IMG)
    heading("h2", me[COL["name"]])      # artist name as a title, without the default margin

    c1, c2 = st.columns(2)
    c1.metric("Total streams", f"{me['Total Streams']:.0f} M")   # values are in millions
    c2.metric("Debut Year", f"{me['Debut Year']:.0f}")

    st.markdown(
        f"""
        - **Genre:** {me['Primary Genre']}
        - **Type:** {me['Artist Type']}
        - **Country:** {me['Country of Origin']}
        - **Language:** {me['Primary Language']}
        """
    )

    song = get(me, "song")
    if song:
        streams = get(me, "song_streams")    # optional column
        extra = f" — {streams:.0f} M streams" if isinstance(streams, (int, float)) else ""
        st.markdown(f"**Most streamed song:** {song}{extra}")

    link_buttons(me, "main", vertical=True)


def rec_card(row, i):
    """Card for one recommended artist (right panel)."""
    with st.container(border=True):
        img_col, info_col = st.columns([1, 3], gap="medium")    # photo on the left, details on the right
        fill(img_col.image, get(row, "image") or PLACEHOLDER_IMG)
        with info_col:
            heading("h3", row[COL["name"]])     # smaller title for the recommended artist
            st.caption(f"{row['Primary Genre']} · {row['Artist Type']} · {row['Country of Origin']}")
            st.write(f"**Total Streams:** {row['Total Streams']:.0f} M")
            st.write(f"**Debut Year:** {row['Debut Year']:.0f}")
            st.write(f"**Similarity:** {row['similarity']:.0%}")
            song = get(row, "song")
            if song:
                st.write(f"**Most streamed song:** {song}")
        # Outside info_col on purpose: older Streamlit versions only allow one level of columns inside columns
        link_buttons(row, f"rec{i}", vertical=False)


# ------------------------------------------------------------------
# PAGE
# ------------------------------------------------------------------
df = load_data()

st.title("🎵 Artist Recommender", anchor=False)
st.caption("Choose an artist and find similar ones.")

# Collapsible help box explaining how the app works
with st.expander("ℹ️ How does this recommender work?"):
    st.markdown(
        """
        1. **Pick an artist:** Type or select an artist's name in the search bar below.
        2. **View similar artists:** The app finds the closest matches based on musical and career attributes, breaking ties by total streams.
        3. **Listen & explore:** Click the green buttons to open the artist's Spotify profile, play their most streamed song, or listen to a quick preview.

        *Similarity is calculated using primary genre, primary language, debut decade, artist type, and sex. Because the dataset covers the top 500 artists, recommendations are limited to artists within that list.*

        *Full access to an artist's Spotify profile and complete tracks requires a Spotify account, though you can listen to a preview of their most streamed song without logging in.*

        *⚠️ Be careful when playing the preview of a song, as the volume may be loud*
        """
    )

# Search box: the user can scroll the list or type to filter it
name = st.selectbox(
    "Artist",
    options=sorted(df[COL["name"]]),
    index=None,                                   # nothing selected at the start
    placeholder="Write or select an artist...",
)

# Nothing chosen yet: show a hint and stop the script here
if name is None:
    st.info("👆 Choose an artist to get started.")
    st.stop()

me, recs = recommend(df, name)

st.divider()

# Header row: left column stays empty so the title lines up with the cards on the right
_, h_right = st.columns([1, 2], gap="large")
h_right.subheader("💡 You may also like", anchor=False)

# Content row: the chosen artist on the left (narrow), the recommendations on the right (wide)
left, right = st.columns([1, 2], gap="large")

with left:
    artist_panel(me)

with right:
    for i, (_, row) in enumerate(recs.iterrows()):
        rec_card(row, i)
