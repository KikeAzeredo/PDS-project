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
    "song_preview": "Top Song Preview",   # link to the song's embed preview (plays without logging in)
}

# Default weights for the similarity score (normalized automatically when customized via sliders)
WEIGHTS = {"genre": 0.40, "language": 0.20, "decade": 0.20, "type": 0.10, "sex": 0.10}

PLACEHOLDER_IMG = "https://placehold.co/300x300?text=No+image"   # shown when an artist has no photo

# Must be the first Streamlit command in the script
st.set_page_config(page_title="Artist Recommender", page_icon="🎵", layout="wide")

 #Custom CSS (Streamlit has no built-in option for these tweaks) 
st.markdown(
    """
    <style>

    /* ------------------------------------------------------------
       1. LAYOUT & FULL-WIDTH VIEWPORT
       ------------------------------------------------------------ */
    /* Force Streamlit's root containers to span the full screen with no side gaps */
    html, body, #root,
    [data-testid="stApp"],
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    section.main {
        width: 100% !important;
        max-width: 100% !important;
        min-height: 100vh !important;      /* always fill at least the full height */
        margin: 0 !important;
        padding: 0 !important;
    }

    /* Full-bleed dark background with layered Spotify-green radial glows */
    [data-testid="stAppViewContainer"] {
        background-color: #050806 !important;
        background-image:
            radial-gradient(circle at 8% 12%, rgba(29, 185, 84, 0.30) 0%, transparent 45%),   /* top-left glow */
            radial-gradient(circle at 92% 18%, rgba(12, 110, 52, 0.34) 0%, transparent 48%),  /* top-right glow */
            radial-gradient(circle at 50% 100%, rgba(20, 140, 68, 0.22) 0%, transparent 55%), /* bottom glow */
            linear-gradient(180deg, #070c09 0%, #050806 60%, #030504 100%) !important;        /* vertical base fade */
        background-attachment: fixed !important;  /* keeps the gradient still while scrolling */
        color: #eef6f1 !important;                /* light off-white default text */
    }

    /* Main content wrapper: responsive side padding that scales with screen width */
    .block-container {
        width: 100% !important;
        max-width: 100% !important;
        padding-left: clamp(1.25rem, 3vw, 3.5rem) !important;   /* min 1.25rem, max 3.5rem */
        padding-right: clamp(1.25rem, 3vw, 3.5rem) !important;
        padding-top: 1.1rem !important;
        padding-bottom: 2rem !important;
    }

    /* Make Streamlit's default top header transparent and slim */
    [data-testid="stHeader"] {
        background: transparent !important;
        height: 1.75rem !important;
    }

    /* Tighten the vertical spacing and tint the horizontal divider (st.divider) */
    hr {
        margin-top: 0.75rem !important;
        margin-bottom: 0.75rem !important;
        border-color: rgba(30, 215, 96, 0.22) !important;
    }


    /* ------------------------------------------------------------
       2. HERO TITLE & BADGE
       ------------------------------------------------------------ */
    /* Flex row that places the title and "Top 500" badge side by side (wraps on small screens) */
    .hero-wrap {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.25rem;
    }
    /* Main app title with responsive font size and green glow */
    .hero-title {
        margin: 0 !important;
        font-size: clamp(2rem, 3.2vw, 2.9rem) !important;
        font-weight: 800 !important;
        letter-spacing: -0.03em !important;
        line-height: 1.05 !important;
        color: #1ed760 !important;
        text-shadow: 0 0 24px rgba(29, 185, 84, 0.35);
    }
    /* Pill badge next to the title ("Top 500") */
    .hero-badge {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #061209;
        background: #1DB954;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;              /* fully rounded pill shape */
    }


    /* ------------------------------------------------------------
       3. STREAMLIT WIDGETS (SELECTBOX, EXPANDER, BUTTONS)
       ------------------------------------------------------------ */
    /* Force dark background & green border on the artist search box and its dropdown list */
    [data-testid="stSelectbox"] > div > div,
    div[data-baseweb="select"] > div,
    div[data-baseweb="popover"] ul {
        background-color: #0d1510 !important;
        color: #eef6f1 !important;
        border-color: rgba(30, 215, 96, 0.28) !important;
    }

    /* Keep the expander's outer wrapper transparent so no square corners show behind it */
    [data-testid="stExpander"] {
        background-color: transparent !important;
    }

    /* Style only the inner rounded box of each expander */
    [data-testid="stExpander"] details {
        background-color: #0d1510 !important;
        color: #eef6f1 !important;
        border-color: rgba(30, 215, 96, 0.28) !important;
        border-radius: 12px !important;
    }

    /* Spotify-green pill buttons (applies to both link_button and disabled st.button) */
    [data-testid="stLinkButton"] a,
    [data-testid="stBaseButton-secondary"] {
        background-color: #1DB954 !important;
        color: #000000 !important;
        border: none !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
    }


    /* ------------------------------------------------------------
       4. ARTIST STATS & METADATA GRIDS (LEFT PANEL)
       ------------------------------------------------------------ */
    /* Two equal-width side-by-side boxes for Total Streams & Debut Year */
    .artist-stats-box {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.65rem;
        margin: 0.75rem 0 0.9rem 0;
    }
    /* Individual stat card (stacks label above value) */
    .artist-stat {
        display: flex;
        flex-direction: column;
        gap: 0.15rem;
        background: rgba(10, 17, 13, 0.92);
        border: 1px solid rgba(30, 215, 96, 0.28);
        border-radius: 14px;
        padding: 0.85rem 1rem;
    }
    /* Small uppercase label inside a stat card */
    .artist-stat-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #9ab3a4 !important;
        font-weight: 600;
    }
    /* Highlighted numeric value inside a stat card (never wraps onto two lines) */
    .artist-stat-value {
        font-size: clamp(1.1rem, 1.5vw, 1.45rem);
        font-weight: 800;
        color: #2ee66f !important;
        white-space: nowrap;
    }

    /* 2x2 grid for the chosen artist's Genre, Type, Country, and Language */
    .meta-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.55rem;
        margin: 0.65rem 0 0.85rem 0;
    }
    /* Individual metadata tile (also reused for "Most streamed song") */
    .meta-tile {
        background: rgba(12, 20, 15, 0.82);
        border: 1px solid rgba(30, 215, 96, 0.18);
        border-radius: 12px;
        padding: 0.6rem 0.75rem;
    }
    /* Small uppercase field name inside a metadata tile */
    .meta-label {
        display: block;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #8fa699 !important;
        font-weight: 600;
    }
    /* Field value inside a metadata tile */
    .meta-value {
        display: block;
        font-size: 0.95rem;
        font-weight: 700;
        color: #eef6f1 !important;
        margin-top: 0.1rem;
    }


    /* ------------------------------------------------------------
       5. RECOMMENDATION CARDS (RIGHT PANEL)
       ------------------------------------------------------------ */
    /* Give bordered containers (st.container(border=True)) a dark gradient and green border */
    [data-testid="stVerticalBlockBorderWrapper"] {
        width: 100% !important;
        background: linear-gradient(155deg, rgba(15, 26, 20, 0.92) 0%, rgba(7, 11, 9, 0.97) 100%) !important;
        border: 1px solid rgba(30, 215, 96, 0.22) !important;
        border-radius: 18px !important;
    }


    /* ------------------------------------------------------------
       6. TYPOGRAPHY TWEAKS
       ------------------------------------------------------------ */
    /* Slightly larger muted text for captions (subtitle & card metadata) */
    [data-testid="stCaptionContainer"] p {
        font-size: 1.05rem !important;
        color: #a8bdb0 !important;
    }

    /* Slightly larger bold label above widgets (e.g., "Artist") */
    [data-testid="stWidgetLabel"] p {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
    }

    /* Match the text size inside the search box to its label */
    [data-testid="stSelectbox"] div {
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
def similarity(df, me, weights):
    """Similarity (0 to 1) between every artist in df and the chosen artist `me`."""
    # Same decade = 1, neighbouring decade = 0.5, 20+ years apart = 0
    decade = (1 - (df["Debut Decade"] - me["Debut Decade"]).abs() / 20).clip(lower=0)

    # Sex only counts when both artists are solo (a group has no sex)
    is_solo = (df["Artist Type"] == "Solo") & (me["Artist Type"] == "Solo")
    sex_score = np.where(is_solo, (df["Sex"] == me["Sex"]).astype(float), 0.0)

    raw_score = (
        weights["genre"]      * (df["Primary Genre"] == me["Primary Genre"])
        + weights["language"] * (df["Primary Language"] == me["Primary Language"])
        + weights["decade"]   * decade
        + weights["type"]     * (df["Artist Type"] == me["Artist Type"])
        + weights["sex"]      * sex_score
    )

    # Divide by the sum of the active weights (handles groups & custom sliders)
    active_weight = np.where(
        is_solo,
        sum(weights.values()),
        sum(v for k, v in weights.items() if k != "sex"),
    )
    return np.where(active_weight == 0, 0.0, raw_score / active_weight)


def recommend(df, name, weights, n=4):
    """Return the chosen artist row and the top `n` most similar artists."""
    me = df[df[COL["name"]] == name].iloc[0]
    candidates = df[df[COL["name"]] != name].copy()
    candidates["similarity"] = similarity(candidates, me, weights)
    # Sort by highest similarity, breaking ties by lowest total streams
    recs = candidates.sort_values(
        by=["similarity", "Total Streams"],
        ascending=[False, True],
    ).head(n)
    return me, recs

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

    st.markdown(
        f"""
        <div class="artist-stats-box">
            <div class="artist-stat">
                <span class="artist-stat-label">Total streams</span>
                <span class="artist-stat-value">{me['Total Streams']:.0f} M</span>
            </div>
            <div class="artist-stat">
                <span class="artist-stat-label">Debut year</span>
                <span class="artist-stat-value">{me['Debut Year']:.0f}</span>
            </div>
        </div>
        <div class="meta-grid">
            <div class="meta-tile">
                <span class="meta-label">Genre</span>
                <span class="meta-value">{html.escape(str(me['Primary Genre']))}</span>
            </div>
            <div class="meta-tile">
                <span class="meta-label">Type</span>
                <span class="meta-value">{html.escape(str(me['Artist Type']))}</span>
            </div>
            <div class="meta-tile">
                <span class="meta-label">Country</span>
                <span class="meta-value">{html.escape(str(me['Country of Origin']))}</span>
            </div>
            <div class="meta-tile">
                <span class="meta-label">Language</span>
                <span class="meta-value">{html.escape(str(me['Primary Language']))}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    song = get(me, "song")
    if song:
        st.markdown(
            f"""
            <div class="meta-tile" style="margin: 0.2rem 0 0.85rem 0;">
                <span class="meta-label">Most streamed song</span>
                <span class="meta-value">{html.escape(str(song))}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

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

st.markdown(
    """
    <div class="hero-wrap">
        <h1 class="hero-title">🎵 Artist Recommender</h1>
        <span class="hero-badge">Top 500</span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("Discover artists with matching genre, language and era.")

# Collapsible help box explaining how the app works
with st.expander("❓ How does this recommender work?"):
    st.markdown(
        """
1. **Pick an artist:** Type or select an artist's name in the search bar below.
2. **View similar artists:** The app finds the closest matches based on musical and career attributes (whose weights you can customize below), breaking ties by favoring artists with fewer total streams.
3. **Listen & explore:** Click the green buttons to open the artist's Spotify profile, play their most streamed song, or listen to a quick preview.

*Similarity is calculated using primary genre, primary language, debut decade, artist type, and sex. Because the dataset covers the top 500 artists, recommendations are limited to artists within that list.*

*Full access to an artist's Spotify profile and complete tracks requires a Spotify account, though you can listen to a preview of their most streamed song without logging in.*

*⚠️ Be careful when playing the preview of a song, as the volume may be loud.*
"""
    )


with st.expander("⚙️ Customize similarity weights"):
    w_genre  = st.slider("Primary genre", 0.0, 1.0, WEIGHTS["genre"], 0.05)
    w_lang   = st.slider("Primary language", 0.0, 1.0, WEIGHTS["language"], 0.05)
    w_decade = st.slider("Debut decade", 0.0, 1.0, WEIGHTS["decade"], 0.05)
    w_type   = st.slider("Artist type (Solo/Group)", 0.0, 1.0, WEIGHTS["type"], 0.05)
    w_sex    = st.slider("Sex (solo artists only)", 0.0, 1.0, WEIGHTS["sex"], 0.05)

weights = {
    "genre": w_genre,
    "language": w_lang,
    "decade": w_decade,
    "type": w_type,
    "sex": w_sex,
}

# Search box: the user can scroll the list or type to filter it
name = st.selectbox(
    "Artist",
    options=sorted(df[COL["name"]]),
    index=None,                                   # nothing selected at the start
    placeholder="Write or select an artist...",
)

# Nothing chosen yet: show a hint and stop the script here
if name is None:
    st.success("👆 Choose an artist to get started.") #used sucess to make the box green
    st.stop()

me, recs = recommend(df, name, weights)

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
