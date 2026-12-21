# Spotify Artist Data Science Project

This project explores the characteristics of the 500 most-streamed artists on Spotify and investigates how artist attributes relate to streaming performance. It combines data cleaning, exploratory data analysis, web scraping, interactive geographical visualisations, and a Streamlit artist recommender.

**Group 16 — PDS 2026/2027**

## Group members
Adriana Carreira (20251323)

Enrique Lourenço (20251333) 

João Gonçalves (20251302)

Mónica Roica (20251311)


## Project question

**What makes a music artist successful?**

The analysis considers characteristics such as primary genre, country of origin, language, artist type, sex, debut year, career length, and streaming activity. The results describe patterns within the selected top 500 artists; they should not be interpreted as causal explanations of musical success.

## Repository structure

```text
PDS-project/
├── app.py
├── requirements.txt
├── .streamlit/
│   └── config.toml
├── Data Wrangling and Analysis.ipynb
├── Web Scraping and Interactive Maps.ipynb
├── Data Science in Action.ipynb
├── artist_streams.csv
├── artist_streams_clean.csv
├── artist_streams_locations.csv
├── artists_streams_info.csv
└── artist_streams.csv
```

### Notebooks

Run the notebooks in the following order:

1. **`Data Wrangling and Analysis.ipynb`**  
   Cleans the original artist dataset, handles duplicate, inconsistent and missing values, adjusts data types, and performs exploratory analysis. It also investigates patterns in genres, countries, languages, career length, collaborations, artist type and sex.

2. **`Web Scraping and Interactive Maps.ipynb`**  
   Contains the web-scraping workflow for retrieving artists' birthplaces and geographical coordinates, prepares the location-enriched dataset, and creates three interactive maps. **The web-scraping code is shown in Markdown cells (as code examples), rather than executable code cells.** It therefore will not run when the notebook is executed. To run it, copy the relevant code into a code cell; otherwise, use the provided prepared dataset.
   - Artists' geographical distribution and streaming performance.
   - Global streaming density by birthplace/origin.
   - Top artists by debut decade.

3. **`Data Science in Action.ipynb`**  
   Adds Spotify-related information, including artist profile links, images and most-streamed songs. It uses information from Kworb and web scraping, then prepares the final dataset used by the recommender application. **The web-scraping code is shown in Markdown cells (as code examples), rather than executable code cells.** It therefore will not run when the notebook is executed. To run it, copy the relevant code into a code cell; otherwise, the provided final dataset can be used directly.

### Main datasets

| File | Description |
|---|---|
| `artist_streams.csv` | Initial artist streaming dataset. |
| `artist_streams_clean.csv` | Cleaned dataset used for the analysis. |
| `artist_streams_locations.csv` | Cleaned dataset enriched with birthplace and geographical coordinates. |
| `artists_streams_info.csv` | Final dataset containing artist information, Spotify links, images and most-streamed songs; used by the app. |

The final dataset contains 500 artists. The stream-count data is a snapshot dated **1 July 2026**, although some artist records may have older update dates.

## Artist Recommender

The project includes an interactive web application built with **Streamlit**. It allows users to select an artist and discover the four artists with the highest similarity scores in the dataset.

The application:
- Displays the selected artist's image, streaming total, debut year and main characteristics.
- Recommends four similar artists.
- Shows each recommendation's similarity score and relevant artist information.
- Provides links to the artist's Spotify profile, most-streamed song and song preview.
- Allows users to customise the importance of the similarity criteria through sliders.

### How similarity is calculated

The default weights are:

| Criterion | Default weight |
|---|---:|
| Primary genre | 40% |
| Primary language | 20% |
| Debut decade | 20% |
| Artist type (solo/group) | 10% |
| Sex (solo artists only) | 10% |

The weights are normalised automatically, so users do not need to make them add up to 100%. For debut decade, artists from the same decade receive the highest score, neighbouring decades receive a partial score, and larger differences receive progressively lower scores. Sex is only considered when both artists are solo artists.

The selected artist is excluded from the recommendations. The four highest-scoring candidates are displayed; when similarity scores are tied, artists with fewer total streams are prioritised to encourage discovery.

**Scope:** recommendations are based on descriptive artist attributes, not audio analysis. The app can only recommend artists included in the 500-artist dataset.

Try the deployed application:  
**https://artist-recommender.streamlit.app/**

## Installation and local execution

### Requirements

- Python
- The packages listed in `requirements.txt`
- A browser to access the Streamlit application

### 1. Clone or download the repository

Open a terminal in the project directory (the directory containing `app.py` and `requirements.txt`).

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

If the `streamlit` command is not recognised, use:

```bash
python -m streamlit run app.py
```

The application should open in your browser at:

```text
http://localhost:8501
```

Keep `artists_streams_info.csv` in the same directory as `app.py`, since the application loads this file directly. Keep the `.streamlit` folder in the project directory to apply the configured theme.

## Running the notebooks

Open the notebooks in Jupyter Notebook, JupyterLab or VS Code and execute them in the order described above. In both **`Web Scraping and Interactive Maps.ipynb`** and **`Data Science in Action.ipynb`**, the web-scraping code is included in Markdown cells as code examples, not in executable code cells. As a result, it is not run when the notebooks are executed. To repeat the data collection, copy the relevant code from the Markdown cells into code cells and run it.

Running the web-scraping code requires an internet connection. The workflow uses Selenium with Chrome, so a compatible Chrome installation and Selenium browser setup may also be required. If you do not need to repeat the scraping, you can use the datasets already included in the project. The recommender application uses the prepared `artists_streams_info.csv` file and does not need to run the scraping process.

## Data sources and tools

The project uses the supplied artist-streaming dataset and supplements it with information retrieved from external sources, including:

- **Kworb** — Spotify artist and song streaming information: https://kworb.net/spotify/artists.html
- **Wikipedia** — birthplace information used in the geographical analysis: https://en.wikipedia.org
- **Spotify** — artist images, profile links and song-related links/previews: https://open.spotify.com/

Technologies and libraries include Python, pandas, NumPy, Plotly, BeautifulSoup, Selenium and Streamlit. The complete package list and pinned versions are provided in `requirements.txt`.

## Limitations

- The dataset contains only the selected 500 most-streamed artists, so the findings cannot explain why other artists are less successful or unsuccessful.
- Streaming counts are a snapshot and some records may need updating.
- Some artists have missing or uncertain birthplace information.
- Artist matching with external sources may require manual checks because artist names are not unique identifiers.
- The recommender uses descriptive attributes and does not compare the actual sound or audio characteristics of songs.
- Observed relationships are associations and should not be interpreted as evidence of causation.

## Possible future improvements

- Refresh streaming data regularly.
- Include audio features, such as tempo and energy, in the recommendation model.

## License

See the [`LICENSE`](LICENSE) file for the project's license information.
