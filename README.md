# Review Insight Engine

Review Insight Engine is a Python project for exploring hotel reviews. The Streamlit dashboard searches Google Travel and lists the hotels it finds. Review collection helpers, English text preprocessing, and sentiment analysis experiments are under active development.

## Run the dashboard

Use Python 3.11 and run these commands from the repository root in PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install streamlit playwright
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe -m streamlit run scr/page/dashboard.py
```

Open the local URL printed by Streamlit. Enter a search such as `hotels in Sydney`, click **Search and Collect**, and select a hotel from the results. The dashboard displays the selected hotel name. The search requires internet access to Google Travel.

The dashboard setup installs its dependencies directly because `requirements.txt` includes `os`, which is part of Python's standard library.

## Explore the review data

The notebook loads `scr/data/raw/sentiment_training_hotel_reviews_dataset.csv` and uses the preprocessing utilities in `scr/utils/preprocessing.py`. To work with it, install the notebook dependencies into the same environment and download the spaCy English model.

```powershell
.\.venv\Scripts\python.exe -m pip install -e . pandas plotly matplotlib spacy pyspellchecker sqlitedict tqdm jupyter
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm
.\.venv\Scripts\python.exe -m jupyter notebook scr/models/engine.ipynb
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `scr/page/dashboard.py` | Streamlit dashboard for hotel search and selection |
| `scr/crawler/run.py` | Playwright helpers for Google Travel hotel and review collection |
| `scr/utils/preprocessing.py` | Text normalization, spell correction, and sentence splitting |
| `scr/config/config.py` | NLP settings and data paths |
| `scr/data/` | Raw review datasets and preprocessing word lists |
| `scr/models/engine.ipynb` | Exploratory review analysis notebook |
| `scr/minio/` | Local MinIO configuration and an example storage client |

## License

[MIT](LICENSE)
