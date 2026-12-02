$ErrorActionPreference = "Stop"
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"
python -m pip install -r requirements.txt
python validate_dataset.py
python train.py
python evaluate.py
python experiments.py
python -m streamlit run app.py
