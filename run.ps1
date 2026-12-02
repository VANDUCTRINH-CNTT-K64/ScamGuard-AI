# Chạy ScamGuard AI và tắt lời nhắc email/telemetry của Streamlit.
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"
python -m streamlit run app.py
