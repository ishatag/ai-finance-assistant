"""The web app. Start it from the project folder with:

    python -m streamlit run src/web_app/app.py

Streamlit re-runs this whole file from top to bottom every time you click or type. That is why
anything that must survive between clicks (chat history, the portfolio table) lives in
st.session_state, and the screens are small functions that only draw.
"""

import sys
from pathlib import Path

# `streamlit run` puts THIS folder on the import path, not the project root. Add the root so
# `from src...` works no matter how the app is started.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from src.core.guardrails import DISCLAIMER  # noqa: E402
from src.utils.logs import quiet_third_party_logs  # noqa: E402
from src.web_app import chat_tab, glossary_tab, market_tab, portfolio_tab, session, sidebar, style  # noqa: E402


def main() -> None:
    load_dotenv(ROOT / ".env")  # before the sidebar checks which keys are set
    quiet_third_party_logs()
    st.set_page_config(page_title="AI Finance Assistant", page_icon="📈", layout="wide")
    style.apply()
    style.hero(DISCLAIMER, style.article_count())

    sidebar.render()
    assistant = session.get_assistant()  # None if it could not start; the tabs handle that

    chat, portfolio, market, glossary = st.tabs(["Chat", "Portfolio", "Market overview", "Glossary"])
    with chat:
        chat_tab.render(assistant)
    with portfolio:
        portfolio_tab.render(assistant)
    with market:
        market_tab.render()
    with glossary:
        glossary_tab.render()


main()
