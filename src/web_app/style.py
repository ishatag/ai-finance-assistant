"""The look of the app: one stylesheet and the header banner.

Streamlit draws the widgets; this file only adds polish on top (spacing, cards, a header). It has no
logic, so a styling problem can never break an answer. The colours match the charts (blue #257de0) and
the theme in .streamlit/config.toml.
"""

import html
from pathlib import Path

import streamlit as st

CSS = """
<style>
.block-container { max-width: 1120px; padding-top: 1.6rem; padding-bottom: 4rem; }
footer { visibility: hidden; }

/* ---- header banner ---- */
.fa-hero { background: linear-gradient(120deg, #0f2f57 0%, #1f6fd6 100%); border-radius: 18px;
           padding: 26px 30px 18px 30px; color: #ffffff; margin-bottom: 18px;
           box-shadow: 0 6px 18px rgba(31, 111, 214, 0.18); position: relative; overflow: hidden; }
.fa-hero h1 { color: #ffffff; font-size: 2.1rem; line-height: 1.15; margin: 0 0 6px 0; padding: 0; font-weight: 700; }
.fa-hero p.fa-tag { color: #dbe8fb; font-size: 1.02rem; margin: 0 0 14px 0; }
/* ---- moving doodle in the banner ---- */
.fa-doodle { position: absolute; right: 24px; top: 10px; width: 180px; height: 103px; pointer-events: none; }
.fa-doodle .grow { stroke-dasharray: 340; stroke-dashoffset: 340; animation: fa-draw 5s ease-in-out infinite; }
.fa-doodle .arrow { opacity: 0; animation: fa-arrow 5s ease-in-out infinite; }
.fa-doodle .coin { animation: fa-bob 2.6s ease-in-out infinite; transform-box: fill-box; transform-origin: center; }
.fa-doodle .spark { animation: fa-twinkle 2.2s ease-in-out infinite; transform-box: fill-box; transform-origin: center; }
.fa-doodle .spark.b { animation-delay: 0.8s; }
.fa-doodle .spark.c { animation-delay: 1.5s; }
@keyframes fa-draw { 0% { stroke-dashoffset: 340; } 60%, 90% { stroke-dashoffset: 0; } 100% { stroke-dashoffset: 340; } }
@keyframes fa-arrow { 0%, 58% { opacity: 0; } 66%, 90% { opacity: 1; } 100% { opacity: 0; } }
@keyframes fa-bob { 0%, 100% { transform: translateY(0) rotate(-6deg); } 50% { transform: translateY(-9px) rotate(6deg); } }
@keyframes fa-twinkle { 0%, 100% { opacity: 0.25; transform: scale(0.7); } 50% { opacity: 1; transform: scale(1.15); } }
@media (max-width: 900px) { .fa-doodle { display: none; } }
@media (prefers-reduced-motion: reduce) { .fa-doodle * { animation: none !important; } .fa-doodle .grow { stroke-dashoffset: 0; } .fa-doodle .arrow { opacity: 1; } }
.fa-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
.fa-chip { background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.28); color: #ffffff;
           border-radius: 999px; padding: 3px 12px; font-size: 0.82rem; }
.fa-note { color: #c5d8f4; font-size: 0.8rem; border-top: 1px solid rgba(255,255,255,0.2); padding-top: 10px; margin: 0; }

/* ---- tabs ---- */
button[data-baseweb="tab"] { padding: 10px 18px; }
button[data-baseweb="tab"] p { font-size: 1.05rem; font-weight: 600; }

/* ---- cards ---- */
[data-testid="stMetric"] { background: #f6f9fe; border: 1px solid #dfe8f5; border-radius: 14px; padding: 12px 16px; }
[data-testid="stMetricLabel"] { color: #52627a; }
[data-testid="stMetricValue"] { font-size: 1.6rem; }
[data-testid="stMetricValue"] > div { overflow: visible; text-overflow: clip; white-space: normal; }
[data-testid="stChatMessage"] { background: #ffffff; border: 1px solid #e3eaf5; border-radius: 16px;
                                padding: 14px 18px; box-shadow: 0 1px 3px rgba(20, 40, 80, 0.05); }
[data-testid="stExpander"] { border: 1px solid #dfe8f5; border-radius: 12px; }
[data-testid="stDataFrame"] { border: 1px solid #dfe8f5; border-radius: 12px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 12px; }

/* ---- welcome panel in an empty chat ---- */
.fa-welcome { background: #f6f9fe; border: 1px dashed #b9cdea; border-radius: 16px; padding: 22px 26px; color: #16263a; }
.fa-welcome h3 { margin: 0 0 6px 0; font-size: 1.15rem; padding: 0; }
.fa-welcome ul { margin: 8px 0 0 0; padding-left: 1.2rem; color: #3a4b63; }

/* ---- sidebar ---- */
[data-testid="stSidebar"] { background: #f4f8fe; border-right: 1px solid #e1e9f5; }
[data-testid="stSidebar"] [data-testid="stButton"] { width: 100%; }
[data-testid="stSidebar"] [data-testid="stButton"] button { width: 100%; text-align: left; justify-content: flex-start;
                                                          border-radius: 12px; border: 1px solid #d5e1f2; background: #ffffff; }
[data-testid="stSidebar"] [data-testid="stButton"] button:hover { border-color: #1f6fd6; color: #1f6fd6; }
</style>
"""


@st.cache_data(show_spinner=False)
def article_count() -> int | None:
    """How many articles the knowledge base holds, for the header chip. None if it cannot be counted."""
    try:
        from src.core.config import load_config
        from src.rag.documents import load_articles
        from src.rag.factory import resolve_path

        rag = load_config()["rag"]
        return len(load_articles(resolve_path(rag["articles_dir"]), allowed_categories=rag["categories"],
                                 min_words=rag["min_article_words"]).articles)
    except Exception:  # noqa: BLE001  a decoration must never break the page
        return None


def apply() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


DOODLE = (
    '<svg class="fa-doodle" viewBox="0 0 210 120" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<g fill="none" stroke="#ffffff" stroke-linecap="round" stroke-linejoin="round" stroke-width="3">'
    '<path d="M14 104 H196" opacity="0.35"/><path d="M14 104 V16" opacity="0.35"/>'
    '<path class="grow" d="M20 94 L52 70 L76 82 L110 50 L136 62 L176 24"/>'
    '<path class="arrow" d="M160 22 L177 23 L174 40"/></g>'
    '<g class="coin"><circle cx="46" cy="38" r="15" fill="#ffd166" stroke="#ffffff" stroke-width="2.5"/>'
    '<text x="46" y="44" text-anchor="middle" font-size="18" font-weight="700" fill="#9a6a00" font-family="sans-serif">&#36;</text></g>'
    '<path class="spark" d="M120 18 l3 7 7 3 -7 3 -3 7 -3 -7 -7 -3 7 -3z" fill="#ffffff"/>'
    '<path class="spark b" d="M192 70 l2 5 5 2 -5 2 -2 5 -2 -5 -5 -2 5 -2z" fill="#ffd166"/>'
    '<path class="spark c" d="M84 28 l2 4 4 2 -4 2 -2 4 -2 -4 -4 -2 4 -2z" fill="#dbe8fb"/>'
    "</svg>"
)


def hero(disclaimer: str, article_count: int | None = None) -> None:
    """The banner at the top. The education-not-advice notice lives inside it so it is always visible."""
    chips = ["Education, not advice", "Sources shown", "Live market data", "Numbers computed by code"]
    if article_count:
        chips.insert(1, f"{article_count} reviewed articles")
    chip_html = "".join(f'<span class="fa-chip">{html.escape(c)}</span>' for c in chips)
    st.markdown(
        '<div class="fa-hero">'
        + DOODLE +
        "<h1>AI Finance Assistant</h1>"
        '<p class="fa-tag">Learn investing, taxes, markets and planning, with answers you can check.</p>'
        f'<div class="fa-chips">{chip_html}</div>'
        f'<p class="fa-note">{html.escape(disclaimer)}</p>'
        "</div>",
        unsafe_allow_html=True,
    )


DOODLE_GIF = Path(__file__).parent / "assets" / "finance_doodle.gif"


def welcome() -> None:
    """Empty-chat panel: a short guide on the left, an animated picture on the right (if the file exists)."""
    text = (
        '<div class="fa-welcome"><h3>What would you like to learn today?</h3>'
        "Ask in plain words, or pick an example from the sidebar."
        "<ul><li>Concepts: <i>What is an ETF? How are capital gains taxed?</i></li>"
        "<li>Companies: <i>Who is the CEO of Apple? What is Microsoft's market cap?</i></li>"
        "<li>Your money: <i>I want $50,000 in 10 years and prefer moderate risk. How much should I save per month?</i></li>"
        "<li>Your portfolio: load it in the Portfolio tab, then ask <i>Explain my portfolio</i></li></ul></div>"
    ).replace("$", "&#36;")  # a bare $ can be mistaken for a math formula by the markdown renderer
    if not DOODLE_GIF.exists():
        st.markdown(text, unsafe_allow_html=True)
        return
    left, right = st.columns([3, 2], vertical_alignment="center")
    with left:
        st.markdown(text, unsafe_allow_html=True)
    with right:
        st.image(str(DOODLE_GIF), width="stretch")
