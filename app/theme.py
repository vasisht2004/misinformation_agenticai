"""Visual theme for the checker.

Light paper, white cards, one teal accent. The verdict, the gate, and
the stored card are not decided here. This file only paints.

Space Grotesk is the heading face. Inter is the text face. If the font
request is blocked, the stack falls back to a plain sans serif. Navy is
not used: the field is warm grey and the cards are white.
"""

from __future__ import annotations

# Loaded once, on the first paint. A later rerun does not need another
# download; the fallback stack is what shows if the request is blocked.
_FONTS = (
    "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600"
    "&family=Space+Grotesk:wght@500;600;700&display=swap"
)

_DISPLAY = '"Space Grotesk", "Inter", system-ui, sans-serif'
_BODY = '"Inter", system-ui, sans-serif'

CSS = f"""
@import url('{_FONTS}');

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"],
.stApp, [data-testid="stMain"] {{
  background: #F7F6F3 !important;
  color: #1F2328;
  font-family: {_BODY};
}}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stDeployButton"],
.stDeployButton, header [data-testid="stToolbar"] {{
  display: none !important;
  visibility: hidden !important;
  height: 0 !important;
}}
header[data-testid="stHeader"] {{
  display: none !important;
}}
[data-testid="stSidebar"] {{
  display: none !important;
}}
.block-container {{
  max-width: 1100px;
  margin: 0 auto;
  padding-top: 0.6rem;
  padding-bottom: 3rem;
}}
h1, h2, h3, h4, p, li, label, span, div {{
  font-family: {_BODY};
}}
h1, h2, h3, .hd-title, .fl-claim, .card-title {{
  font-family: {_DISPLAY};
}}
a {{ color: #0F766E; }}

/* Header. A white bar wider than the centred column, with a 1px rule. */
.st-key-app_header {{
  width: 100vw;
  position: relative;
  left: 50%;
  margin-left: -50vw;
  background: #FFFFFF;
  border-bottom: 1px solid #E6E3DD;
  padding: 8px 0 6px;
  margin-bottom: 1.1rem;
}}
.hd-brand {{
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  min-width: 0;
}}
.hd-logo {{
  height: 40px;
  width: auto;
  display: block;
}}
.hd-divider {{
  width: 1px;
  height: 28px;
  background: #E6E3DD;
  flex: 0 0 auto;
}}
.hd-title {{
  font-family: {_DISPLAY};
  font-size: 17px;
  font-weight: 600;
  line-height: 1.25;
  color: #1F2328;
}}
.st-key-nav_check button,
.st-key-nav_history button,
.st-key-nav_review button,
.st-key-nav_how button {{
  width: auto !important;
  min-height: 0 !important;
  height: auto !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: #5F6670 !important;
  font-family: {_BODY} !important;
  font-size: 15px !important;
  font-weight: 500 !important;
  padding: 0.35rem 0.55rem !important;
  border-radius: 8px !important;
}}
.st-key-nav_check button p,
.st-key-nav_history button p,
.st-key-nav_review button p,
.st-key-nav_how button p {{
  margin: 0 !important;
  font-size: 15px !important;
}}
.st-key-nav_check button[data-testid="stBaseButton-primary"],
.st-key-nav_history button[data-testid="stBaseButton-primary"],
.st-key-nav_review button[data-testid="stBaseButton-primary"],
.st-key-nav_how button[data-testid="stBaseButton-primary"] {{
  background: transparent !important;
  color: #0F766E !important;
  font-weight: 600 !important;
}}
.st-key-nav_review .stMarkdownBadge {{
  background: #0F766E !important;
  color: #FFFFFF !important;
  border-radius: 999px !important;
  font-size: 0.72rem !important;
  font-weight: 600 !important;
}}

/* One card. Streamlit's bordered container is the white panel. */
[data-testid="stVerticalBlockBorderWrapper"] {{
  background: #FFFFFF !important;
  border: 1px solid #E6E3DD !important;
  border-radius: 14px !important;
  padding: 8px 8px 4px !important;
}}
[data-testid="stVerticalBlockBorderWrapper"] > div {{
  padding: 16px 16px 12px !important;
}}

.card-title {{
  font-family: {_DISPLAY};
  font-size: 18px;
  font-weight: 600;
  margin: 0 0 0.7rem;
  color: #1F2328;
}}
.site-foot {{
  text-align: center;
  color: #5F6670;
  font-size: 13px;
  margin: 1.4rem 0 0.2rem;
}}

.fl-verdict-row {{
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 1.25rem;
}}
.fl-verdict-main {{ min-width: 0; flex: 1 1 auto; }}
.fl-verdict-word {{
  display: inline-block;
  font-family: {_DISPLAY};
  font-weight: 600;
  font-size: 1.35rem;
  line-height: 1;
  letter-spacing: 0;
  margin: 0 0 0.75rem;
  padding: 0.45rem 0.85rem;
  border-radius: 999px;
  color: #FFFFFF;
}}
.fl-verdict-word.is-context {{
  font-size: 0.95rem;
  border-radius: 12px;
  max-width: 100%;
}}
.fl-claim {{
  font-family: {_DISPLAY};
  font-size: 28px;
  font-weight: 600;
  line-height: 1.25;
  color: #1F2328;
  margin: 0.15rem 0 0.85rem;
}}
.fl-priority {{
  display: inline-block;
  margin: 0.35rem 0.4rem 0 0;
  border-radius: 999px;
  padding: 0.15rem 0.65rem;
  border: 1px solid #E6E3DD;
  background: #F7F6F3;
  color: #1F2328;
  font-size: 0.82rem;
}}
.fl-caveat {{
  color: #E8A33D;
  margin: 0.45rem 0 0;
  font-size: 0.95rem;
}}
.fl-plain-reason {{
  color: #5F6670;
  margin: 0.35rem 0 0;
  font-size: 0.92rem;
}}
.fl-strength {{ text-align: center; flex: 0 0 auto; }}
.fl-strength-label {{
  color: #5F6670;
  font-size: 0.75rem;
  margin-top: 0.15rem;
}}
.fl-band {{
  background: #FFF7ED;
  color: #B54708;
  border: 1px solid #F5D0A8;
  border-radius: 12px;
  padding: 0.7rem 0.9rem;
  font-weight: 600;
  margin: 0 0 0.8rem;
}}
.fl-alert-held {{
  margin: 0.4rem 0;
  color: #1F2328;
  font-weight: 600;
}}

.fl-chip {{
  display: inline-block;
  margin: 0.15rem 0.35rem 0.15rem 0;
  padding: 0.22rem 0.65rem;
  border-radius: 999px;
  border: 1px solid #E6E3DD;
  background: #F7F6F3;
  color: #1F2328;
  font-size: 0.82rem;
}}
.fl-chip.flag, .fl-chip.is-amber, .fl-warn-pill {{
  background: #FFF7ED;
  color: #B54708;
  border: 1px solid #F5D0A8;
  border-radius: 999px;
  display: inline-block;
  padding: 0.18rem 0.65rem;
  font-size: 0.82rem;
  margin: 0.15rem 0.35rem 0.15rem 0;
}}
.fl-warn-chips, .fl-flags {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  align-items: center;
}}
.fl-warn-more {{ margin-top: 0.45rem; }}
.fl-warn-more summary {{ cursor: pointer; color: #5F6670; }}
.fl-warn-foot {{ color: #5F6670; font-size: 0.82rem; margin: 0.45rem 0 0; }}
.fl-muted {{ color: #5F6670; font-size: 0.92rem; }}

.fl-cite {{
  display: inline-block;
  margin: 0 0.12rem;
  padding: 0.02rem 0.38rem;
  border-radius: 999px;
  border: 1px solid #0F766E;
  color: #0F766E !important;
  background: #F0FDFA;
  text-decoration: none !important;
  font-size: 0.82rem;
  font-weight: 600;
}}
.fl-explain {{ font-size: 1.02rem; line-height: 1.55; color: #1F2328; }}

.fl-search-banner, .fl-vision-banner {{
  background: #FFF7ED;
  color: #B54708;
  border: 1px solid #F5D0A8;
  border-radius: 14px;
  padding: 0.7rem 0.9rem;
  margin: 0 0 0.8rem;
}}

.fl-ev {{
  border: none;
  border-bottom: 1px solid #E6E3DD;
  border-radius: 0;
  margin: 0;
  background: transparent;
  padding: 0.85rem 0;
}}
.fl-ev:last-child {{ border-bottom: none; }}
.fl-ev.is-hot,
.fl-ev:target,
#ev-E1:target {{
  scroll-margin-top: 1rem;
}}
.fl-ev-top {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  align-items: center;
}}
.fl-ev-id {{
  color: #0F766E;
  font-weight: 600;
  font-size: 0.9rem;
}}
.fl-host, .fl-host a {{
  color: #1F2328 !important;
  font-weight: 700;
  text-decoration: none;
}}
.fl-tier {{
  border-radius: 999px;
  padding: 0.08rem 0.5rem;
  font-size: 0.75rem;
  font-weight: 600;
  background: #F3F4F6;
  color: #5F6670;
  border: 1px solid #E6E3DD;
}}
.fl-stance {{
  border-radius: 999px;
  padding: 0.08rem 0.5rem;
  font-size: 0.75rem;
  font-weight: 600;
}}
.fl-stance.refutes {{ background: #FEF3F2; color: #B42318; }}
.fl-stance.supports {{ background: #ECFDF3; color: #1E6B3A; }}
.fl-stance.neutral {{ background: #F3F4F6; color: #6B7280; }}
.fl-group-id {{ color: #5F6670; font-size: 0.82rem; }}
.fl-quote {{
  margin: 0.45rem 0 0;
  color: #1F2328;
  line-height: 1.5;
}}
.fl-passage mark {{
  background: #F0FDFA;
  color: #1F2328;
  padding: 0 0.1rem;
}}
.fl-detail-tag {{
  border-radius: 999px;
  border: 1px solid #F5D0A8;
  color: #B54708;
  font-size: 0.75rem;
  padding: 0.05rem 0.45rem;
}}
.fl-src-lean {{
  border: 1px solid #E6E3DD;
  border-radius: 14px;
  padding: 0.75rem 0.9rem;
  margin-top: 0.8rem;
  color: #1F2328;
  background: #FFFFFF;
}}

/* Image timeline. The dot colours stay so a refute and a support
   are still told apart on a photograph. The field around them is light. */
.fl-image {{
  background: #FFFFFF;
  border: 1px solid #E6E3DD;
  border-radius: 14px;
  padding: 0.95rem 1rem 1.1rem;
  margin: 0.8rem 0 0.4rem;
}}
.fl-image-top {{
  display: grid;
  grid-template-columns: 220px minmax(0, 1fr);
  gap: 1rem;
}}
.fl-thumb {{
  width: 220px;
  max-width: 100%;
  height: auto;
  border-radius: 12px;
  border: 1px solid #E6E3DD;
}}
.fl-thumb-missing {{
  width: 220px;
  max-width: 100%;
  height: 148px;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #5F6670;
  border-radius: 12px;
  border: 1px dashed #E6E3DD;
  background: #F7F6F3;
}}
.fl-tl-point.is-supports .fl-tl-dot {{ background: #3FB27F; }}
.fl-tl-point.is-refutes .fl-tl-dot {{ background: #E05A47; }}
.fl-tl-point.is-neutral .fl-tl-dot {{ background: #6B7280; }}
.fl-tl-point.is-first .fl-tl-dot {{
  width: 18px;
  height: 18px;
  background: #E05A47;
}}
.fl-seen, .fl-related, .fl-panel {{
  background: #FFFFFF;
  border: 1px solid #E6E3DD;
  border-radius: 14px;
  padding: 0.8rem 1rem;
  margin: 0.7rem 0;
}}
.fl-eyebrow {{
  color: #5F6670;
  font-size: 0.78rem;
  letter-spacing: 0.04em;
  margin: 0.6rem 0 0.35rem;
}}

div[data-testid="stButton"] > button {{
  border-radius: 999px !important;
}}
button[data-testid="stBaseButton-primary"] {{
  background: #0F766E !important;
  border: 1px solid #0F766E !important;
  color: #FFFFFF !important;
}}
button[data-testid="stBaseButton-secondary"] {{
  background: #FFFFFF !important;
  border: 1px solid #E6E3DD !important;
  color: #1F2328 !important;
}}
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input {{
  background: #FFFFFF !important;
  color: #1F2328 !important;
  border: 1px solid #E6E3DD !important;
  border-radius: 12px !important;
}}
[data-testid="stExpander"] details {{
  background: #FFFFFF !important;
  border: 1px solid #E6E3DD !important;
  border-radius: 14px !important;
}}
[data-testid="stCode"], pre, code {{
  background: #F7F6F3 !important;
  color: #1F2328 !important;
  border-radius: 12px !important;
}}
[data-testid="stPills"] {{
  flex-wrap: wrap;
}}

@media (max-width: 720px) {{
  .fl-verdict-row {{ flex-wrap: wrap; }}
  .fl-claim {{ font-size: 22px; }}
  .fl-image-top {{ grid-template-columns: 1fr; }}
  .hd-title {{ font-size: 15px; }}
  .st-key-app_header [data-testid="stHorizontalBlock"] {{
    flex-wrap: wrap !important;
  }}
  .st-key-app_header [data-testid="stColumn"] {{
    width: 100% !important;
    flex: 1 1 100% !important;
    min-width: 0 !important;
  }}
  .st-key-app_header [data-testid="stHorizontalBlock"]:has(.st-key-nav_check) [data-testid="stColumn"] {{
    width: auto !important;
    flex: 0 1 auto !important;
  }}
  [data-testid="stHorizontalBlock"]:has(.st-key-truth_card) {{
    flex-wrap: wrap !important;
  }}
  [data-testid="stHorizontalBlock"]:has(.st-key-truth_card) [data-testid="stColumn"] {{
    width: 100% !important;
    flex: 1 1 100% !important;
    min-width: 0 !important;
  }}
  [data-testid="stDataFrame"] {{
    overflow-x: auto;
  }}
}}

/* After the generic button rules, so the header links stay links.
   A filled teal button is the Check claim action, not the nav. */
.st-key-app_header button[data-testid="stBaseButton-primary"],
.st-key-app_header button[data-testid="stBaseButton-secondary"] {{
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: #5F6670 !important;
  border-radius: 0 !important;
  padding: 0.15rem 0.45rem !important;
}}
.st-key-app_header button[data-testid="stBaseButton-primary"] {{
  color: #0F766E !important;
  font-weight: 600 !important;
}}
[data-testid="stDataFrame"] {{
  max-width: 100%;
  overflow-x: auto;
}}
"""


def inject() -> None:
    """Paint the theme. Called after set_page_config and before any widget.

    Streamlit drops a <style> block that is not marked unsafe, so the
    theme has to go through the HTML path. The CSS itself is ours; it
    contains no claim text.
    """
    import streamlit as st

    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
