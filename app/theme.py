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

/* Header. The white bar is the full window. The padding pulls the logos
   and the nav back onto the same column as the rest of the page.
   Streamlit's block is only the centred column, and a plain width does
   not escape it. */
.st-key-app_header {{
  position: relative !important;
  left: 0 !important;
  width: 100vw !important;
  max-width: none !important;
  margin-left: calc(50% - 50vw) !important;
  margin-right: calc(50% - 50vw) !important;
  padding: 8px calc(50vw - 50%) 6px !important;
  box-sizing: border-box !important;
  background: #FFFFFF;
  border-bottom: 1px solid #E6E3DD;
  margin-bottom: 1.1rem;
}}
.hd-brand {{
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: nowrap;
  min-width: 0;
}}
.hd-logo {{
  height: 36px;
  width: auto;
  max-height: 36px;
  object-fit: contain;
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
  min-width: 0;
}}
@media (min-width: 900px) {{
  .hd-title {{ white-space: nowrap; }}
  .st-key-app_header [data-testid="stHorizontalBlock"] {{
    flex-wrap: nowrap !important;
    align-items: center !important;
  }}
  .st-key-app_header [data-testid="stColumn"]:first-child {{
    flex: 1 1 auto !important;
    width: auto !important;
    min-width: 0 !important;
  }}
  .st-key-app_header [data-testid="stColumn"]:last-child {{
    flex: 0 0 auto !important;
    width: auto !important;
  }}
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
.st-key-nav_review button,
.st-key-nav_review [data-testid="stMarkdownContainer"],
.st-key-nav_review p {{
  white-space: nowrap !important;
  display: inline-flex !important;
  align-items: center !important;
  gap: 6px !important;
  width: auto !important;
  overflow: visible !important;
}}
.st-key-nav_review .stMarkdownBadge {{
  position: static !important;
  display: inline-flex !important;
  align-items: center !important;
  background: #0F766E !important;
  color: #FFFFFF !important;
  border-radius: 999px !important;
  font-size: 11px !important;
  font-weight: 600 !important;
  line-height: 1 !important;
  padding: 3px 6px !important;
  margin: 0 !important;
  flex: 0 0 auto !important;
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
  line-height: 1.2;
  letter-spacing: 0;
  margin: 0 0 0.75rem;
  padding: 0.42rem 0.95rem 0.48rem;
  border-radius: 999px;
  color: #FFFFFF;
  overflow: visible;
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
/* Square corners and a grey outline, so priority does not look like
   the round amber Warning level pill. */
.fl-priority-row {{ margin: 0.6rem 0 0.75rem; }}
.fl-priority {{
  display: inline-block;
  border-radius: 6px;
  padding: 0.3rem 0.7rem;
  border: 1px solid #8C959F;
  background: #FFFFFF;
  color: #1F2328;
  font-size: 0.9rem;
  font-weight: 600;
  white-space: nowrap;
}}
/* Red, to stand apart from the amber pattern tiles under it. */
.fl-fraud {{
  background: #FEF3F2;
  color: #912018;
  border: 1px solid #FDA29B;
  border-left: 5px solid #B42318;
  border-radius: 10px;
  padding: 0.75rem 0.95rem;
  margin: 0.25rem 0 0.9rem;
  font-weight: 600;
  line-height: 1.45;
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
  .hd-brand {{ flex-wrap: wrap; }}
  .hd-title {{ white-space: normal; }}
  .st-key-app_header [data-testid="stColumn"] {{
    width: 100% !important;
    flex: 1 1 100% !important;
    min-width: 0 !important;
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

/* Live flow. One row, a line through the circles, then a compact strip. */
.fl-flow-live {{
  background: #FFFFFF;
  border: 1px solid #E6E3DD;
  border-radius: 14px;
  padding: 14px 12px 12px;
  margin: 0 0 14px;
}}
.fl-decided-label {{
  font-family: {_DISPLAY};
  font-size: 13px;
  font-weight: 600;
  color: #5F6670;
  margin: 0 0 8px;
}}
.fl-flow-row {{
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 6px;
  position: relative;
}}
.fl-flow-row::before {{
  content: "";
  position: absolute;
  left: 8%;
  right: 8%;
  top: 13px;
  height: 2px;
  background: #E6E3DD;
}}
.fl-flow-stage {{
  flex: 1 1 0;
  min-width: 0;
  text-align: center;
  position: relative;
  z-index: 1;
}}
.fl-node {{
  width: 26px;
  height: 26px;
  border-radius: 999px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: #E6E3DD;
  color: #FFFFFF;
  font-size: 14px;
  line-height: 1;
}}
.fl-flow-stage.is-done .fl-node {{
  background: #0F766E;
}}
.fl-flow-stage.is-current .fl-node {{
  background: #FFFFFF;
  box-shadow: 0 0 0 2px #0F766E;
  animation: fl-pulse 1.4s ease-out infinite;
}}
.fl-flow-stage.is-skip .fl-node {{
  background: #F7F6F3;
  box-shadow: inset 0 0 0 1px #E6E3DD;
}}
.fl-flow-name {{
  display: block;
  margin-top: 6px;
  font-size: 12px;
  font-weight: 600;
  color: #1F2328;
  line-height: 1.25;
}}
.fl-flow-stage.is-wait .fl-flow-name,
.fl-flow-stage.is-skip .fl-flow-name,
.fl-flow-detail {{
  color: #5F6670;
  font-weight: 500;
}}
.fl-flow-detail {{
  display: block;
  margin-top: 2px;
  font-size: 11px;
  line-height: 1.3;
  min-height: 1.3em;
}}
.is-strip .fl-node {{ width: 18px; height: 18px; font-size: 11px; }}
.is-strip .fl-flow-row::before {{ top: 9px; }}
.is-strip .fl-flow-name {{ font-size: 11px; }}
@keyframes fl-pulse {{
  0% {{ box-shadow: 0 0 0 2px #0F766E, 0 0 0 2px rgba(15, 118, 110, 0.35); }}
  70% {{ box-shadow: 0 0 0 2px #0F766E, 0 0 0 10px rgba(15, 118, 110, 0); }}
  100% {{ box-shadow: 0 0 0 2px #0F766E, 0 0 0 2px rgba(15, 118, 110, 0); }}
}}

.fl-pattern {{ margin-top: 0.8rem; }}
.fl-pattern-title {{ margin-bottom: 0.45rem; }}
.fl-tiles {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
}}
.fl-tile {{
  background: #FFFFFF;
  border: 1px solid #E6E3DD;
  border-radius: 14px;
  padding: 10px 12px;
  min-width: 0;
}}
.fl-tile-level {{ background: #FFF7ED; border-color: #F5D0A8; }}
.fl-tile-k {{
  margin: 0 0 6px;
  font-size: 12px;
  font-weight: 600;
  color: #5F6670;
  text-transform: none;
}}
.fl-tile-body {{ margin: 0.2rem 0 0; font-size: 14px; color: #1F2328; line-height: 1.4; }}
.fl-sign-quote {{ margin: 0.25rem 0 0; color: #5F6670; font-size: 13px; }}
.fl-meter {{ display: flex; gap: 4px; margin-top: 8px; }}
.fl-meter-step {{
  flex: 1 1 0;
  height: 6px;
  border-radius: 999px;
  background: #F5D0A8;
}}
.fl-meter-step.is-on {{ background: #B54708; }}
.fl-family-links {{ margin: 0.35rem 0 0; padding-left: 1.1rem; font-size: 13px; }}

.hiw-title {{
  font-family: {_DISPLAY};
  font-size: 32px;
  font-weight: 600;
  margin: 0.2rem 0 0.4rem;
  color: #1F2328;
}}
.hiw-intro {{ color: #5F6670; font-size: 16px; max-width: 720px; }}
.hiw-pipe {{
  display: flex;
  align-items: stretch;
  gap: 8px;
  margin: 1rem 0 1.2rem;
}}
.hiw-card, .hiw-panel, .hiw-stat {{
  background: #FFFFFF;
  border: 1px solid #E6E3DD;
  border-radius: 14px;
  padding: 12px 14px;
}}
.hiw-card {{ flex: 1 1 0; min-width: 0; }}
.hiw-card h3, .hiw-panel h3 {{
  font-family: {_DISPLAY};
  font-size: 18px;
  margin: 0 0 0.35rem;
  color: #1F2328;
}}
.hiw-card p, .hiw-panel p, .hiw-stat p {{ margin: 0.2rem 0; color: #1F2328; font-size: 14px; }}
.hiw-arrow {{
  align-self: center;
  color: #0F766E;
  font-size: 20px;
  flex: 0 0 auto;
}}
.hiw-panels, .hiw-stats {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin: 0 0 12px;
}}
.hiw-figure {{
  font-family: {_DISPLAY};
  font-size: 28px;
  font-weight: 600;
  color: #0F766E;
  margin: 0 0 0.2rem !important;
}}
.hiw-line {{ color: #5F6670; font-size: 14px; margin: 0.2rem 0 1rem; }}

.rq-card {{ margin-bottom: 8px; }}
.rq-top {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
.rq-verdict {{
  color: #FFFFFF;
  border-radius: 999px;
  padding: 2px 8px;
  font-size: 12px;
  font-weight: 600;
}}
.rq-priority {{
  border: 1px solid #E6E3DD;
  border-radius: 999px;
  padding: 2px 8px;
  font-size: 12px;
  color: #1F2328;
  background: #F7F6F3;
}}
.rq-age {{ color: #5F6670; font-size: 12px; margin-left: auto; }}
.rq-claim {{ margin: 6px 0 0; font-size: 14px; color: #1F2328; line-height: 1.35; }}
.st-key-review_queue {{ max-height: 72vh; overflow: auto; }}

.st-key-examples div[data-testid="stButton"] > button {{
  background: #FFFFFF !important;
  border: 1px solid #E6E3DD !important;
  border-radius: 14px !important;
  color: #1F2328 !important;
  font-weight: 600 !important;
  box-shadow: none !important;
  min-height: 64px !important;
}}
.st-key-examples button p {{ color: #1F2328 !important; }}

@media (max-width: 720px) {{
  /* Brand on one row, nav on the next. A shared row put the title
     through the tabs at 400px. The review pill stays inside its tab. */
  .st-key-app_header [data-testid="stHorizontalBlock"] {{
    flex-wrap: wrap !important;
  }}
  .st-key-app_header [data-testid="stColumn"],
  .st-key-app_header [data-testid="stHorizontalBlock"]:has(.st-key-nav_check) [data-testid="stColumn"] {{
    width: 100% !important;
    flex: 1 1 100% !important;
    min-width: 0 !important;
  }}
  .st-key-nav_row [data-testid="stHorizontalBlock"] {{
    justify-content: space-between !important;
    row-gap: 4px !important;
  }}
  .st-key-nav_row [data-testid="stElementContainer"] {{
    width: auto !important;
    flex: 0 1 auto !important;
    min-width: 0 !important;
  }}
  .fl-tiles, .hiw-panels, .hiw-stats, .hiw-pipe {{
    grid-template-columns: 1fr;
    flex-direction: column;
  }}
  .hiw-arrow {{ transform: rotate(90deg); }}
  .fl-flow-name {{ font-size: 10px; }}
  .fl-claim {{ font-size: 22px; }}
}}
"""


def example_selected_css(key: str) -> str:
    """Teal border for the example chip whose text is still in the box.

    The grey rule on every chip uses !important. This selector has to
    name that chip and the button, or the grey border stays.
    """
    return (
        ".st-key-examples .st-key-"
        + key
        + " div[data-testid='stButton'] > button "
        + "{ border: 2px solid #0F766E !important; }"
    )


def inject() -> None:
    """Paint the theme. Called after set_page_config and before any widget.

    Streamlit drops a <style> block that is not marked unsafe, so the
    theme has to go through the HTML path. The CSS itself is ours; it
    contains no claim text.
    """
    import streamlit as st

    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
