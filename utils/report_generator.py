"""
PDF + HTML Executive Briefing Generator
Kenya Economic Pulse — Stephen Muema, Data Scientist

Produces a premium, data-rich executive briefing:
  • KPI cards with embedded sparklines
  • Macro trend overview (GDP / Inflation / Poverty)
  • ML findings + county snapshot
  • Trend-based forecast outlook
  • Key risks & opportunities
  • Numbered policy recommendations with impact estimates
  • Data appendix (recent macro indicators)
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

try:
    from reportlab.lib.pagesizes import A4 as _A4
    from reportlab.lib import colors as _rlcolors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm, mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, KeepTogether, PageBreak,
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
    from reportlab.graphics.shapes import Drawing, Rect, Line, String, Polygon, Circle
    from reportlab.graphics import renderPDF
    A4 = _A4
    REPORTLAB_OK = True
except ImportError:
    _rlcolors = None
    REPORTLAB_OK = False

# ── Stub classes when reportlab is unavailable ───────────────────────
class _Stub:
    def __getattr__(self, _): return self
    def __call__(self, *_, **__): return None
    def __getitem__(self, _): return self

if not REPORTLAB_OK:
    A4 = (595, 842)
    Drawing = Rect = Line = String = Polygon = Circle = _Stub
    TA_CENTER = TA_LEFT = TA_RIGHT = TA_JUSTIFY = 0
    colors = _Stub()

# ── Brand colour palette ──────────────────────────────────────────────
NAVY        = _rlcolors.HexColor("#0D2A4A") if _rlcolors else None
NAVY_DARK   = _rlcolors.HexColor("#071A30") if _rlcolors else None
NAVY_MID    = _rlcolors.HexColor("#123A63") if _rlcolors else None
BLUE        = _rlcolors.HexColor("#2980B9") if _rlcolors else None
BLUE_LIGHT  = _rlcolors.HexColor("#AED6F1") if _rlcolors else None
BLUE_PALE   = _rlcolors.HexColor("#EAF3FB") if _rlcolors else None
TEAL        = _rlcolors.HexColor("#0E6655") if _rlcolors else None
GREEN       = _rlcolors.HexColor("#1E8449") if _rlcolors else None
GREEN_LIGHT = _rlcolors.HexColor("#27AE60") if _rlcolors else None
GREEN_PALE  = _rlcolors.HexColor("#E8F8EF") if _rlcolors else None
RED         = _rlcolors.HexColor("#C0392B") if _rlcolors else None
RED_PALE    = _rlcolors.HexColor("#FDECEA") if _rlcolors else None
ORANGE      = _rlcolors.HexColor("#D35400") if _rlcolors else None
AMBER       = _rlcolors.HexColor("#E67E22") if _rlcolors else None
AMBER_PALE  = _rlcolors.HexColor("#FEF5E7") if _rlcolors else None
GOLD        = _rlcolors.HexColor("#F1C40F") if _rlcolors else None
LIGHT_BG    = _rlcolors.HexColor("#EBF5FB") if _rlcolors else None
ALT_BG      = _rlcolors.HexColor("#D6EAF8") if _rlcolors else None
RULE_COLOR  = _rlcolors.HexColor("#2980B9") if _rlcolors else None
SECTION_BG  = _rlcolors.HexColor("#F8FBFF") if _rlcolors else None
GREY_LIGHT  = _rlcolors.HexColor("#D5D8DC") if _rlcolors else None
GREY_TXT    = _rlcolors.HexColor("#566573") if _rlcolors else None
GREY_MID    = _rlcolors.HexColor("#7F8C8D") if _rlcolors else None
DARK_TEXT   = _rlcolors.HexColor("#1C2833") if _rlcolors else None
WHITE       = _rlcolors.white if _rlcolors else None
OFF_WHITE   = _rlcolors.HexColor("#FAFBFC") if _rlcolors else None
HEADER_BG   = _rlcolors.HexColor("#F0F7FF") if _rlcolors else None


# ══════════════════════════════════════════════════════════════════════
# DATA EXTRACTION HELPERS
# ══════════════════════════════════════════════════════════════════════

def _series(df, col: str, n: int = 12) -> list[float]:
    """Extract a clean numeric series from a DataFrame column (last n points)."""
    try:
        s = df[col].dropna()
        if hasattr(s, "iloc"):
            return [float(x) for x in s.iloc[-n:].tolist()]
        return [float(x) for x in list(s)[-n:]]
    except Exception:
        return []


def _safe_kpis(data: dict) -> dict:
    """Extract KPI values + series with fallbacks."""
    macro = data.get("macro")
    mm    = data.get("mobile_money")
    yu    = data.get("youth_unemp")

    def _last(df, col, default):
        try:
            return float(df[col].dropna().iloc[-1])
        except Exception:
            return default

    gdp_val = _last(macro, "GDP Growth (%)", 4.8) if macro is not None else 4.8
    inf_val = _last(macro, "Inflation Rate (%)", 7.8) if macro is not None else 7.8
    unemp   = _last(macro, "Unemployment Rate (%)", 5.7) if macro is not None else 5.7
    gini    = _last(macro, "Gini Index (Inequality)", 40.8) if macro is not None else 40.8
    pov_val = _last(mm, "Poverty_Rate_National", 33.5) if mm is not None else 33.5
    mpesa_u = _last(mm, "MPesa_Users_M", 41.0) if mm is not None else 41.0
    fin_inc = _last(mm, "Financial_Inclusion_Pct", 85.1) if mm is not None else 85.1
    remit   = _last(mm, "Remittances_B_USD", 4.2) if mm is not None else 4.2
    yu_val  = _last(yu, "Youth_Unemployment_Pct", 15.2) if yu is not None else 15.2

    series = {
        "gdp":     _series(macro, "GDP Growth (%)") if macro is not None else [],
        "inf":     _series(macro, "Inflation Rate (%)") if macro is not None else [],
        "poverty": _series(mm, "Poverty_Rate_National") if mm is not None else [],
        "mpesa":   _series(mm, "MPesa_Users_M") if mm is not None else [],
        "fin_inc": _series(mm, "Financial_Inclusion_Pct") if mm is not None else [],
        "youth":   _series(yu, "Youth_Unemployment_Pct") if yu is not None else [],
        "remit":   _series(mm, "Remittances_B_USD") if mm is not None else [],
    }

    return dict(
        gdp_val=gdp_val, inf_val=inf_val, unemp=unemp, gini=gini,
        pov_val=pov_val, mpesa_u=mpesa_u, fin_inc=fin_inc,
        remit=remit, yu_val=yu_val, series=series,
    )


def _trend(series: list[float], higher_is_better: bool) -> str:
    """Return an arrow + direction word for the last point vs the series mean/start."""
    if len(series) < 2:
        return "→ Stable"
    delta = series[-1] - series[0]
    if abs(delta) < 1e-6:
        return "→ Stable"
    if (delta > 0) == higher_is_better:
        return "↑ Improving" if higher_is_better else "↑ Rising"
    return "↓ Easing" if not higher_is_better else "↓ Falling"


def _forecast(series: list[float], steps: int = 5, clamp=(0.0, 100.0)) -> list[float]:
    """Naive trend-based forecast using average annual change (last up to 5 points)."""
    if len(series) < 2:
        return [series[-1] if series else 0.0] * steps
    window = series[-5:] if len(series) >= 5 else series
    base = window[-1]
    avg_delta = (window[-1] - window[0]) / max(len(window) - 1, 1)
    out = []
    for i in range(1, steps + 1):
        v = base + avg_delta * i
        v = max(clamp[0], min(clamp[1], v))
        out.append(v)
    return out


# ══════════════════════════════════════════════════════════════════════
# PDF: SPARKLINE / MINI-CHART PRIMITIVES
# ══════════════════════════════════════════════════════════════════════

def _sparkline(values, width, height, line_color, area_color=None, dot=True):
    """Build a reportlab Drawing sparkline from a list of values."""
    d = Drawing(width, height)
    if not values or len(values) < 2:
        return d
    vmin, vmax = min(values), max(values)
    rng = (vmax - vmin) or 1.0
    n = len(values)
    pts = []
    for i, v in enumerate(values):
        x = i / (n - 1) * (width - 2) + 1
        y = (v - vmin) / rng * (height - 4) + 2
        pts.append((x, y))
    if area_color is not None:
        # Polygon expects flat coordinates [x1, y1, x2, y2, ...], not [(x1, y1), ...]
        flat_pts = []
        for x, y in pts:
            flat_pts.extend([x, y])
        flat_pts.extend([width - 1, 0, 1, 0])
        d.add(Polygon(flat_pts, fillColor=area_color, strokeColor=None))
    for i in range(len(pts) - 1):
        d.add(Line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1],
                   strokeColor=line_color, strokeWidth=1.3))
    if dot:
        d.add(Circle(pts[-1][0], pts[-1][1], 1.6,
                     fillColor=line_color, strokeColor=None))
    return d


def _bar_mini(values, width, height, color, highlight_color=None):
    """Small bar chart drawing (for yearly comparisons)."""
    d = Drawing(width, height)
    if not values:
        return d
    vmax = max(abs(v) for v in values) or 1.0
    n = len(values)
    bar_w = (width / n) * 0.62
    gap = (width / n)
    for i, v in enumerate(values):
        h = abs(v) / vmax * (height - 2)
        x = i * gap + (gap - bar_w) / 2
        col = color
        if highlight_color is not None and i == len(values) - 1:
            col = highlight_color
        d.add(Rect(x, 0, bar_w, max(h, 0.6),
                   fillColor=col, strokeColor=None))
    return d


# ══════════════════════════════════════════════════════════════════════
# PDF GENERATOR
# ══════════════════════════════════════════════════════════════════════

def generate_executive_summary(data: dict) -> bytes:
    """Generate a polished, data-rich PDF executive briefing."""
    if not REPORTLAB_OK:
        return b""

    kpi      = _safe_kpis(data)
    series   = kpi["series"]
    now_full = datetime.now().strftime("%d %B %Y")

    buf = io.BytesIO()
    PAGE_W, PAGE_H = A4
    LEFT = RIGHT = 1.8 * cm
    TOP = 1.6 * cm
    BOT = 1.7 * cm

    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=LEFT, rightMargin=RIGHT,
        topMargin=TOP, bottomMargin=BOT,
        title="Kenya Economic Pulse — Executive Briefing",
        author="Stephen Muema, Data Scientist",
        subject="Kenya Economic Analysis & Policy Briefing",
    )
    CONTENT_W = PAGE_W - LEFT - RIGHT
    styles = getSampleStyleSheet()

    def _ps(name, **kw):
        # Allow caller to override parent, default to Normal
        parent = kw.pop("parent", styles["Normal"])
        return ParagraphStyle(name, parent=parent, **kw)

    # ── Styles ────────────────────────────────────────────────────────
    title_s   = _ps("Title", fontName="Helvetica-Bold", fontSize=23,
                    textColor=NAVY, leading=26, alignment=TA_LEFT)
    sub_s     = _ps("Sub", fontName="Helvetica", fontSize=11,
                    textColor=BLUE, leading=14, alignment=TA_LEFT)
    meta_s    = _ps("Meta", fontName="Helvetica", fontSize=8.3,
                    textColor=GREY_TXT, leading=12, alignment=TA_LEFT)
    h2_s      = _ps("H2", fontName="Helvetica-Bold", fontSize=11.5,
                    textColor=NAVY, spaceBefore=9, spaceAfter=5)
    h3_s      = _ps("H3", fontName="Helvetica-Bold", fontSize=9.5,
                    textColor=TEAL, spaceBefore=5, spaceAfter=3)
    body_s    = _ps("Body", fontName="Helvetica", fontSize=8.6,
                    textColor=DARK_TEXT, leading=13.2, alignment=TA_JUSTIFY)
    bullet_s  = _ps("Bullet", fontName="Helvetica", fontSize=8.5,
                    textColor=DARK_TEXT, leading=12.6, leftIndent=9,
                    spaceAfter=4, bulletIndent=1)
    small_s   = _ps("Small", fontName="Helvetica", fontSize=7.4,
                    textColor=GREY_TXT, leading=10.5)
    footer_s  = _ps("Footer", fontName="Helvetica", fontSize=7,
                    textColor=GREY_TXT, alignment=TA_CENTER, leading=10)
    kpi_label_s = _ps("KPILbl", fontName="Helvetica-Bold", fontSize=7,
                      textColor=GREY_TXT, alignment=TA_CENTER, leading=9)
    kpi_value_s = _ps("KPIVal", fontName="Helvetica-Bold", fontSize=15.5,
                      textColor=NAVY, alignment=TA_CENTER, leading=18)

    def _scolor(status: str):
        lf = status.lower()
        if any(w in lf for w in ("good", "strong", "excellent", "record",
                                  "improving", "positive", "growing", "low")):
            return GREEN
        if any(w in lf for w in ("critical", "high", "stuck", "warn", "rising")):
            return RED
        if any(w in lf for w in ("easing", "moderate", "stable", "stagnant", "watch")):
            return AMBER
        return GREY_TXT

    def section_header(text: str, num: str = ""):
        label = f'<font color="#2980B9">{num}</font>  {text}' if num else text
        return [
            Paragraph(label, h2_s),
            HRFlowable(width="100%", thickness=0.6, color=BLUE_LIGHT, spaceAfter=6),
        ]

    story = []

    # ══════════════════════════════════════════════════════════════════
    # ① HEADER BAND (navy gradient simulated with layered rects)
    # ══════════════════════════════════════════════════════════════════
    band = Drawing(CONTENT_W, 3.0 * cm)
    # layered gradient bands
    band.add(Rect(0, 0, CONTENT_W, 3.0 * cm, fillColor=NAVY_DARK, strokeColor=None))
    band.add(Rect(0, 0, CONTENT_W * 0.72, 3.0 * cm, fillColor=NAVY, strokeColor=None))
    band.add(Rect(0, 0, CONTENT_W * 0.42, 3.0 * cm, fillColor=NAVY_MID, strokeColor=None))
    # accent line at bottom
    band.add(Rect(0, 0, CONTENT_W, 0.10 * cm, fillColor=GOLD, strokeColor=None))
    # logo squares (top-left)
    sq = 0.42 * cm
    band.add(Rect(0.7 * cm, 2.30 * cm, sq, sq, fillColor=WHITE, strokeColor=None))
    band.add(Rect(0.7 * cm + sq + 0.12 * cm, 2.30 * cm, sq, sq,
                  fillColor=BLUE_LIGHT, strokeColor=None))
    # title
    band.add(String(0.7 * cm, 1.62 * cm, "KENYA ECONOMIC PULSE",
                    fontName="Helvetica-Bold", fontSize=18, fillColor=WHITE))
    band.add(String(0.7 * cm, 1.18 * cm, "Executive Economic Briefing",
                    fontName="Helvetica", fontSize=10.5, fillColor=BLUE_LIGHT))
    band.add(String(0.7 * cm, 0.72 * cm,
                    f"Generated {now_full}   ·   Prepared by Stephen Muema, Data Scientist & ML Engineer",
                    fontName="Helvetica", fontSize=7.4, fillColor=_rlcolors.HexColor("#BFD8EC") if _rlcolors else None))
    # right-aligned badge
    band.add(Rect(CONTENT_W - 4.3 * cm, 2.28 * cm, 3.6 * cm, 0.62 * cm,
                  fillColor=GOLD, strokeColor=None, rx=3, ry=3))
    band.add(String(CONTENT_W - 4.0 * cm, 2.48 * cm, "2023 REVIEW + 2028 OUTLOOK",
                    fontName="Helvetica-Bold", fontSize=7.2, fillColor=NAVY_DARK))
    story.append(band)
    story.append(Spacer(1, 0.45 * cm))

    # ══════════════════════════════════════════════════════════════════
    # ② KPI DASHBOARD (4×2) — each card has value + sparkline + trend + status
    # ══════════════════════════════════════════════════════════════════
    for fl in section_header("Kenya at a Glance", "01"):
        story.append(fl)

    def _kpi_card(label, value, spark_vals, good_dir, status, spark_color):
        items = [
            Paragraph(label, kpi_label_s),
            Paragraph(value, kpi_value_s),
        ]
        spark = _sparkline(spark_vals, CONTENT_W / 4 - 0.9 * cm, 0.62 * cm,
                           spark_color, area_color=BLUE_PALE)
        items.append(spark)
        trend_txt = _trend(spark_vals, good_dir)
        sc = _scolor(status)
        items.append(Paragraph(
            f"<font color='#2980B9'>{trend_txt}</font>",
            _ps(f"tr{label}", parent=small_s, fontSize=7, alignment=TA_CENTER,
                fontName="Helvetica-Oblique", leading=8)))
        items.append(Paragraph(
            f"<b>{status}</b>",
            _ps(f"st{label}", parent=small_s, fontSize=7, alignment=TA_CENTER,
                textColor=sc, leading=8)))
        return items

    kpi_items = [
        ("GDP GROWTH",         f"{kpi['gdp_val']:.1f}%",  series["gdp"],
         True,  "On Track" if kpi["gdp_val"] > 4 else "Watch", GREEN),
        ("INFLATION",          f"{kpi['inf_val']:.1f}%",  series["inf"],
         False, "Elevated" if kpi["inf_val"] > 7 else "Moderate", AMBER),
        ("NATIONAL POVERTY",   f"{kpi['pov_val']:.1f}%",  series["poverty"],
         False, "High", RED),
        ("YOUTH UNEMPLOYMENT", f"{kpi['yu_val']:.1f}%",   series["youth"],
         False, "Critical", RED),
        ("M-PESA USERS",       f"{kpi['mpesa_u']:.0f}M+", series["mpesa"],
         True,  "Excellent", GREEN),
        ("FIN. INCLUSION",     f"{kpi['fin_inc']:.1f}%",  series["fin_inc"],
         True,  "Leading", GREEN),
        ("REMITTANCES",        f"${kpi['remit']:.1f}B",   series["remit"],
         True,  "Record", GREEN),
        ("GINI INDEX",         f"{kpi['gini']:.1f}",      series["poverty"],
         False, "Stagnant", AMBER),
    ]

    CARD_W = CONTENT_W / 4
    kpi_rows = []
    for i in range(0, len(kpi_items), 4):
        row_cells = [_kpi_card(*item) for item in kpi_items[i:i + 4]]
        kpi_rows.append(row_cells)

    kpi_tbl = Table(kpi_rows, colWidths=[CARD_W] * 4,
                    rowHeights=[3.0 * cm] * len(kpi_rows))
    kpi_tbl.setStyle(TableStyle([
        ("GRID",           (0, 0), (-1, -1), 0.4, GREY_LIGHT),
        ("ALIGN",          (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",         (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",     (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",  (0, 0), (-1, -1), 4),
        ("LEFTPADDING",    (0, 0), (-1, -1), 4),
        ("RIGHTPADDING",   (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [OFF_WHITE, HEADER_BG]),
        ("LINEABOVE",      (0, 0), (-1, 0),  2.5, NAVY),
        ("LINEABOVE",      (0, 1), (-1, 1),  2.5, NAVY),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 0.30 * cm))

    # ══════════════════════════════════════════════════════════════════
    # ③ MACRO TREND OVERVIEW — 3 panels
    # ══════════════════════════════════════════════════════════════════
    for fl in section_header("Macro Trend Overview", "02"):
        story.append(fl)

    panel_w = CONTENT_W / 3
    spark_w = panel_w - 0.8 * cm

    def _trend_panel(title, cur, series_vals, color, lower_better, unit="%"):
        updir = _trend(series_vals, not lower_better)
        return [
            Paragraph(f"<b>{title}</b>",
                      _ps(f"tp{title}", parent=small_s, fontSize=8,
                          textColor=NAVY, leading=10)),
            Paragraph(f"<font size=15><b>{cur:.1f}{unit}</b></font>",
                      _ps(f"tv{title}", parent=small_s, fontSize=15,
                          textColor=color, leading=17)),
            _sparkline(series_vals, spark_w, 1.15 * cm, color,
                       area_color=BLUE_PALE),
            Paragraph(f"<font color='#7F8C8D'>{updir} over 12 yrs</font>",
                      _ps(f"td{title}", parent=small_s, fontSize=7,
                          textColor=GREY_TXT, leading=9)),
        ]

    trend_row = Table(
        [[_trend_panel("GDP Growth", kpi["gdp_val"], series["gdp"], GREEN, False),
          _trend_panel("Inflation", kpi["inf_val"], series["inf"], AMBER, True),
          _trend_panel("Poverty Rate", kpi["pov_val"], series["poverty"], RED, True)]],
        colWidths=[panel_w] * 3,
    )
    trend_row.setStyle(TableStyle([
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("BOX",           (0, 0), (0, 0), 0.4, GREY_LIGHT),
        ("BOX",           (1, 0), (1, 0), 0.4, GREY_LIGHT),
        ("BOX",           (2, 0), (2, 0), 0.4, GREY_LIGHT),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(trend_row)
    story.append(Spacer(1, 0.30 * cm))

    # ══════════════════════════════════════════════════════════════════
    # ④ EXECUTIVE NARRATIVE
    # ══════════════════════════════════════════════════════════════════
    for fl in section_header("Executive Summary", "03"):
        story.append(fl)

    narrative = (
        f"Kenya enters the 2024–2028 window at an inflection point. GDP growth held near "
        f"<b>{kpi['gdp_val']:.1f}%</b> while inflation eased toward the CBK's 5%±2.5pp band. "
        f"Yet the gains remain unevenly distributed: national poverty stands at "
        f"<b>{kpi['pov_val']:.1f}%</b> and youth unemployment at <b>{kpi['yu_val']:.1f}%</b>, "
        f"roughly 4.5× the ILO global average. The single most powerful structural lever is "
        f"<b>digital financial inclusion</b> — financial access rose from 26.4% to "
        f"<b>{kpi['fin_inc']:.1f}%</b> in 16 years, and our ML models attribute "
        f"<b>90.4% of poverty variance</b> to mobile-money indicators. Meanwhile diaspora "
        f"remittances (<b>${kpi['remit']:.1f}B</b>) now rival exports as a forex engine. "
        f"This briefing translates the evidence into six prioritised, quantified policy actions."
    )
    story.append(Paragraph(narrative, body_s))
    story.append(Spacer(1, 0.30 * cm))

    # ══════════════════════════════════════════════════════════════════
    # ⑤ ML FINDINGS + COUNTY SNAPSHOT
    # ══════════════════════════════════════════════════════════════════
    for fl in section_header("Machine Learning Findings", "04"):
        story.append(fl)

    findings = [
        "<b>Mobile money is the #1 poverty lever</b> — M-Pesa explains <b>90.4%</b> "
        "of national poverty variance (R²=0.904, Gradient Boosting).",
        f"<b>Financial inclusion 26.4% → {kpi['fin_inc']:.1f}%</b> (2006–2023); Kenya leads Sub-Saharan Africa.",
        f"<b>Youth unemployment ({kpi['yu_val']:.1f}%)</b> is 4.5× the ILO global average — TVET is the fastest fix.",
        "<b>NE Kenya in crisis</b> — Wajir 82%, Turkana 79%, Mandera 76% poverty; emergency transfers required.",
        "<b>~47% lack reliable electricity</b> — off-grid solar is the fastest route to 100% by 2030.",
        f"<b>Remittances (${kpi['remit']:.1f}B)</b> now exceed tea + tourism combined as a forex earner.",
    ]

    county_df = data.get("county")
    if county_df is not None:
        top3 = county_df.nlargest(3, "Poverty_Rate")[["County", "Poverty_Rate"]].values.tolist()
        bot3 = county_df.nsmallest(3, "Poverty_Rate")[["County", "Poverty_Rate"]].values.tolist()
        c_rows = (
            [["County", "Pov. %", "Status"]] +
            [[r[0], f"{r[1]:.1f}", "Most Deprived"] for r in top3] +
            [["·", "·", "·"]] +
            [[r[0], f"{r[1]:.1f}", "Best"] for r in bot3]
        )
    else:
        c_rows = [["County", "Pov. %", "Status"], ["N/A", "N/A", "N/A"]]

    cty_tbl = Table(c_rows, colWidths=[2.9 * cm, 1.6 * cm, 2.9 * cm])
    cty_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0),  NAVY),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 0), (-1, -1), 7.4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT_BG, ALT_BG]),
        ("GRID",          (0, 0), (-1, -1), 0.3, GREY_LIGHT),
        ("TOPPADDING",    (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 5),
        ("TEXTCOLOR",     (0, 1), (0, 3),   RED),
        ("TEXTCOLOR",     (0, 5), (0, 7),   GREEN),
        ("FONTNAME",      (0, 1), (0, 3),   "Helvetica-Bold"),
        ("FONTNAME",      (0, 5), (0, 7),   "Helvetica-Bold"),
    ]))

    find_block = [Paragraph(f, bullet_s, bulletText="•") for f in findings]
    cty_block = [
        Paragraph("County Poverty Snapshot", h3_s),
        Spacer(1, 0.08 * cm),
        cty_tbl,
    ]
    two_col = Table([[find_block, cty_block]],
                    colWidths=[CONTENT_W * 0.56, CONTENT_W * 0.44])
    two_col.setStyle(TableStyle([
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING",   (0, 0), (0, 0),   0),
        ("RIGHTPADDING",  (0, 0), (0, 0),   12),
        ("LEFTPADDING",   (1, 0), (1, 0),   6),
        ("TOPPADDING",    (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(two_col)
    story.append(Spacer(1, 0.30 * cm))

    # ══════════════════════════════════════════════════════════════════
    # ⑥ FORECAST OUTLOOK (2028, trend-based)
    # ══════════════════════════════════════════════════════════════════
    for fl in section_header("Forecast Outlook — 2028 (Trend-Based)", "05"):
        story.append(fl)

    f_gdp = _forecast(series["gdp"], 5, clamp=(-2, 12))[-1] if series["gdp"] else kpi["gdp_val"]
    f_inf = _forecast(series["inf"], 5, clamp=(0, 20))[-1] if series["inf"] else kpi["inf_val"]
    f_pov = _forecast(series["poverty"], 5, clamp=(10, 60))[-1] if series["poverty"] else kpi["pov_val"]
    f_mpesa = _forecast(series["mpesa"], 5, clamp=(0, 80))[-1] if series["mpesa"] else kpi["mpesa_u"]

    def _dir_icon(cur, fut, good_up):
        up = fut > cur
        good = (up == good_up)
        return "▲" if up else "▼", ("#1E8449" if good else "#C0392B")

    fc_rows = [["Indicator", "2023", "2028 (proj.)", "Direction"]]
    fc_specs = [
        ("GDP Growth (%)",        kpi["gdp_val"], f_gdp, True,  "%"),
        ("Inflation (%)",         kpi["inf_val"], f_inf, False, "%"),
        ("Poverty Rate (%)",      kpi["pov_val"], f_pov, False, "%"),
        ("M-Pesa Users (M)",      kpi["mpesa_u"], f_mpesa, True, "M"),
    ]
    dir_cells = []
    for name, cur, fut, good_up, unit in fc_specs:
        arrow, _c = _dir_icon(cur, fut, good_up)
        fc_rows.append([name, f"{cur:.1f}{unit}", f"{fut:.1f}{unit}", arrow])
        dir_cells.append(_c)

    fc_tbl = Table(fc_rows, colWidths=[CONTENT_W * 0.42, CONTENT_W * 0.18,
                                       CONTENT_W * 0.22, CONTENT_W * 0.18])
    fc_style = [
        ("BACKGROUND",    (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR",     (0, 0), (-1, 0), WHITE),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 7.8),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [OFF_WHITE, HEADER_BG]),
        ("GRID",          (0, 0), (-1, -1), 0.3, GREY_LIGHT),
        ("ALIGN",         (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (0, -1), 6),
    ]
    for i, c in enumerate(dir_cells, start=1):
        fc_style.append(("TEXTCOLOR", (3, i), (3, i), _rlcolors.HexColor(c)))
        fc_style.append(("FONTNAME", (3, i), (3, i), "Helvetica-Bold"))
    fc_tbl.setStyle(TableStyle(fc_style))
    story.append(fc_tbl)
    story.append(Paragraph(
        "<i>Projections use a 5-point linear-trend extrapolation; they are directional "
        "guidance, not econometric forecasts.</i>", small_s))
    story.append(Spacer(1, 0.30 * cm))

    # ══════════════════════════════════════════════════════════════════
    # ⑦ RISKS & OPPORTUNITIES (two columns)
    # ══════════════════════════════════════════════════════════════════
    for fl in section_header("Key Risks & Opportunities", "06"):
        story.append(fl)

    risks = [
        "<b>Climate shocks</b> — drought threatens ~21% agriculture-GDP share.",
        "<b>Debt distress</b> — public debt near 70% of GDP limits fiscal space.",
        "<b>Youth bulge</b> — ~1M new labour-market entrants yearly.",
        "<b>Election-cycle volatility</b> — policy uncertainty around 2027.",
    ]
    opps = [
        "<b>Digital economy</b> — ICT services the fastest-growing job category.",
        "<b>Green energy</b> — geothermal surplus supports industrialisation.",
        f"<b>Diaspora finance</b> — ${kpi['remit']:.1f}B inflow, formalise via bonds.",
        "<b>AfCFTA trade</b> — regional integration unlocks manufacturing scale.",
    ]

    risk_block = [Paragraph("⚠  Risks", h3_s)] + \
                 [Paragraph(r, _ps(f"rk{i}", parent=bullet_s, textColor=RED,
                                   fontSize=8.3, leading=12)) for i, r in enumerate(risks)]
    opp_block = [Paragraph("✦  Opportunities", h3_s)] + \
                [Paragraph(o, _ps(f"op{i}", parent=bullet_s, textColor=GREEN,
                                  fontSize=8.3, leading=12)) for i, o in enumerate(opps)]

    ro_tbl = Table([[risk_block, opp_block]],
                   colWidths=[CONTENT_W * 0.5, CONTENT_W * 0.5])
    ro_tbl.setStyle(TableStyle([
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND",    (0, 0), (0, 0), RED_PALE),
        ("BACKGROUND",    (1, 0), (1, 0), GREEN_PALE),
        ("BOX",           (0, 0), (0, 0), 0.4, GREY_LIGHT),
        ("BOX",           (1, 0), (1, 0), 0.4, GREY_LIGHT),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(ro_tbl)
    story.append(Spacer(1, 0.30 * cm))

    # ══════════════════════════════════════════════════════════════════
    # ⑧ POLICY RECOMMENDATIONS
    # ══════════════════════════════════════════════════════════════════
    for fl in section_header("Prioritised Policy Recommendations", "07"):
        story.append(fl)

    recs = [
        ("Expand Mobile Financial Services",
         "Roll out M-Pesa agents to NE counties (penetration <40%). Each +10pp lifts "
         "inclusion and cuts poverty ~2pp.", "Impact: −2pp poverty"),
        ("Scale TVET & Digital Skills",
         "Redirect 1% of GDP to vocational training — projected to cut youth "
         "unemployment 4–6pp by 2028.", "Impact: −4 to −6pp youth unemp."),
        ("Accelerate Rural Electrification",
         "Deploy off-grid solar to close the 25pp gap to 100% electrification by 2030.", "Impact: +25pp access"),
        ("Attract ICT & Green-Energy FDI",
         "Target FDI of 1.5% of GDP (from 0.5%) via tax incentives for ICT parks in lagging counties.", "Impact: +1pp GDP"),
        ("Progressive Fiscal Redistribution",
         "Reform income tax, extend VAT exemptions on basics, expand cash transfers to lower Gini.", "Impact: −2pp Gini"),
        ("Formalise Diaspora Remittances",
         f"Cut transfer fees from ~8% to <3% on ${kpi['remit']:.1f}B; diaspora bonds could unlock $1B+.", "Impact: +$1B finance"),
    ]

    ICON_W = 0.75 * cm
    BODY_W = CONTENT_W - ICON_W
    tag_colors = [NAVY, BLUE, TEAL, GREEN, AMBER, RED]
    rec_rows = []
    for i, (title, body, impact) in enumerate(recs):
        tag_cell = Paragraph(
            f"<b>{i+1}</b>",
            _ps(f"rn{i}", fontName="Helvetica-Bold", fontSize=9,
                textColor=WHITE, alignment=TA_CENTER))
        body_cell = [
            Paragraph(f"<b>{title}</b>",
                      _ps(f"rt{i}", fontName="Helvetica-Bold", fontSize=8.6,
                          textColor=NAVY, spaceAfter=1, leading=11)),
            Paragraph(body,
                      _ps(f"rb{i}", fontName="Helvetica", fontSize=8.3,
                          textColor=DARK_TEXT, leading=12)),
            Paragraph(f"<font color='#1E8449'><b>{impact}</b></font>",
                      _ps(f"ri{i}", fontName="Helvetica", fontSize=7.4,
                          textColor=GREEN, leading=9, spaceBefore=1)),
        ]
        rec_rows.append([tag_cell, body_cell])

    rec_tbl = Table(rec_rows, colWidths=[ICON_W, BODY_W])
    rec_style = [
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (0, -1),  4),
        ("RIGHTPADDING",  (0, 0), (0, -1),  4),
        ("LEFTPADDING",   (1, 0), (1, -1),  8),
        ("RIGHTPADDING",  (1, 0), (1, -1),  4),
        ("ALIGN",         (0, 0), (0, -1),  "CENTER"),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [SECTION_BG, OFF_WHITE]),
        ("GRID",          (0, 0), (-1, -1), 0.3, GREY_LIGHT),
    ]
    for i in range(len(recs)):
        rec_style.append(("BACKGROUND", (0, i), (0, i), tag_colors[i % len(tag_colors)]))
    rec_tbl.setStyle(TableStyle(rec_style))
    story.append(rec_tbl)
    story.append(Spacer(1, 0.30 * cm))

    # ══════════════════════════════════════════════════════════════════
    # ⑨ DATA APPENDIX
    # ══════════════════════════════════════════════════════════════════
    macro_df = data.get("macro")
    if macro_df is not None and "Year" in macro_df.columns:
        for fl in section_header("Appendix — Recent Macro Indicators", "08"):
            story.append(fl)

        cols_map = [
            ("Year", "Year"),
            ("GDP Growth (%)", "GDP %"),
            ("Inflation Rate (%)", "Inflation %"),
            ("Unemployment Rate (%)", "Unemp %"),
            ("Access to Electricity (%)", "Elec %"),
        ]
        avail = [(c, lbl) for c, lbl in cols_map if c in macro_df.columns]
        try:
            recent = macro_df.sort_values("Year").tail(6)
            app_rows = [[lbl for _, lbl in avail]]
            for _, row in recent.iterrows():
                r = []
                for col, _ in avail:
                    v = row.get(col, None)
                    if col == "Year":
                        r.append(str(int(v)) if v is not None else "—")
                    else:
                        r.append(f"{float(v):.1f}" if v is not None and v == v else "—")
                app_rows.append(r)

            app_tbl = Table(app_rows, colWidths=[CONTENT_W / len(avail)] * len(avail))
            app_tbl.setStyle(TableStyle([
                ("BACKGROUND",    (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR",     (0, 0), (-1, 0), WHITE),
                ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE",      (0, 0), (-1, -1), 7.6),
                ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [OFF_WHITE, HEADER_BG]),
                ("GRID",          (0, 0), (-1, -1), 0.3, GREY_LIGHT),
                ("TOPPADDING",    (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]))
            story.append(app_tbl)
        except Exception:
            pass

    # ══════════════════════════════════════════════════════════════════
    # ⑩ FOOTER STRIP
    # ══════════════════════════════════════════════════════════════════
    story.append(Spacer(1, 0.35 * cm))
    story.append(HRFlowable(width="100%", thickness=1.4, color=NAVY, spaceAfter=2))
    story.append(HRFlowable(width="100%", thickness=0.5, color=RULE_COLOR, spaceAfter=6))
    story.append(Paragraph(
        "<b>Kenya Economic Pulse</b>  ·  Stephen Muema, Data Scientist & ML Engineer  ·  "
        "vercel-portfolio-delta.vercel.app  ·  musyokas753@gmail.com",
        footer_s))
    story.append(Spacer(1, 0.08 * cm))
    story.append(Paragraph(
        "Data: World Bank Open API · KNBS 2019 Census · CBK Annual Reports · "
        "ILO Labour Statistics · FinAccess 2021 · KIHBS 2021",
        footer_s))

    # ── Page footer with page numbers ────────────────────────────────
    def _draw_footer(canvas, _doc):
        canvas.saveState()
        canvas.setStrokeColor(GREY_LIGHT)
        canvas.setLineWidth(0.3)
        canvas.line(LEFT, 1.25 * cm, PAGE_W - RIGHT, 1.25 * cm)
        canvas.setFont("Helvetica", 6.8)
        canvas.setFillColor(GREY_TXT)
        canvas.drawString(LEFT, 0.85 * cm,
                          "Kenya Economic Pulse · Executive Economic Briefing")
        canvas.drawRightString(PAGE_W - RIGHT, 0.85 * cm,
                               f"Page {_doc.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return buf.getvalue()


# ══════════════════════════════════════════════════════════════════════
# HTML GENERATOR — modern, interactive, dark/light toggle
# ══════════════════════════════════════════════════════════════════════

def _svg_spark(values, color, width=140, height=36, fill=True):
    """Build an inline SVG sparkline string."""
    if not values or len(values) < 2:
        return ""
    vmin, vmax = min(values), max(values)
    rng = (vmax - vmin) or 1.0
    n = len(values)
    pts = []
    for i, v in enumerate(values):
        x = i / (n - 1) * (width - 4) + 2
        y = height - 2 - (v - vmin) / rng * (height - 6)
        pts.append((x, y))
    line_d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
    area_d = line_d + f" L {width - 2} {height} L 2 {height} Z"
    last_x, last_y = pts[-1]
    fill_path = (f"<path d='{area_d}' fill='{color}' fill-opacity='0.12' stroke='none'/>"
                 if fill else "")
    return (
        f"<svg width='{width}' height='{height}' viewBox='0 0 {width} {height}' "
        f"preserveAspectRatio='none' style='display:block;margin:.35rem auto 0'>"
        f"{fill_path}"
        f"<path d='{line_d}' fill='none' stroke='{color}' stroke-width='2' "
        f"stroke-linecap='round' stroke-linejoin='round'/>"
        f"<circle cx='{last_x:.1f}' cy='{last_y:.1f}' r='2.6' fill='{color}'/>"
        f"</svg>"
    )


def generate_html_summary(data: dict) -> str:
    """Polished, interactive HTML executive briefing with dark/light toggle."""
    kpi = _safe_kpis(data)
    series = kpi["series"]
    now = datetime.now().strftime("%d %B %Y")

    def badge(text, kind):
        return f"<span class='badge {kind}'>{text}</span>"

    def _badge_kind(good):
        return "good" if good else "bad"

    # KPI cards
    kpi_cfg = [
        ("GDP Growth",         f"{kpi['gdp_val']:.1f}%",  series["gdp"],
         _badge_kind(kpi["gdp_val"] > 4),
         "On Track" if kpi["gdp_val"] > 4 else "Watch", "#27AE60"),
        ("Inflation",          f"{kpi['inf_val']:.1f}%",  series["inf"],
         _badge_kind(kpi["inf_val"] <= 7),
         "Moderate" if kpi["inf_val"] <= 7 else "Elevated", "#F39C12"),
        ("National Poverty",   f"{kpi['pov_val']:.1f}%",  series["poverty"],
         "bad", "High", "#E74C3C"),
        ("Youth Unemployment", f"{kpi['yu_val']:.1f}%",   series["youth"],
         "bad", "Critical", "#C0392B"),
        ("M-Pesa Users",       f"{kpi['mpesa_u']:.0f}M+", series["mpesa"],
         "good", "Excellent", "#27AE60"),
        ("Fin. Inclusion",     f"{kpi['fin_inc']:.1f}%",  series["fin_inc"],
         "good", "Leading", "#1E8449"),
        ("Remittances",        f"${kpi['remit']:.1f}B",   series["remit"],
         "good", "Record", "#2E86C1"),
        ("Gini Index",         f"{kpi['gini']:.1f}",      series["poverty"],
         "warn", "Stagnant", "#E67E22"),
    ]
    cards_html = ""
    for label, value, vals, kind, status, color in kpi_cfg:
        cards_html += f"""
        <div class='kpi'>
          <div class='kpi-label'>{label}</div>
          <div class='kpi-value' style='color:{color}'>{value}</div>
          {_svg_spark(vals, color)}
          <div class='kpi-status'>{badge(status, kind)}</div>
        </div>"""

    # Forecast rows
    f_gdp = _forecast(series["gdp"], 5, clamp=(-2, 12))[-1] if series["gdp"] else kpi["gdp_val"]
    f_inf = _forecast(series["inf"], 5, clamp=(0, 20))[-1] if series["inf"] else kpi["inf_val"]
    f_pov = _forecast(series["poverty"], 5, clamp=(10, 60))[-1] if series["poverty"] else kpi["pov_val"]
    f_mpesa = _forecast(series["mpesa"], 5, clamp=(0, 80))[-1] if series["mpesa"] else kpi["mpesa_u"]

    def _dir(cur, fut, good_up):
        up = fut > cur
        good = (up == good_up)
        arrow = "▲" if up else "▼"
        cls = "good" if good else "bad"
        return f"<span class='{cls}'>{arrow} {(fut-cur):+.1f}</span>"

    fc_rows = (
        f"<tr><td>GDP Growth</td><td>{kpi['gdp_val']:.1f}%</td><td>{f_gdp:.1f}%</td>"
        f"<td>{_dir(kpi['gdp_val'], f_gdp, True)}</td></tr>"
        f"<tr><td>Inflation</td><td>{kpi['inf_val']:.1f}%</td><td>{f_inf:.1f}%</td>"
        f"<td>{_dir(kpi['inf_val'], f_inf, False)}</td></tr>"
        f"<tr><td>Poverty Rate</td><td>{kpi['pov_val']:.1f}%</td><td>{f_pov:.1f}%</td>"
        f"<td>{_dir(kpi['pov_val'], f_pov, False)}</td></tr>"
        f"<tr><td>M-Pesa Users</td><td>{kpi['mpesa_u']:.0f}M</td><td>{f_mpesa:.0f}M</td>"
        f"<td>{_dir(kpi['mpesa_u'], f_mpesa, True)}</td></tr>"
    )

    # Recommendations
    recs_list = [
        ("Expand Mobile Financial Services",
         "Roll out M-Pesa agents to NE counties (penetration <40%). Each +10pp cuts poverty ~2pp.",
         "−2pp poverty"),
        ("Scale TVET & Digital Skills",
         "Redirect 1% GDP to vocational training — projected to cut youth unemployment 4–6pp by 2028.",
         "−4 to −6pp youth unemp."),
        ("Accelerate Rural Electrification",
         "Deploy off-grid solar to close the 25pp gap to 100% electrification by 2030.",
         "+25pp access"),
        ("Attract ICT & Green-Energy FDI",
         "Target FDI of 1.5% of GDP (from 0.5%) with tax incentives for ICT parks in lagging counties.",
         "+1pp GDP"),
        ("Progressive Fiscal Redistribution",
         "Reform income tax, extend VAT exemptions on basics, expand cash transfers to lower Gini.",
         "−2pp Gini"),
        ("Formalise Diaspora Remittances",
         f"Cut transfer fees from ~8% to <3% on ${kpi['remit']:.1f}B; diaspora bonds unlock $1B+.",
         "+$1B finance"),
    ]
    recs_html = "".join(
        f"<div class='rec'><div class='rec-num'>{i+1}</div>"
        f"<div class='rec-body'><b>{t}</b><p>{b}</p>"
        f"<span class='rec-impact'>Impact: {imp}</span></div></div>"
        for i, (t, b, imp) in enumerate(recs_list)
    )

    # Risks / opportunities
    risks = [
        "Climate shocks — drought threatens ~21% agriculture-GDP share.",
        "Debt distress — public debt near 70% of GDP limits fiscal space.",
        "Youth bulge — ~1M new labour-market entrants yearly.",
        "Election-cycle volatility — policy uncertainty around 2027.",
    ]
    opps = [
        "Digital economy — ICT services the fastest-growing job category.",
        "Green energy — geothermal surplus supports industrialisation.",
        f"Diaspora finance — ${kpi['remit']:.1f}B inflow, formalise via bonds.",
        "AfCFTA trade — regional integration unlocks manufacturing scale.",
    ]
    risks_html = "".join(f"<li>{r}</li>" for r in risks)
    opps_html = "".join(f"<li>{o}</li>" for o in opps)

    # County snapshot
    county_df = data.get("county")
    if county_df is not None:
        top3 = county_df.nlargest(3, "Poverty_Rate")[["County", "Poverty_Rate"]].values.tolist()
        bot3 = county_df.nsmallest(3, "Poverty_Rate")[["County", "Poverty_Rate"]].values.tolist()
        c_rows_html = "".join(
            f"<tr><td class='bad'>{r[0]}</td><td>{r[1]:.1f}%</td>"
            f"<td>Most Deprived</td></tr>" for r in top3)
        c_rows_html += "<tr class='divider'><td colspan='3'>—</td></tr>"
        c_rows_html += "".join(
            f"<tr><td class='good'>{r[0]}</td><td>{r[1]:.1f}%</td>"
            f"<td>Best Performing</td></tr>" for r in bot3)
    else:
        c_rows_html = "<tr><td colspan='3'>Data unavailable</td></tr>"

    # Data appendix
    appendix_html = ""
    macro_df = data.get("macro")
    if macro_df is not None and "Year" in macro_df.columns:
        try:
            cols = [("Year", "Year"), ("GDP Growth (%)", "GDP %"),
                    ("Inflation Rate (%)", "Inflation %"),
                    ("Unemployment Rate (%)", "Unemp %"),
                    ("Access to Electricity (%)", "Elec %")]
            avail = [(c, l) for c, l in cols if c in macro_df.columns]
            recent = macro_df.sort_values("Year").tail(6)
            head = "".join(f"<th>{l}</th>" for _, l in avail)
            body = ""
            for _, row in recent.iterrows():
                tds = ""
                for col, _ in avail:
                    v = row.get(col, None)
                    if col == "Year":
                        tds += f"<td>{int(v)}</td>" if v is not None else "<td>—</td>"
                    else:
                        tds += f"<td>{float(v):.1f}</td>" if v is not None and v == v else "<td>—</td>"
                body += f"<tr>{tds}</tr>"
            appendix_html = f"""
    <section class='section'>
      <h2 class='sec-title'><span class='sec-num'>08</span> Appendix — Recent Macro Indicators</h2>
      <table class='data-table'>
        <thead><tr>{head}</tr></thead>
        <tbody>{body}</tbody>
      </table>
    </section>"""
        except Exception:
            appendix_html = ""

    return f"""<!DOCTYPE html>
<html lang='en'>
<head>
<meta charset='UTF-8'>
<meta name='viewport' content='width=device-width,initial-scale=1.0'>
<title>Kenya Economic Pulse — Executive Briefing</title>
<style>
  :root{{
    --bg:#eef2f7; --page:#ffffff; --text:#1C2833; --muted:#566573;
    --navy:#0D2A4A; --blue:#2980B9; --blue-light:#AED6F1; --blue-pale:#EAF3FB;
    --green:#1E8449; --green-pale:#E8F8EF; --red:#C0392B; --red-pale:#FDECEA;
    --amber:#E67E22; --amber-pale:#FEF5E7; --border:#D5D8DC; --gold:#F1C40F;
    --card:#FAFBFC;
  }}
  [data-theme='dark']{{
    --bg:#0E1117; --page:#151B24; --text:#ECF0F1; --muted:#9BA7B5;
    --navy:#58A6D8; --blue:#58A6D8; --blue-light:#2B3D52; --blue-pale:#1C2833;
    --green:#4CC77F; --green-pale:#12301F; --red:#EF7B6F; --red-pale:#2E1512;
    --amber:#F0A94A; --amber-pale:#2E2410; --border:#2C3E50; --gold:#F1C40F;
    --card:#1C2833;
  }}
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{
    font-family:'Inter','Segoe UI',system-ui,Arial,sans-serif;
    background:var(--bg);color:var(--text);padding:1.5rem 1rem;
    transition:background .3s,color .3s;
  }}
  .page{{max-width:960px;margin:0 auto;background:var(--page);border-radius:14px;
         box-shadow:0 10px 40px rgba(0,0,0,.12);overflow:hidden}}

  /* ── HEADER ── */
  .header{{position:relative;padding:2rem 2.3rem 1.6rem;
    background:linear-gradient(135deg,#071A30 0%,#0D2A4A 45%,#123A63 100%);
    color:#fff}}
  .header::after{{content:'';position:absolute;left:0;right:0;bottom:0;height:4px;
    background:linear-gradient(90deg,var(--gold),var(--blue))}}
  .header-top{{display:flex;align-items:center;justify-content:space-between;gap:1rem}}
  .brand{{display:flex;align-items:center;gap:.8rem}}
  .logo-wrap{{display:flex;gap:5px}}
  .logo-sq{{width:15px;height:15px;border-radius:2px}}
  .logo-sq.white{{background:#fff}}
  .logo-sq.blue{{background:#AED6F1}}
  .header h1{{font-size:1.7rem;font-weight:800;letter-spacing:-.4px;line-height:1.05}}
  .header .subtitle{{font-size:.98rem;color:#AED6F1;margin-top:.15rem}}
  .header .meta{{font-size:.78rem;color:#BFD8EC;margin-top:.5rem}}
  .badge-year{{background:var(--gold);color:#071A30;font-weight:800;font-size:.7rem;
    padding:.35rem .7rem;border-radius:20px;white-space:nowrap;letter-spacing:.04em}}
  .theme-toggle{{position:absolute;top:1.2rem;right:1.3rem;background:rgba(255,255,255,.14);
    border:none;color:#fff;cursor:pointer;border-radius:50%;width:38px;height:38px;
    font-size:1.1rem;transition:background .2s}}
  .theme-toggle:hover{{background:rgba(255,255,255,.28)}}

  /* ── CONTENT ── */
  .content{{padding:1.6rem 2.3rem}}
  .section{{margin-bottom:1.7rem}}
  .sec-title{{display:flex;align-items:center;gap:.6rem;font-size:1rem;font-weight:800;
    color:var(--navy);padding-bottom:.5rem;border-bottom:2px solid var(--blue-light);
    margin-bottom:1rem}}
  .sec-num{{background:var(--navy);color:#fff;font-size:.68rem;font-weight:800;
    border-radius:6px;padding:.2rem .45rem}}
  .narrative{{font-size:.9rem;line-height:1.75;color:var(--text);text-align:justify}}
  .narrative b{{color:var(--navy)}}

  /* ── KPI GRID ── */
  .kpi-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:.7rem}}
  .kpi{{background:var(--card);border:1px solid var(--border);border-top:3px solid var(--navy);
    border-radius:10px;padding:.85rem .6rem;text-align:center;transition:transform .15s,box-shadow .15s}}
  .kpi:hover{{transform:translateY(-2px);box-shadow:0 6px 18px rgba(0,0,0,.1)}}
  .kpi-label{{font-size:.68rem;color:var(--muted);font-weight:600;text-transform:uppercase;
    letter-spacing:.03em;margin-bottom:.25rem}}
  .kpi-value{{font-size:1.45rem;font-weight:800;line-height:1.1}}
  .kpi-status{{margin-top:.4rem}}

  .badge{{display:inline-block;padding:2px 9px;border-radius:20px;font-size:.68rem;font-weight:700}}
  .badge.good{{background:var(--green-pale);color:var(--green)}}
  .badge.bad{{background:var(--red-pale);color:var(--red)}}
  .badge.warn{{background:var(--amber-pale);color:var(--amber)}}
  .good{{color:var(--green);font-weight:700}}
  .bad{{color:var(--red);font-weight:700}}

  /* ── TWO COLUMN ── */
  .two-col{{display:grid;grid-template-columns:1.15fr .85fr;gap:1.4rem}}
  .findings ul{{padding-left:1.1rem}}
  .findings li{{font-size:.85rem;line-height:1.6;margin-bottom:.5rem}}
  .findings b{{color:var(--navy)}}

  /* ── TABLES ── */
  .data-table,.cty-table{{width:100%;border-collapse:collapse;font-size:.78rem}}
  .data-table th,.cty-table th{{background:var(--navy);color:#fff;padding:7px 10px;
    text-align:left;font-weight:700;font-size:.74rem}}
  .data-table td,.cty-table td{{padding:6px 10px;border:1px solid var(--border)}}
  .data-table tbody tr:nth-child(even),.cty-table tbody tr:nth-child(even){{
    background:var(--blue-pale)}}
  .data-table td{{text-align:center}}
  .cty-table .divider td{{text-align:center;color:var(--muted);background:transparent!important}}
  .mini-h{{font-size:.8rem;font-weight:700;color:#0E6655;margin-bottom:.5rem}}

  /* ── RISKS / OPPS ── */
  .ro-grid{{display:grid;grid-template-columns:1fr 1fr;gap:1rem}}
  .ro-card{{border-radius:10px;padding:1rem 1.2rem;border:1px solid var(--border)}}
  .ro-card.risk{{background:var(--red-pale);border-left:4px solid var(--red)}}
  .ro-card.opp{{background:var(--green-pale);border-left:4px solid var(--green)}}
  .ro-card h3{{font-size:.9rem;margin-bottom:.6rem}}
  .ro-card.risk h3{{color:var(--red)}}
  .ro-card.opp h3{{color:var(--green)}}
  .ro-card ul{{padding-left:1rem}}
  .ro-card li{{font-size:.82rem;line-height:1.55;margin-bottom:.45rem}}

  /* ── RECS ── */
  .rec{{display:flex;gap:.8rem;align-items:flex-start;padding:.75rem .9rem;
    margin-bottom:.5rem;border-radius:10px;background:var(--card);
    border:1px solid var(--border);transition:transform .15s}}
  .rec:hover{{transform:translateX(3px)}}
  .rec-num{{min-width:26px;height:26px;border-radius:50%;background:var(--navy);color:#fff;
    font-size:.8rem;font-weight:800;display:flex;align-items:center;justify-content:center;
    flex-shrink:0}}
  .rec-body b{{color:var(--navy);font-size:.88rem}}
  .rec-body p{{font-size:.82rem;color:var(--muted);margin:.2rem 0 .35rem;line-height:1.5}}
  .rec-impact{{font-size:.74rem;font-weight:700;color:var(--green)}}

  /* ── FOOTER ── */
  .footer{{background:var(--blue-pale);border-top:1px solid var(--blue-light);
    padding:1rem 2.3rem;font-size:.72rem;color:var(--muted);text-align:center;line-height:1.7}}
  .footer a{{color:var(--blue);text-decoration:none;font-weight:600}}

  @media(max-width:640px){{
    .kpi-grid{{grid-template-columns:repeat(2,1fr)}}
    .two-col,.ro-grid{{grid-template-columns:1fr}}
    .header-top{{flex-direction:column;align-items:flex-start}}
  }}

  @media print{{
    body{{background:#fff;padding:0}}
    .page{{box-shadow:none;border-radius:0}}
    .theme-toggle{{display:none}}
    .kpi:hover,.rec:hover{{transform:none;box-shadow:none}}
    .section{{page-break-inside:avoid}}
  }}
</style>
</head>
<body>
<div class='page'>

  <!-- HEADER -->
  <div class='header'>
    <button class='theme-toggle' onclick='toggleTheme()' title='Toggle dark mode'>☾</button>
    <div class='header-top'>
      <div class='brand'>
        <div class='logo-wrap'>
          <div class='logo-sq white'></div>
          <div class='logo-sq blue'></div>
        </div>
        <div>
          <h1>Kenya Economic Pulse</h1>
          <div class='subtitle'>Executive Economic Briefing</div>
          <div class='meta'>Generated {now} &nbsp;·&nbsp; Stephen Muema, Data Scientist &amp; ML Engineer</div>
        </div>
      </div>
      <span class='badge-year'>2023 REVIEW + 2028 OUTLOOK</span>
    </div>
  </div>

  <div class='content'>

    <!-- KPI SNAPSHOT -->
    <section class='section'>
      <h2 class='sec-title'><span class='sec-num'>01</span> Kenya at a Glance</h2>
      <div class='kpi-grid'>{cards_html}</div>
    </section>

    <!-- EXECUTIVE SUMMARY -->
    <section class='section'>
      <h2 class='sec-title'><span class='sec-num'>02</span> Executive Summary</h2>
      <p class='narrative'>
        Kenya enters the 2024–2028 window at an inflection point. GDP growth held near
        <b>{kpi['gdp_val']:.1f}%</b> while inflation eased toward the CBK's 5%±2.5pp band.
        Yet gains remain unevenly distributed: national poverty stands at <b>{kpi['pov_val']:.1f}%</b>
        and youth unemployment at <b>{kpi['yu_val']:.1f}%</b>, roughly 4.5× the ILO global average.
        The single most powerful structural lever is <b>digital financial inclusion</b> —
        financial access rose from 26.4% to <b>{kpi['fin_inc']:.1f}%</b> in 16 years, and our ML models
        attribute <b>90.4% of poverty variance</b> to mobile-money indicators. Diaspora remittances
        (<b>${kpi['remit']:.1f}B</b>) now rival exports as a forex engine. This briefing translates the
        evidence into six prioritised, quantified policy actions.
      </p>
    </section>

    <!-- ML FINDINGS + COUNTY -->
    <section class='section'>
      <h2 class='sec-title'><span class='sec-num'>03</span> Machine Learning Findings</h2>
      <div class='two-col'>
        <div class='findings'>
          <ul>
            <li><b>Mobile money is the #1 poverty lever</b> — M-Pesa explains <b>90.4%</b> of national poverty variance (R²=0.904).</li>
            <li><b>Financial inclusion 26.4% → {kpi['fin_inc']:.1f}%</b> (2006–2023); Kenya leads Sub-Saharan Africa.</li>
            <li><b>Youth unemployment ({kpi['yu_val']:.1f}%)</b> is 4.5× the ILO global average — TVET is the fastest fix.</li>
            <li><b>NE Kenya in crisis</b> — Wajir 82%, Turkana 79%, Mandera 76% poverty.</li>
            <li><b>~47% lack reliable electricity</b> — off-grid solar is the fastest route to 100% by 2030.</li>
            <li><b>Remittances (${kpi['remit']:.1f}B)</b> now exceed tea + tourism combined.</li>
          </ul>
        </div>
        <div>
          <div class='mini-h'>County Poverty Snapshot</div>
          <table class='cty-table'>
            <thead><tr><th>County</th><th>Pov. %</th><th>Status</th></tr></thead>
            <tbody>{c_rows_html}</tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- FORECAST -->
    <section class='section'>
      <h2 class='sec-title'><span class='sec-num'>04</span> Forecast Outlook — 2028 (Trend-Based)</h2>
      <table class='data-table'>
        <thead><tr><th>Indicator</th><th>2023</th><th>2028 (proj.)</th><th>Direction</th></tr></thead>
        <tbody>{fc_rows}</tbody>
      </table>
      <p style='font-size:.72rem;color:var(--muted);margin-top:.5rem;font-style:italic'>
        Projections use a 5-point linear-trend extrapolation; directional guidance, not econometric forecasts.
      </p>
    </section>

    <!-- RISKS & OPPORTUNITIES -->
    <section class='section'>
      <h2 class='sec-title'><span class='sec-num'>05</span> Key Risks &amp; Opportunities</h2>
      <div class='ro-grid'>
        <div class='ro-card risk'>
          <h3>⚠ Risks</h3>
          <ul>{risks_html}</ul>
        </div>
        <div class='ro-card opp'>
          <h3>✦ Opportunities</h3>
          <ul>{opps_html}</ul>
        </div>
      </div>
    </section>

    <!-- RECOMMENDATIONS -->
    <section class='section'>
      <h2 class='sec-title'><span class='sec-num'>06</span> Prioritised Policy Recommendations</h2>
      {recs_html}
    </section>

    {appendix_html}

  </div><!-- /content -->

  <!-- FOOTER -->
  <div class='footer'>
    <b>Kenya Economic Pulse</b> &nbsp;·&nbsp; Stephen Muema, Data Scientist &amp; ML Engineer
    &nbsp;·&nbsp; <a href='https://vercel-portfolio-delta.vercel.app/'>vercel-portfolio-delta.vercel.app</a>
    &nbsp;·&nbsp; musyokas753@gmail.com<br>
    Data: World Bank Open API &nbsp;·&nbsp; KNBS 2019 Census &nbsp;·&nbsp; CBK Annual Reports
    &nbsp;·&nbsp; ILO Labour Statistics &nbsp;·&nbsp; FinAccess 2021 &nbsp;·&nbsp; KIHBS 2021
  </div>

</div>
<script>
  function toggleTheme(){{
    const root = document.documentElement;
    const cur = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', cur);
    document.querySelector('.theme-toggle').textContent = cur === 'dark' ? '☀' : '☾';
  }}
</script>
</body></html>"""
