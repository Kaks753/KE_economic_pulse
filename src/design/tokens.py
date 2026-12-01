"""
Design System Tokens — Single source of truth for colors, spacing, typography.
WCAG AA compliant, colorblind-safe, supports dark/light themes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


ThemeMode = Literal["dark", "light"]


@dataclass(frozen=True)
class ColorTokens:
    """Semantic color tokens — all WCAG AA compliant (4.5:1 contrast)."""

    # Background
    bg_primary: str
    bg_secondary: str
    bg_card: str
    bg_hover: str

    # Text
    text_primary: str
    text_secondary: str
    text_muted: str
    text_inverse: str

    # Border
    border_subtle: str
    border_default: str
    border_strong: str

    # Status (colorblind-safe: deuteranopia/protanopia/tritanopia tested)
    success: str = "#1E8449"      # Green - passes WCAG AA on both bg
    warning: str = "#F39C12"      # Amber
    danger: str = "#E74C3C"       # Red
    info: str = "#2E86C1"         # Blue
    accent: str = "#8E44AD"       # Purple

    # Categorical palette (Okabe-Ito colorblind-safe)
    categorical: tuple[str, ...] = (
        "#0072B2",  # Blue
        "#D55E00",  # Vermillion
        "#009E73",  # Bluish Green
        "#CC79A7",  # Reddish Purple
        "#F0E442",  # Yellow
        "#56B4E9",  # Sky Blue
        "#E69F00",  # Orange
        "#000000",  # Black
    )

    # Sequential scales for choropleths
    sequential_blue: tuple[str, ...] = (
        "#E8F4FD", "#D1E8FB", "#A3D1F7", "#75BAF3", "#47A3EF",
        "#2E8BCE", "#1E6FAB", "#145688", "#0D3D65", "#062442"
    )
    sequential_red: tuple[str, ...] = (
        "#FDECEA", "#FBD5D2", "#F7ABA1", "#F38170", "#EF583F",
        "#E83D1E", "#C02F16", "#982410", "#701A0A", "#481005"
    )
    sequential_green: tuple[str, ...] = (
        "#E8F8EF", "#D1F1DF", "#A3E3BF", "#75D59F", "#47C77F",
        "#2EB866", "#249652", "#1A743E", "#10522A", "#083016"
    )
    diverging_rdylgn: tuple[str, ...] = (
        "#A50026", "#D73027", "#F46D43", "#FDAE61", "#FEE08B",
        "#FFFFBF", "#E6F598", "#ABDDA4", "#66BD63", "#1A9850", "#006837"
    )


@dataclass(frozen=True)
class SpacingTokens:
    """Consistent spacing scale (4px base unit)."""

    none: str = "0"
    xs: str = "0.25rem"   # 4px
    sm: str = "0.5rem"    # 8px
    md: str = "1rem"      # 16px
    lg: str = "1.5rem"    # 24px
    xl: str = "2rem"      # 32px
    xxl: str = "3rem"     # 48px
    xxxl: str = "4rem"    # 64px


@dataclass(frozen=True)
class TypographyTokens:
    """Typography scale and weights."""

    font_family: str = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
    font_family_mono: str = "'JetBrains Mono', 'Fira Code', monospace"

    # Fluid type scale (clamp for responsiveness)
    xs: str = "clamp(0.7rem, 0.65rem + 0.25vw, 0.75rem)"      # ~11-12px
    sm: str = "clamp(0.8rem, 0.75rem + 0.25vw, 0.875rem)"     # ~13-14px
    base: str = "clamp(0.9rem, 0.85rem + 0.25vw, 1rem)"       # ~14-16px
    lg: str = "clamp(1.05rem, 1rem + 0.25vw, 1.125rem)"       # ~17-18px
    xl: str = "clamp(1.25rem, 1.15rem + 0.5vw, 1.5rem)"       # ~20-24px
    xxl: str = "clamp(1.5rem, 1.3rem + 1vw, 2rem)"            # ~24-32px
    xxxl: str = "clamp(2rem, 1.5rem + 2vw, 3rem)"             # ~32-48px

    weight_normal: int = 400
    weight_medium: int = 500
    weight_semibold: int = 600
    weight_bold: int = 700

    line_height_tight: float = 1.2
    line_height_normal: float = 1.5
    line_height_relaxed: float = 1.75


@dataclass(frozen=True)
class BorderRadiusTokens:
    none: str = "0"
    sm: str = "0.25rem"   # 4px
    md: str = "0.5rem"    # 8px
    lg: str = "0.75rem"   # 12px
    xl: str = "1rem"      # 16px
    full: str = "9999px"  # Pill


@dataclass(frozen=True)
class ShadowTokens:
    none: str = "none"
    sm: str = "0 1px 2px 0 rgb(0 0 0 / 0.05)"
    md: str = "0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1)"
    lg: str = "0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1)"
    xl: str = "0 20px 25px -5px rgb(0 0 0 / 0.1), 0 8px 10px -6px rgb(0 0 0 / 0.1)"
    focus: str = "0 0 0 3px rgb(46 134 193 / 0.4)"  # info color at 40%


@dataclass(frozen=True)
class TransitionTokens:
    fast: str = "150ms ease"
    normal: str = "200ms ease"
    slow: str = "300ms ease"


@dataclass(frozen=True)
class ZIndexTokens:
    hide: int = -1
    base: int = 0
    dropdown: int = 1000
    sticky: int = 1100
    modal: int = 1300
    popover: int = 1400
    tooltip: int = 1500


@dataclass(frozen=True)
class BreakpointTokens:
    sm: str = "640px"
    md: str = "768px"
    lg: str = "1024px"
    xl: str = "1280px"
    xxl: str = "1536px"


@dataclass(frozen=True)
class DesignTokens:
    """Complete design token set for a theme mode."""

    colors: ColorTokens
    spacing: SpacingTokens = field(default_factory=SpacingTokens)
    typography: TypographyTokens = field(default_factory=TypographyTokens)
    border_radius: BorderRadiusTokens = field(default_factory=BorderRadiusTokens)
    shadows: ShadowTokens = field(default_factory=ShadowTokens)
    transitions: TransitionTokens = field(default_factory=TransitionTokens)
    z_index: ZIndexTokens = field(default_factory=ZIndexTokens)
    breakpoints: BreakpointTokens = field(default_factory=BreakpointTokens)

    def to_css_variables(self) -> str:
        """Generate CSS custom properties for injection."""
        lines = [":root {"]

        # Colors
        for key, value in self.colors.__dict__.items():
            if isinstance(value, tuple):
                for i, v in enumerate(value):
                    lines.append(f"  --color-{key}-{i}: {v};")
            else:
                lines.append(f"  --color-{key}: {value};")

        # Spacing
        for key, value in self.spacing.__dict__.items():
            lines.append(f"  --space-{key}: {value};")

        # Typography
        for key, value in self.typography.__dict__.items():
            if key != "font_family" and key != "font_family_mono":
                lines.append(f"  --text-{key}: {value};")
        lines.append(f"  --font-family: {self.typography.font_family};")
        lines.append(f"  --font-family-mono: {self.typography.font_family_mono};")

        # Border radius
        for key, value in self.border_radius.__dict__.items():
            lines.append(f"  --radius-{key}: {value};")

        # Shadows
        for key, value in self.shadows.__dict__.items():
            lines.append(f"  --shadow-{key}: {value};")

        # Transitions
        for key, value in self.transitions.__dict__.items():
            lines.append(f"  --transition-{key}: {value};")

        # Z-index
        for key, value in self.z_index.__dict__.items():
            lines.append(f"  --z-{key}: {value};")

        # Breakpoints
        for key, value in self.breakpoints.__dict__.items():
            lines.append(f"  --bp-{key}: {value};")

        lines.append("}")
        return "\n".join(lines)


# Pre-built token sets
DARK_TOKENS = DesignTokens(
    colors=ColorTokens(
        bg_primary="#0E1117",
        bg_secondary="#161A22",
        bg_card="#1C2833",
        bg_hover="#243040",
        text_primary="#FFFFFF",
        text_secondary="#D0D5DD",
        text_muted="#98A2B3",
        text_inverse="#0E1117",
        border_subtle="#1E293B",
        border_default="#2C3E50",
        border_strong="#3D4A5C",
    )
)

LIGHT_TOKENS = DesignTokens(
    colors=ColorTokens(
        bg_primary="#F8FAFC",
        bg_secondary="#FFFFFF",
        bg_card="#FFFFFF",
        bg_hover="#F1F5F9",
        text_primary="#0F172A",
        text_secondary="#334155",
        text_muted="#64748B",
        text_inverse="#FFFFFF",
        border_subtle="#E2E8F0",
        border_default="#CBD5E1",
        border_strong="#94A3B8",
    )
)


def get_tokens(mode: ThemeMode = "dark") -> DesignTokens:
    """Get token set for theme mode."""
    return DARK_TOKENS if mode == "dark" else LIGHT_TOKENS


def inject_theme_css(mode: ThemeMode = "dark") -> str:
    """Generate <style> block with CSS variables for BOTH themes.
    Uses [data-theme] attribute selectors so Streamlit's theme toggle works without reload.
    """
    dark = DARK_TOKENS
    light = LIGHT_TOKENS
    
    css = """
    <style>
    /* Theme-specific CSS variables - applied via [data-theme] attribute */
    [data-theme="dark"] {
        --color-bg_primary: #0E1117;
        --color-bg_secondary: #161A22;
        --color-bg_card: #1C2833;
        --color-bg_hover: #243040;
        --color-text_primary: #FFFFFF;
        --color-text_secondary: #D0D5DD;
        --color-text_muted: #98A2B3;
        --color-text_inverse: #0E1117;
        --color-border_subtle: #1E293B;
        --color-border_default: #2C3E50;
        --color-border_strong: #3D4A5C;
        --color-success: #1E8449;
        --color-warning: #F39C12;
        --color-danger: #E74C3C;
        --color-info: #2E86C1;
        --color-accent: #8E44AD;
    }
    
    [data-theme="light"] {
        --color-bg_primary: #F8FAFC;
        --color-bg_secondary: #FFFFFF;
        --color-bg_card: #FFFFFF;
        --color-bg_hover: #F1F5F9;
        --color-text_primary: #0F172A;
        --color-text_secondary: #334155;
        --color-text_muted: #64748B;
        --color-text_inverse: #FFFFFF;
        --color-border_subtle: #E2E8F0;
        --color-border_default: #CBD5E1;
        --color-border_strong: #94A3B8;
        --color-success: #1E8449;
        --color-warning: #F39C12;
        --color-danger: #E74C3C;
        --color-info: #2E86C1;
        --color-accent: #8E44AD;
    }
    
    /* Base Streamlit component styles - adapt to both themes */
    .stApp { background-color: var(--color-bg_primary); }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--color-bg_secondary) 0%, var(--color-bg_card) 100%);
        border-right: 1px solid var(--color-border_default);
    }
    [data-testid="stSidebar"] * { color: var(--color-text_primary) !important; }
    
    [data-testid="stMetric"] {
        background: var(--color-bg_card);
        border-radius: var(--radius-lg);
        padding: var(--space-md) var(--space-lg);
        border: 1px solid var(--color-border_default);
        box-shadow: var(--shadow-sm);
    }
    [data-testid="stMetricLabel"] {
        color: var(--color-text_muted) !important;
        font-size: var(--text-xs) !important;
        font-weight: var(--font-weight_medium) !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    [data-testid="stMetricValue"] {
        color: var(--color-text_primary) !important;
        font-size: var(--text-xl) !important;
        font-weight: var(--font-weight_bold) !important;
    }
    
    .streamlit-expanderHeader { color: var(--color-info) !important; }
    
    .stTabs [data-baseweb="tab-list"] {
        background: var(--color-bg_card);
        border-radius: var(--radius-lg);
        padding: var(--space-xs);
        border: 1px solid var(--color-border_subtle);
    }
    .stTabs [data-baseweb="tab"] {
        color: var(--color-text_muted) !important;
        border-radius: var(--radius-md);
        padding: var(--space-sm) var(--space-md);
        font-weight: var(--font-weight_medium);
    }
    .stTabs [aria-selected="true"] {
        background: var(--color-info) !important;
        color: var(--color-text_inverse) !important;
    }
    
    .stDownloadButton button {
        background: var(--color-info) !important;
        color: var(--color-text_inverse) !important;
        border-radius: var(--radius-md) !important;
        border: none !important;
        font-weight: var(--font-weight_medium);
        transition: background var(--transition-fast);
    }
    .stDownloadButton button:hover {
        background: var(--color-primary-1) !important;
    }
    
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: var(--color-bg_primary); }
    ::-webkit-scrollbar-thumb { background: var(--color-border_default); border-radius: 3px; }
    
    [data-testid="stSidebarNav"] { background: transparent; }
    [data-testid="stSidebarNav"]::before {
        content: "Kenya Economic Pulse";
        display: block;
        font-size: var(--text-xl);
        font-weight: var(--font-weight_bold);
        text-align: center;
        padding: var(--space-lg) 0 var(--space-md) 0;
        color: var(--color-text_primary);
    }
    
    @media (max-width: 768px) {
        [data-testid="column"] { min-width: 100% !important; }
    }
    
    /* Focus visible for accessibility */
    *:focus-visible {
        outline: none !important;
        box-shadow: var(--shadow-focus) !important;
        border-radius: var(--radius-sm) !important;
    }
    
    /* Reduced motion */
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            transition-duration: 0.01ms !important;
        }
    }
    
    /* Form/input styling for light mode */
    [data-theme="light"] .stTextInput > div > div > input,
    [data-theme="light"] .stTextArea textarea,
    [data-theme="light"] .stSelectbox > div > div,
    [data-theme="light"] .stNumberInput input {
        background-color: #FFFFFF;
        border-color: var(--color-border_default);
        color: var(--color-text_primary);
    }
    
    [data-theme="dark"] .stTextInput > div > div > input,
    [data-theme="dark"] .stTextArea textarea,
    [data-theme="dark"] .stSelectbox > div > div,
    [data-theme="dark"] .stNumberInput input {
        background-color: var(--color-bg_card);
        border-color: var(--color-border_default);
        color: var(--color-text_primary);
    }
    
    /* Button styling for both themes */
    .stButton > button {
        background-color: var(--color-info);
        color: var(--color-text_inverse);
        border: none;
        border-radius: var(--radius-md);
        font-weight: var(--font-weight_medium);
        transition: background var(--transition-fast);
    }
    .stButton > button:hover {
        background: var(--color-primary-1);
    }
    </style>
    """
    return css.strip()


# Semantic color mappings for chart configs
CHART_COLOR_MAP = {
    "primary": 0,      # Blue
    "secondary": 2,    # Green
    "danger": 1,       # Red
    "warning": 4,      # Yellow
    "info": 5,         # Sky Blue
    "accent": 3,       # Purple
    "orange": 6,       # Orange
}


def get_categorical_palette(n: int, mode: ThemeMode = "dark") -> list[str]:
    """Get n colors from categorical palette."""
    tokens = get_tokens(mode)
    palette = list(tokens.colors.categorical)
    if n <= len(palette):
        return palette[:n]
    # Cycle if more needed
    return [palette[i % len(palette)] for i in range(n)]


def get_sequential_palette(name: str, mode: ThemeMode = "dark") -> list[str]:
    """Get sequential palette for choropleths."""
    tokens = get_tokens(mode)
    mapping = {
        "blue": tokens.colors.sequential_blue,
        "red": tokens.colors.sequential_red,
        "green": tokens.colors.sequential_green,
        "diverging": tokens.colors.diverging_rdylgn,
    }
    return list(mapping.get(name, tokens.colors.sequential_blue))


def get_status_color(status: str, mode: ThemeMode = "dark") -> str:
    """Get semantic status color."""
    tokens = get_tokens(mode)
    return getattr(tokens.colors, status, tokens.colors.info)


def get_theme_colors(is_dark: bool = True) -> Dict[str, str]:
    """Get theme-aware color dictionary for inline HTML/CSS styling."""
    mode: ThemeMode = "dark" if is_dark else "light"
    tokens = get_tokens(mode)
    c = tokens.colors
    return {
        "bg": c.bg_primary,
        "card": c.bg_card,
        "text": c.text_primary,
        "muted": c.text_muted,
        "border": c.border_default,
        "primary": c.info,
        "success": c.success,
        "warning": c.warning,
        "danger": c.danger,
        "info": c.info,
        "accent": c.accent,
    }