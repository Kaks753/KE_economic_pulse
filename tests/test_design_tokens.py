"""
Tests for design tokens.
"""

import pytest

from src.design.tokens import (
    DARK_TOKENS,
    LIGHT_TOKENS,
    get_tokens,
    inject_theme_css,
    get_categorical_palette,
    get_sequential_palette,
    get_status_color,
    ColorTokens,
    SpacingTokens,
    TypographyTokens,
    DesignTokens,
)


class TestColorTokens:
    """Tests for color tokens."""

    def test_dark_tokens_have_required_colors(self):
        """DARK_TOKENS should have all required color attributes."""
        c = DARK_TOKENS.colors
        required = [
            "bg_primary", "bg_secondary", "bg_card", "bg_hover",
            "text_primary", "text_secondary", "text_muted", "text_inverse",
            "border_subtle", "border_default", "border_strong",
            "success", "warning", "danger", "info", "accent",
        ]
        for attr in required:
            assert hasattr(c, attr), f"Missing color: {attr}"
            value = getattr(c, attr)
            assert value.startswith("#"), f"Color {attr} should be hex: {value}"

    def test_light_tokens_have_required_colors(self):
        """LIGHT_TOKENS should have all required color attributes."""
        c = LIGHT_TOKENS.colors
        required = [
            "bg_primary", "bg_secondary", "bg_card", "bg_hover",
            "text_primary", "text_secondary", "text_muted", "text_inverse",
            "border_subtle", "border_default", "border_strong",
        ]
        for attr in required:
            assert hasattr(c, attr), f"Missing color: {attr}"

    def test_categorical_palette_colorblind_safe(self):
        """Categorical palette should use Okabe-Ito colors."""
        palette = DARK_TOKENS.colors.categorical
        # Okabe-Ito palette
        expected = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#F0E442", "#56B4E9"]
        for color in expected:
            assert color in palette

    def test_sequential_palettes_have_10_colors(self):
        """Sequential palettes should have 10 colors each."""
        c = DARK_TOKENS.colors
        assert len(c.sequential_blue) == 10
        assert len(c.sequential_red) == 10
        assert len(c.sequential_green) == 10
        assert len(c.diverging_rdylgn) == 11


class TestSpacingTokens:
    """Tests for spacing tokens."""

    def test_spacing_scale(self):
        """Spacing should follow 4px base unit."""
        s = DARK_TOKENS.spacing
        assert s.none == "0"
        assert s.xs == "0.25rem"
        assert s.sm == "0.5rem"
        assert s.md == "1rem"
        assert s.lg == "1.5rem"
        assert s.xl == "2rem"
        assert s.xxl == "3rem"
        assert s.xxxl == "4rem"


class TestTypographyTokens:
    """Tests for typography tokens."""

    def test_typography_has_font_families(self):
        """Should have font family definitions."""
        t = DARK_TOKENS.typography
        assert "Inter" in t.font_family
        assert "JetBrains Mono" in t.font_family_mono

    def test_typography_scale_clamp(self):
        """Type scale should use clamp for fluid typography."""
        t = DARK_TOKENS.typography
        for size in ["xs", "sm", "base", "lg", "xl", "xxl", "xxxl"]:
            value = getattr(t, size)
            assert "clamp" in value, f"{size} should use clamp()"


class TestDesignTokens:
    """Tests for complete design token set."""

    def test_get_tokens_returns_design_tokens(self):
        """get_tokens should return DesignTokens instance."""
        dark = get_tokens("dark")
        light = get_tokens("light")
        assert isinstance(dark, DesignTokens)
        assert isinstance(light, DesignTokens)
        assert dark.colors.bg_primary == "#0E1117"
        assert light.colors.bg_primary == "#F8FAFC"

    def test_inject_theme_css_returns_style_tag(self):
        """inject_theme_css should return <style> block with theme-specific CSS."""
        css = inject_theme_css("dark")
        assert css.startswith("<style>")
        assert css.endswith("</style>")
        assert "--color-bg_primary:" in css
        assert "[data-theme=\"dark\"]" in css
        assert "[data-theme=\"light\"]" in css

    def test_to_css_variables_generates_all(self):
        """to_css_variables should generate all token categories."""
        css = DARK_TOKENS.to_css_variables()
        assert ":root {" in css
        assert "--color-bg_primary:" in css
        assert "--space-md:" in css
        assert "--text-base:" in css
        assert "--radius-lg:" in css
        assert "--shadow-md:" in css
        assert "--transition-normal:" in css
        assert "--z-modal:" in css
        assert "--bp-lg:" in css


class TestUtilityFunctions:
    """Tests for utility functions."""

    def test_get_categorical_palette_returns_n_colors(self):
        """Should return exactly n colors."""
        palette = get_categorical_palette(3)
        assert len(palette) == 3
        palette5 = get_categorical_palette(5)
        assert len(palette5) == 5

    def test_get_categorical_palette_cycles(self):
        """Should cycle if n > palette length."""
        palette = get_categorical_palette(10)
        assert len(palette) == 10
        # First 8 should be unique Okabe-Ito, next 2 should repeat
        assert palette[0] == palette[8]  # Cycles back

    def test_get_sequential_palette_returns_list(self):
        """Should return list of colors."""
        blue = get_sequential_palette("blue")
        assert isinstance(blue, list)
        assert len(blue) == 10

    def test_get_sequential_palette_unknown_returns_default(self):
        """Unknown palette name should return blue as default."""
        result = get_sequential_palette("unknown")
        assert result == list(DARK_TOKENS.colors.sequential_blue)

    def test_get_status_color_returns_semantic_colors(self):
        """Should return correct status colors."""
        assert get_status_color("success") == "#1E8449"
        assert get_status_color("warning") == "#F39C12"
        assert get_status_color("danger") == "#E74C3C"
        assert get_status_color("info") == "#2E86C1"
        assert get_status_color("unknown") == "#2E86C1"  # Defaults to info