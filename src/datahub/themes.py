"""Dark palettes shared by the Textual workspace and its semantic badges."""

from dataclasses import dataclass

from textual.theme import Theme


@dataclass(frozen=True)
class Palette:
    label: str
    background: str
    surface: str
    border: str
    text: str
    muted: str
    accent: str
    selection: str
    success: str
    warning: str
    error: str

    def theme(self, name: str) -> Theme:
        return Theme(name, primary=self.accent, secondary=self.muted, accent=self.accent,
                     background=self.background, surface=self.surface, panel=self.surface,
                     foreground=self.text, success=self.success, warning=self.warning, error=self.error,
                     variables={"hub-border": self.border, "hub-muted": self.muted,
                                "hub-selection": self.selection, "hub-text": self.text})


PALETTES = {
    "classic": Palette("Classic Red", "#080808", "#171313", "#48282b", "#f5eeee", "#c0adad",
                       "#ff6570", "#60212a", "#55c679", "#e1ad4f", "#ff6871"),
    "midnight": Palette("Midnight", "#0d1117", "#161b22", "#30363d", "#e6edf3", "#8b949e",
                        "#58a6ff", "#223959", "#3fb950", "#d29922", "#f85149"),
    "catppuccin": Palette("Catppuccin Mocha", "#1e1e2e", "#29283d", "#45475a", "#cdd6f4", "#a6adc8",
                          "#89b4fa", "#35476a", "#a6e3a1", "#f9e2af", "#f38ba8"),
    "tokyo-night": Palette("Tokyo Night", "#1a1b26", "#24283b", "#414868", "#c0caf5", "#a0a9ce",
                           "#7aa2f7", "#334369", "#9ece6a", "#e0af68", "#f7768e"),
    "nord": Palette("Nord", "#242933", "#2e3440", "#4c566a", "#eceff4", "#aab7ca",
                    "#88c0d0", "#355160", "#a3be8c", "#ebcb8b", "#f28f94"),
    "gruvbox": Palette("Gruvbox", "#242322", "#302d29", "#504945", "#ebdbb2", "#bdae93",
                       "#83a598", "#364b42", "#b8bb26", "#fabd2f", "#fb7668"),
    "monochrome": Palette("Monochrome", "#141414", "#1e1e1e", "#414141", "#ededed", "#b0b0b0",
                          "#95cfff", "#343b41", "#dedede", "#b9b9b9", "#f4f4f4"),
}
