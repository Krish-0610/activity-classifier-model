"""Preserve the ``python -m emg_activitynet.gui`` launch command."""

from .ui.application import (
    MainWindow,
    PlotCanvas,
    Worker,
    configure_application_font,
    configure_application_theme,
    main,
)

__all__ = [
    "MainWindow",
    "PlotCanvas",
    "Worker",
    "configure_application_font",
    "configure_application_theme",
    "main",
]

if __name__ == "__main__":
    main()
