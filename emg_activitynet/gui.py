"""Preserve the ``python -m emg_activitynet.gui`` launch command."""

from .ui.accounts import UserStore
from .ui.application import LoginDialog, MainWindow, TkPlotCanvas, main

__all__ = ["LoginDialog", "MainWindow", "TkPlotCanvas", "UserStore", "main"]

if __name__ == "__main__":
    main()
