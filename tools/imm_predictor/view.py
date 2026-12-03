"""Shared Tk styling and menus for the IMM Predictor."""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import ttk

from bayesian_predictor.localization import translate
from bayesian_predictor.view import _remove_windows_resize_frame

WINDOW_TITLE = "IMM — Ship Trajectory Predictor"
WINDOW_BACKGROUND = "#F3F7FA"
CONTROL_BACKGROUND = "#E3EFF6"
PLOT_BACKGROUND = "#f4f9fc"
TEXT_COLOR = "#172B3A"
ACCENT_COLOR = "#2878B5"
BUTTON_BACKGROUND = "#EAF1F6"
FONT = ("Arial", 10)
HEADING_FONT = ("Arial", 12, "bold")
MAIN_WINDOW_WIDTH = 1_400
MAIN_WINDOW_HEIGHT = 700
MAIN_WINDOW_VERTICAL_OFFSET = 40


def configure_window(root: tk.Tk) -> None:
    """Apply the shared Predictor-like desktop layout to ``root``."""
    root.title(WINDOW_TITLE)
    root.configure(bg=WINDOW_BACKGROUND)
    configure_input_styles(root)
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    left = (screen_width - MAIN_WINDOW_WIDTH) // 2
    top = (screen_height - MAIN_WINDOW_HEIGHT) // 2 - MAIN_WINDOW_VERTICAL_OFFSET
    root.geometry(f"{MAIN_WINDOW_WIDTH}x{MAIN_WINDOW_HEIGHT}+{left}+{top}")
    root.minsize(1_000, 620)
    root.resizable(True, True)
    if sys.platform == "win32":

        def lock_resize_border(event):
            if event.widget is root:
                _remove_windows_resize_frame(root)

        root.bind("<Map>", lock_resize_border, add="+")
    root.grid_rowconfigure(0, weight=1)
    root.grid_columnconfigure(1, weight=1)


def configure_input_styles(root) -> None:
    """Match the Predictor's themed CSV field and compact file button."""
    style = ttk.Style(root)
    if root.tk.call("tk", "windowingsystem") == "aqua":
        style.theme_use("clam")
    style.configure(
        "IMMPredictor.TEntry",
        fieldbackground="#ffffff",
        foreground="#1f2933",
        insertcolor="#1f2933",
        insertwidth=2,
    )
    style.map(
        "IMMPredictor.TEntry",
        fieldbackground=[("disabled", "#e7edf1"), ("readonly", "#ffffff")],
        foreground=[("disabled", "#687783"), ("!disabled", "#1f2933")],
    )
    style.configure(
        "IMMPredictor.TButton",
        background="#ffffff",
        foreground="#1f2933",
        padding=(4, 0),
    )
    style.map(
        "IMMPredictor.TButton",
        background=[("disabled", "#e7edf1"), ("active", "#b8d8e8")],
        foreground=[("disabled", "#687783"), ("!disabled", "#1f2933")],
    )


def create_menu_bar(app) -> None:
    """Create menus once and translate their captions without replacing them."""
    language = getattr(app, "language", "en")
    if getattr(app, "_menu_bar", None) is not None:
        for menu, index, source in app._menu_label_entries:
            menu.entryconfigure(index, label=translate(source, language))
        return
    label_entries = []

    def add(parent_menu, kind, source, **options):
        getattr(parent_menu, f"add_{kind}")(
            label=translate(source, language), **options
        )
        label_entries.append((parent_menu, parent_menu.index("end"), source))

    menu_bar = tk.Menu(app.root)

    file_menu = tk.Menu(menu_bar, tearoff=False)
    add(file_menu, "command", "Open CSV…", command=app.open_csv)
    app._open_csv_menu_index = file_menu.index("end")
    file_menu.add_separator()
    add(file_menu, "command", "Exit", command=app.close)
    add(menu_bar, "cascade", "File", menu=file_menu)

    view_menu = tk.Menu(menu_bar, tearoff=False)
    add(
        view_menu,
        "checkbutton",
        "Show settings",
        variable=app.settings_visible_var,
        command=app.toggle_settings,
    )
    coordinate_menu = tk.Menu(view_menu, tearoff=False)
    for label, mode in (("Local [m]", "m"), ("Local [km]", "km")):
        add(
            coordinate_menu,
            "radiobutton",
            label,
            value=mode,
            variable=app.coordinate_display_mode_var,
            command=lambda mode=mode: app.set_coordinate_display_mode(mode),
        )
    add(view_menu, "cascade", "Coordinate display", menu=coordinate_menu)
    metric_scale_menu = tk.Menu(view_menu, tearoff=False)
    for scale in ("linear", "symlog"):
        add(
            metric_scale_menu,
            "radiobutton",
            scale,
            value=scale,
            variable=app.metric_y_scale_var,
            command=lambda mode=scale: app.set_metric_y_scale(mode),
        )
    add(view_menu, "cascade", "Metric Y axis", menu=metric_scale_menu)
    add(view_menu, "command", "Plot display…", command=app.show_plot_settings)
    add(menu_bar, "cascade", "View", menu=view_menu)
    app._view_menu_index = menu_bar.index("end")

    settings_menu = tk.Menu(menu_bar, tearoff=False)
    add(settings_menu, "command", "Analysis setup...", command=app.show_settings)
    app._analysis_setup_menu_index = settings_menu.index("end")
    add(menu_bar, "cascade", "Settings", menu=settings_menu)
    app._settings_menu_index = menu_bar.index("end")
    app._settings_menu = settings_menu

    language_menu = tk.Menu(menu_bar, tearoff=False)
    for label, value in (("English", "en"), ("Deutsch", "de")):
        add(
            language_menu,
            "radiobutton",
            label,
            value=value,
            variable=getattr(app, "language_var", None),
            command=lambda selected=value: app.set_language(selected),
        )
    add(menu_bar, "cascade", "Language", menu=language_menu)

    help_menu = tk.Menu(menu_bar, tearoff=False)
    add(help_menu, "command", "Show Help", command=app.show_help)
    add(menu_bar, "cascade", "Help", menu=help_menu)

    app.root.configure(menu=menu_bar)
    app._menu_bar = menu_bar
    app._file_menu = file_menu
    app._menu_label_entries = label_entries


def set_analysis_menu_enabled(app, enabled: bool, *, lock_header=False) -> None:
    """Protect session settings and lock menus during playback."""
    state = "normal" if enabled else "disabled"
    app._file_menu.entryconfigure(app._open_csv_menu_index, state=state)
    for index in range(app._menu_bar.index("end") + 1):
        disabled = lock_header
        app._menu_bar.entryconfigure(index, state="disabled" if disabled else "normal")
    app._settings_menu.entryconfigure(app._analysis_setup_menu_index, state=state)


def create_button(
    parent,
    text: str,
    command,
    *,
    foreground: str | None = None,
    width: int = 18,
    padx: int = 10,
    pady: int = 3,
):
    """Match the Predictor's button sizing and blue hover feedback."""
    button = tk.Button(
        parent,
        text=text,
        command=command,
        width=width,
        bg="#ffffff",
        fg=foreground or TEXT_COLOR,
        activebackground="#b8d8e8",
        activeforeground=foreground or TEXT_COLOR,
        font=FONT,
        disabledforeground="#7a8790",
        relief="solid",
        borderwidth=1,
        highlightthickness=0,
        padx=padx,
        pady=pady,
    )
    set_button_palette(button, background="#ffffff", hover_background="#b8d8e8")
    return button


def set_button_palette(button, *, background: str, hover_background: str) -> None:
    """Keep a button's resting, pressed, and hover colors consistent."""
    button.configure(bg=background, activebackground=hover_background)
    button.bind(
        "<Enter>",
        lambda _: (
            button.configure(bg=hover_background)
            if button.cget("state") != "disabled"
            else None
        ),
    )
    button.bind("<Leave>", lambda _: button.configure(bg=background))


def configure_plot_toolbar(toolbar) -> None:
    """Match the Predictor's light Matplotlib toolbar and blue active buttons."""
    toolbar.configure(bg=PLOT_BACKGROUND)
    buttons = tuple(toolbar._buttons.values())
    for child in toolbar.winfo_children():
        if child in buttons:
            child.configure(
                bg="#ffffff",
                fg=TEXT_COLOR,
                activebackground="#b8d8e8",
                activeforeground=TEXT_COLOR,
                highlightthickness=0,
            )
            if child.winfo_class() == "Checkbutton":
                child.configure(selectcolor="#b8d8e8")
            toolbar._set_image_for_button(child)
        else:
            child.configure(bg=PLOT_BACKGROUND)
