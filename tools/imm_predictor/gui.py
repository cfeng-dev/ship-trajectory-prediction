"""Tk application orchestration for the IMM Predictor."""

from __future__ import annotations

import logging
import sys
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import messagebox

from bayesian_predictor.localization import (
    localize_widgets,
    normalize_language,
    translate,
)

from bayestraj.validation.runtime_plotting import validate_metric_y_scale

from . import view
from .controls import IMMControls
from .dialogs import IMMHelpWindow, PlaybackSettingsDialog
from .player import PLOT_DISPLAY_OPTIONS, IMMPlaybackStore, IMMPlayerConfig
from .plot_view import IMMPlotView

LOGGER = logging.getLogger(__name__)

WINDOW_RESIZE_DELAY_MS = 200
SIDEBAR_SCROLL_DELAY_MS = 150

INITIAL_PLACEHOLDER_TEXT = (
    "Trajectory and IMM evolution\n\n"
    "Select a BR24 or time,x,y CSV and configure the analysis on the left.\n"
    "Then click 'Start analysis'."
)


class IMMPredictorApp:
    """Keep all Tk and embedded Matplotlib access on the main thread."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.language = "en"
        self.language_var = tk.StringVar(root, value=self.language)
        root._trajectory_language = self.language
        self.config = IMMPlayerConfig()
        self.store: IMMPlaybackStore | None = None
        self.plot_view: IMMPlotView | None = None
        self.settings_visible = True
        self.settings_visible_var = tk.BooleanVar(root, value=True)
        self.coordinate_display_mode_var = tk.StringVar(root, value="m")
        self.metric_y_scale_var = tk.StringVar(root, value="linear")
        self._settings_dialog: PlaybackSettingsDialog | None = None
        self._plot_settings_dialog: PlaybackSettingsDialog | None = None
        self._help_window: IMMHelpWindow | None = None
        self._closing = False
        self._analysis_active = False
        self._error = None
        self._handling_error = False
        self._resizing = self._scrolling = False
        self._resize_after_id = self._scroll_after_id = None
        self._last_window_size = None
        self._menu_state = None
        root.report_callback_exception = self._report_callback_exception

        view.configure_window(root)
        self.controls = IMMControls(
            root,
            on_open_file=self.open_csv,
            on_cancel=self.reload_session,
            on_start=self.start_analysis,
            on_scroll=self._on_sidebar_scroll,
        )
        self.controls.grid(row=0, column=0, sticky="ns", padx=(10, 0), pady=10)
        self.plot_host = tk.Frame(root, bg=view.PLOT_BACKGROUND)
        self.plot_host.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.placeholder = tk.Label(
            self.plot_host,
            text=INITIAL_PLACEHOLDER_TEXT,
            bg=view.PLOT_BACKGROUND,
            fg=view.TEXT_COLOR,
            font=("Arial", 12),
            justify="center",
        )
        self.placeholder.pack(fill="both", expand=True)
        view.create_menu_bar(self)
        root.bind("<space>", self.handle_key, add="+")
        root.bind("<Left>", self.handle_key, add="+")
        root.bind("<Right>", self.handle_key, add="+")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Configure>", self._on_window_resize, add="+")
        self._prepare_analysis(self.config)

    def _translate(self, text):
        return translate(text, vars(self).get("language", "en"))

    def set_language(self, language):
        """Translate presentation while retaining the session, viewport and drafts."""
        language = normalize_language(language)
        if self._closing:
            return
        if self._analysis_active and (
            self.plot_view is None or self._resizing or self.plot_view.is_playing
        ):
            self.language_var.set(self.language)
            return
        self.language = language
        self.language_var.set(language)
        self.root._trajectory_language = language
        view.create_menu_bar(self)
        self._update_menu_state()
        localize_widgets(self.root, language)
        if self.plot_view is not None:
            self.plot_view.set_language(language)

    def _update_menu_state(self, _playing=None) -> None:
        """Keep native header menus locked until playback or resizing stops."""
        if self._closing:
            return
        locked = self._analysis_active and (
            self.plot_view is None or self._resizing or self.plot_view.is_playing
        )
        state = (not self._analysis_active, bool(locked))
        if state != self._menu_state:
            view.set_analysis_menu_enabled(self, state[0], lock_header=state[1])
            self._menu_state = state

    def _sync_interaction_suspension(self) -> None:
        if self.plot_view is not None and self._error is None:
            self.plot_view.set_suspended(self._resizing or self._scrolling)

    def _on_sidebar_scroll(self) -> None:
        """Prioritize sidebar input over the next IMM step and plot redraw."""
        if self._closing or not self._analysis_active or self.plot_view is None:
            return
        if not self._scrolling:
            self._scrolling = True
            self._sync_interaction_suspension()
        if self._scroll_after_id is not None:
            self.root.after_cancel(self._scroll_after_id)
        self._scroll_after_id = self.root.after(
            SIDEBAR_SCROLL_DELAY_MS, self._finish_sidebar_scroll
        )

    def _finish_sidebar_scroll(self) -> None:
        self._scroll_after_id = None
        if self._closing:
            return
        self._scrolling = False
        self._sync_interaction_suspension()
        self._update_menu_state()

    def _on_window_resize(self, event) -> None:
        """Require a manual playback restart after maximizing or restoring."""
        if self._closing or event.widget is not self.root:
            return
        size = (event.width, event.height)
        if size == self._last_window_size:
            return
        self._last_window_size = size
        if not self._analysis_active:
            return
        if not self._resizing:
            self._resizing = True
            self._sync_interaction_suspension()
            if self.plot_view is not None:
                self.plot_view.pause_playback()
            self._update_menu_state()
        if self._resize_after_id is not None:
            self.root.after_cancel(self._resize_after_id)
        self._resize_after_id = self.root.after(
            WINDOW_RESIZE_DELAY_MS, self._finish_window_resize
        )

    def _finish_window_resize(self) -> None:
        self._resize_after_id = None
        if self._closing:
            return
        self._resizing = False
        self._sync_interaction_suspension()
        self._update_menu_state()

    def _cancel_interaction_timers(self) -> None:
        for name in ("_resize_after_id", "_scroll_after_id"):
            token = getattr(self, name)
            if token is not None:
                self._cleanup(
                    lambda token=token: self.root.after_cancel(token),
                    "cancel interaction timer",
                )
                setattr(self, name, None)
        self._resizing = self._scrolling = False

    def _prepare_analysis(self, config: IMMPlayerConfig) -> None:
        """Return to the unstarted state without initializing the tracker."""
        self._cancel_interaction_timers()
        if self._settings_dialog is not None:
            dialog = self._settings_dialog
            self._settings_dialog = None
            self._cleanup(dialog.close, "close settings")
        if self.plot_view is not None:
            plot_view = self.plot_view
            self.plot_view = None
            self._cleanup(plot_view.destroy, "destroy plot")
        self.store = None
        self._error = None
        self._analysis_active = False
        self._update_menu_state()
        self.config = config
        self.controls.set_data_file(config.data_file)
        self.controls.clear_display_state()
        self.controls.set_analysis_active(False)
        self.placeholder.configure(text=self._translate(INITIAL_PLACEHOLDER_TEXT))
        self.placeholder.pack(fill="both", expand=True)

    def _load_session(
        self, config: IMMPlayerConfig, *, show_error: bool = True
    ) -> bool:
        try:
            store = IMMPlaybackStore(config)
        except Exception as error:
            LOGGER.exception("Cannot initialize IMM session: config=%r", config)
            if show_error:
                self._report_callback_exception(type(error), error, error.__traceback__)
            return False

        previous_view = self.plot_view
        if previous_view is not None:
            previous_view.destroy()
        self.store = store
        self.config = config
        self.controls.set_data_file(config.data_file)
        self.controls.clear_display_state()
        self.controls.set_analysis_active(True)
        self._analysis_active = True
        self._update_menu_state()
        self.placeholder.pack_forget()
        self.plot_view = IMMPlotView(
            self.plot_host,
            store=store,
            initial_state=None,
            on_stage_changed=self._show_stage,
            on_settings_visibility_change=self.set_settings_visible,
            settings_visible=self.settings_visible,
            on_error=lambda error: self._report_callback_exception(
                type(error), error, error.__traceback__
            ),
            on_playback_change=self._update_menu_state,
            metric_y_scale=self.metric_y_scale_var.get(),
        )
        self.plot_view.set_coordinate_display_mode(
            self.coordinate_display_mode_var.get()
        )
        self.plot_view.pack(fill="both", expand=True)
        self._sync_interaction_suspension()
        self._update_menu_state()
        return True

    def _show_stage(self, state) -> None:
        if state is None:
            self.controls.clear_display_state()
            return
        self.controls.show_display_state(
            state, coordinate_display_mode=self.coordinate_display_mode_var.get()
        )

    def start_analysis(self) -> None:
        """Show preparation feedback before loading the initial N = 0 view."""
        if not self._closing and not self._analysis_active:
            try:
                self._prepare_analysis(self.config)
                LOGGER.info("Starting IMM analysis: config=%r", self.config)
                self._analysis_active = True
                self._update_menu_state()
                self.controls.set_analysis_active(True)
                self.placeholder.configure(text=self._translate("Preparing analysis …"))
                self.root.update_idletasks()
                if not self._load_session(self.config):
                    self._prepare_analysis(self.config)
            except Exception:
                self._report_callback_exception(*sys.exc_info())

    def open_csv(self, data_file: Path | None = None) -> None:
        """Select a CSV and return to the unstarted analysis state."""
        if self._closing or self._analysis_active:
            return
        if data_file is None:
            self.controls.choose_file()
            return
        self._prepare_analysis(replace(self.config, data_file=data_file))

    def reload_session(self) -> None:
        """Discard any displayed session and return to the unstarted state."""
        if not self._closing:
            self._prepare_analysis(self.config)

    def toggle_settings(self) -> None:
        """Toggle the sidebar from the View menu."""
        self.set_settings_visible(not self.settings_visible)

    def set_settings_visible(self, visible: bool) -> None:
        """Synchronize sidebar visibility with menu and embedded controls."""
        self.settings_visible = bool(visible)
        self.settings_visible_var.set(self.settings_visible)
        if self.settings_visible:
            self.controls.grid()
        else:
            self.controls.grid_remove()
        if self.plot_view is not None:
            self.plot_view.set_settings_visible(self.settings_visible)

    def reset_plot_view(self) -> None:
        """Reset only the route viewport, without restarting the tracker."""
        if self.plot_view is not None:
            self.plot_view.reset_view()

    def set_coordinate_display_mode(self, mode: str) -> None:
        """Change plot units without restarting the IMM session."""
        if mode not in {"m", "km"}:
            raise ValueError("Coordinate display must be 'm' or 'km'.")
        self.coordinate_display_mode_var.set(mode)
        if self.plot_view is not None:
            self.plot_view.set_coordinate_display_mode(mode)
            if self.plot_view.current_state is not None:
                self._show_stage(self.plot_view.current_state)

    def set_metric_y_scale(self, scale: str) -> None:
        """Change metric presentation without restarting the IMM session."""
        scale = validate_metric_y_scale(scale)
        self.metric_y_scale_var.set(scale)
        if self.plot_view is not None:
            self.plot_view.set_metric_y_scale(scale)

    def handle_key(self, event):
        """Route Predictor-style playback shortcuts outside editable controls."""
        if self._closing or self._error is not None or self.plot_view is None:
            return None
        if event.widget is self.plot_view.canvas.get_tk_widget():
            return None  # The Matplotlib canvas handles its own keyboard events.
        if event.widget.winfo_class() in {
            "Entry",
            "TEntry",
            "Text",
            "Spinbox",
            "TSpinbox",
            "TCombobox",
            "Button",
            "TButton",
            "Checkbutton",
            "TCheckbutton",
            "TRadiobutton",
        }:
            return None
        if self.plot_view.handle_key(event.keysym.lower()):
            return "break"
        return None

    def show_settings(self) -> None:
        """Open analysis setup only while the session is inactive."""
        if self._closing or self._analysis_active:
            return
        self._open_settings_dialog(plot_only=False)

    def show_plot_settings(self) -> None:
        """Keep visual options available without changing analysis settings."""
        if not self._closing:
            self._open_settings_dialog(plot_only=True)

    def _open_settings_dialog(self, *, plot_only: bool) -> None:
        attribute = "_plot_settings_dialog" if plot_only else "_settings_dialog"
        dialog = getattr(self, attribute)
        if dialog is not None and dialog.window.winfo_exists():
            dialog.window.lift()
            dialog.window.focus_set()
            return
        config = self.config
        if plot_only and self.plot_view is not None:
            config = replace(
                config, show_recorded_trajectory=self.plot_view.show_reference_var.get()
            )
        dialog = PlaybackSettingsDialog(
            self.root,
            config,
            self._apply_plot_settings if plot_only else self._apply_settings,
            plot_only=plot_only,
        )
        setattr(self, attribute, dialog)

    def _apply_plot_settings(self, config: IMMPlayerConfig) -> bool:
        """Commit visual fields only, even if the analysis changed since opening."""
        return self._apply_settings(
            replace(
                self.config,
                **{name: getattr(config, name) for name in PLOT_DISPLAY_OPTIONS},
                posterior_representation=config.posterior_representation,
                prediction_region_style=config.prediction_region_style,
                follow_ship_view_span_meters=config.follow_ship_view_span_meters,
                metric_window_width=config.metric_window_width,
                playback_interval_ms=config.playback_interval_ms,
            )
        )

    def _apply_settings(self, config: IMMPlayerConfig) -> bool:
        if self._closing:
            return False
        previous_session_config = replace(
            config,
            **{name: getattr(self.config, name) for name in PLOT_DISPLAY_OPTIONS},
            posterior_representation=self.config.posterior_representation,
            prediction_region_style=self.config.prediction_region_style,
            follow_ship_view_span_meters=self.config.follow_ship_view_span_meters,
            metric_window_width=self.config.metric_window_width,
            playback_interval_ms=self.config.playback_interval_ms,
        )
        if previous_session_config == self.config:
            span_changed = (
                config.follow_ship_view_span_meters
                != self.config.follow_ship_view_span_meters
            )
            interval_changed = (
                config.playback_interval_ms != self.config.playback_interval_ms
            )
            self.config = config
            if self.store is not None:
                self.store.config = config
            if self.plot_view is not None:
                visible = (
                    config.show_recorded_trajectory and self.store.reference is not None
                )
                self.plot_view.show_reference_var.set(visible)
                if span_changed:
                    self.plot_view._follow_ship_view_needs_focus = True
                self.plot_view._draw()
                if interval_changed:
                    self.plot_view._schedule_next_step()
        else:
            if self._analysis_active:
                return False
            self._prepare_analysis(config)
        return True

    def show_help(self) -> None:
        """Open or focus the persistent non-modal help window."""
        if self._closing:
            return
        if self._help_window is not None and self._help_window.winfo_exists():
            self._help_window.lift()
            self._help_window.focus_set()
            return
        self._help_window = IMMHelpWindow(self.root, on_close=self._help_closed)

    def _help_closed(self) -> None:
        self._help_window = None

    def _report_callback_exception(self, exception_type, error, traceback):
        state = getattr(self.plot_view, "current_state", None)
        stage = getattr(state, "stage", None)
        LOGGER.error(
            "IMM callback failed: N=%s config=%r",
            getattr(stage, "observation_count", None),
            self.config,
            exc_info=(exception_type, error, traceback),
        )
        if self._closing or self._handling_error or self._error is not None:
            return
        self._handling_error = True
        self._error = f"{exception_type.__name__}: {error}"
        self._analysis_active = False
        try:
            if self.plot_view is not None:
                self._cleanup(self.plot_view.disable_navigation, "stop failed playback")
            self.controls.set_analysis_active(False)
            self._update_menu_state()
            messagebox.showerror(
                self._translate("Analysis failed"),
                self._translate(self._error)
                + "\n"
                + self._translate("Start a new analysis to continue."),
                parent=self.root,
            )
        except Exception:
            LOGGER.exception("IMM error recovery failed")
        finally:
            self._handling_error = False

    def _cleanup(self, action, description):
        try:
            action()
        except Exception:
            LOGGER.exception("IMM cleanup failed: %s", description)

    def close(self) -> None:
        """Stop playback and close all local Tk resources."""
        if self._closing:
            return
        self._closing = True
        self._cancel_interaction_timers()
        if self._help_window is not None:
            self._cleanup(
                lambda: (
                    self._help_window.close()
                    if self._help_window.winfo_exists()
                    else None
                ),
                "close help",
            )
        for dialog in (self._settings_dialog, self._plot_settings_dialog):
            if dialog is not None:
                self._cleanup(
                    lambda dialog=dialog: (
                        dialog.close() if dialog.window.winfo_exists() else None
                    ),
                    "close settings",
                )
        if self.plot_view is not None:
            plot_view = self.plot_view
            self.plot_view = None
            self._cleanup(plot_view.destroy, "destroy plot")
        self._cleanup(self.root.destroy, "destroy main window")
