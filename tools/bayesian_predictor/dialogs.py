"""Transactional editors for the explorer's advanced settings."""

import tkinter as tk
from tkinter import messagebox, ttk

from .controls import ScrollableForm, create_variables, populate_fields
from .localization import localize_widgets, translate_for
from .settings import (
    DATA_OPTION_FIELDS,
    LABELS,
    METRIC_DISPLAY_FIELDS,
    PLOT_DISPLAY_FIELDS,
    PREDICTION_REGION_STYLE_DISPLAY_LABELS,
    PREDICTION_REGION_STYLE_DISPLAY_OPTIONS,
    normalize_inference_method,
    validate_dialog_values,
)
from .view import CONTROL_BACKGROUND, FONT, TEXT_COLOR, create_styled_button

DIALOG_MINIMUM_HEIGHT = 320
DIALOG_SCREEN_MARGIN = 120
DIALOG_CONTENT_PADDING = 16
INFERENCE_DIALOG_WIDTH = 470
DATA_DIALOG_WIDTH = 560
WIDE_DIALOG_WIDTH = 650
PLOT_DISPLAY_WINDOW_WIDTH = 430
PLOT_DISPLAY_WINDOW_HEIGHT = 360
PREDICTION_REGION_SELECTOR_WIDTH = 30
PLOT_LAYER_GROUPS = (
    ("General", ("show_legend",)),
    (
        "Trajectory",
        (
            "show_reference_trajectory",
            "show_reference_points",
            "show_observed_trajectory",
            "show_current_position",
        ),
    ),
    (
        "Forecast",
        (
            "show_sample_trajectories",
            "connect_sample_trajectories",
            "show_median_forecast",
            "show_mean_forecast",
            "show_forecast_points",
        ),
    ),
    (
        "Prediction uncertainty",
        (
            "show_prediction_region_50",
            "show_prediction_region_90",
            "show_prediction_region_99",
        ),
    ),
)
PRIOR_FIELD_GROUPS = (
    (
        "Speed — half-normal distribution",
        ("speed_prior_upper_mps", "speed_prior_tail_probability"),
    ),
    ("Heading — uniform distribution (−180° to 180°)", ()),
    (
        "Turn rate — normal distribution around 0",
        (
            "turn_rate_prior_abs_rate_deg_s",
            "turn_rate_prior_tail_probability",
        ),
    ),
    (
        "Additional observation noise — exponential distribution",
        (
            "sigma_position_observation_prior_upper_m",
            "sigma_position_observation_prior_tail_probability",
        ),
    ),
    (
        "Speed process noise — exponential distribution",
        (
            "sigma_speed_process_prior_upper_mps",
            "sigma_speed_process_prior_tail_probability",
        ),
    ),
    (
        "Turn-rate process noise — exponential distribution",
        (
            "sigma_turn_rate_process_prior_upper_deg_s",
            "sigma_turn_rate_process_prior_tail_probability",
        ),
    ),
)


def prior_label_width():
    """Return one shared character width for every prior-field label."""
    return max(
        len(LABELS[field_name])
        for _title, field_names in PRIOR_FIELD_GROUPS
        for field_name in field_names
    )


def dialog_height_for_content(content_height, screen_height):
    """Fit a short editor to its content within the available screen height."""
    available_height = max(DIALOG_MINIMUM_HEIGHT, screen_height - DIALOG_SCREEN_MARGIN)
    return min(max(DIALOG_MINIMUM_HEIGHT, content_height), available_height)


def dialog_width_for_group(group, screen_width):
    """Keep concise inference forms narrower than data and prior editors."""
    preferred_width = {
        "smc": INFERENCE_DIALOG_WIDTH,
        "vi": INFERENCE_DIALOG_WIDTH,
        "mcmc": INFERENCE_DIALOG_WIDTH,
        "data": DATA_DIALOG_WIDTH,
        "priors": DATA_DIALOG_WIDTH,
    }.get(group, WIDE_DIALOG_WIDTH)
    return min(preferred_width, max(400, screen_width - 80))


def _plot_display_initial_values(values):
    """Translate internal prediction-style keys for the plot-display combobox."""
    initial_values = dict(values)
    prediction_region_style = initial_values.get("prediction_region_style")
    initial_values["prediction_region_style"] = (
        PREDICTION_REGION_STYLE_DISPLAY_LABELS.get(
            prediction_region_style,
            prediction_region_style,
        )
    )
    return initial_values


class PlotDisplayWindow(tk.Toplevel):
    """Non-modal editor that applies validated plot-display changes on demand."""

    def __init__(self, parent, panel, *, on_close=None):
        super().__init__(parent)
        self.withdraw()
        self.panel = panel
        self._on_close = on_close
        self._closed = False
        self.transient(parent)
        self.title("Plot display")
        self.configure(bg=CONTROL_BACKGROUND)
        self.resizable(False, False)
        self.variables = create_variables(
            self,
            _plot_display_initial_values(
                {key: panel.variables["data"][key].get() for key in PLOT_DISPLAY_FIELDS}
            ),
        )
        tk.Label(
            self,
            text="Changes are applied only after selecting Apply.",
            font=FONT,
            bg=CONTROL_BACKGROUND,
            fg=TEXT_COLOR,
            anchor="w",
            padx=14,
            pady=12,
        ).pack(fill="x")
        body = tk.Frame(self, bg=CONTROL_BACKGROUND, padx=14, pady=4)
        body.pack(fill="both", expand=True)
        layer_body = tk.Frame(body, bg=CONTROL_BACKGROUND)
        layer_body.grid(row=0, column=0, sticky="nw")
        layer_sections = {}
        for title, fields in PLOT_LAYER_GROUPS:
            section = tk.LabelFrame(
                layer_body,
                text=title,
                bg=CONTROL_BACKGROUND,
                fg=TEXT_COLOR,
                font=FONT,
                padx=10,
                pady=6,
            )
            section.pack(fill="x", pady=(0, 8))
            layer_sections[title] = section
            for key in fields:
                tk.Checkbutton(
                    section,
                    text=LABELS[key],
                    variable=self.variables[key],
                    bg=CONTROL_BACKGROUND,
                    activebackground=CONTROL_BACKGROUND,
                    fg=TEXT_COLOR,
                    font=FONT,
                    anchor="w",
                ).pack(fill="x", pady=2)
        metric_body = tk.Frame(body, bg=CONTROL_BACKGROUND, padx=18)
        metric_body.grid(row=0, column=1, sticky="nw")
        metric_section = tk.LabelFrame(
            metric_body,
            text="Metric selection",
            bg=CONTROL_BACKGROUND,
            fg=TEXT_COLOR,
            font=FONT,
            padx=10,
            pady=6,
        )
        metric_section.pack(fill="x", pady=(0, 12))
        self.metric_selector = ttk.Combobox(
            metric_section,
            state="readonly",
            values=[LABELS[key] for key in METRIC_DISPLAY_FIELDS],
            style="Predictor.TCombobox",
        )
        self.metric_selector.current(
            next(
                (
                    i
                    for i, key in enumerate(METRIC_DISPLAY_FIELDS)
                    if self.variables[key].get()
                ),
                0,
            )
        )
        self.metric_selector.pack(fill="x", pady=3)

        def select_metric(_event):
            selected = self.metric_selector.current()
            for index, key in enumerate(METRIC_DISPLAY_FIELDS):
                self.variables[key].set(index == selected)

        self.metric_selector.bind("<<ComboboxSelected>>", select_metric)
        time_section = tk.LabelFrame(
            metric_body,
            text="Metric time axis",
            bg=CONTROL_BACKGROUND,
            fg=TEXT_COLOR,
            font=FONT,
            padx=10,
            pady=6,
        )
        time_section.pack(fill="x", pady=(0, 12))
        tk.Checkbutton(
            time_section,
            text=LABELS["follow_metric_time"],
            variable=self.variables["follow_metric_time"],
            bg=CONTROL_BACKGROUND,
            activebackground=CONTROL_BACKGROUND,
            fg=TEXT_COLOR,
            font=FONT,
            anchor="w",
        ).pack(fill="x", pady=3)
        tk.Label(
            time_section,
            text=LABELS["metric_window_width"],
            bg=CONTROL_BACKGROUND,
            fg=TEXT_COLOR,
            font=FONT,
            anchor="w",
        ).pack(fill="x", pady=(6, 3))
        ttk.Entry(
            time_section,
            textvariable=self.variables["metric_window_width"],
            width=12,
            style="Predictor.TEntry",
        ).pack(anchor="w", pady=(0, 3))
        playback_section = tk.LabelFrame(
            metric_body,
            text="Playback",
            bg=CONTROL_BACKGROUND,
            fg=TEXT_COLOR,
            font=FONT,
            padx=10,
            pady=6,
        )
        playback_section.pack(fill="x", pady=(0, 12))
        tk.Label(
            playback_section,
            text=LABELS["playback_interval_seconds"],
            bg=CONTROL_BACKGROUND,
            fg=TEXT_COLOR,
            font=FONT,
            anchor="w",
        ).pack(fill="x", pady=(0, 3))
        ttk.Entry(
            playback_section,
            textvariable=self.variables["playback_interval_seconds"],
            width=12,
            style="Predictor.TEntry",
        ).pack(anchor="w", pady=(0, 3))
        region_style_row = tk.Frame(
            layer_sections["Prediction uncertainty"], bg=CONTROL_BACKGROUND
        )
        region_style_row.pack(fill="x", pady=(8, 3))
        tk.Label(
            region_style_row,
            text="Region style",
            font=FONT,
            bg=CONTROL_BACKGROUND,
            fg=TEXT_COLOR,
        ).pack(side="left")
        ttk.Combobox(
            region_style_row,
            textvariable=self.variables["prediction_region_style"],
            values=PREDICTION_REGION_STYLE_DISPLAY_OPTIONS,
            state="readonly",
            width=PREDICTION_REGION_SELECTOR_WIDTH,
            style="Predictor.TCombobox",
        ).pack(side="right")
        span_row = tk.Frame(layer_sections["Trajectory"], bg=CONTROL_BACKGROUND)
        span_row.pack(fill="x", pady=(8, 3))
        tk.Label(
            span_row,
            text=LABELS["follow_ship_view_span_m"],
            font=FONT,
            bg=CONTROL_BACKGROUND,
            fg=TEXT_COLOR,
        ).pack(side="left")
        ttk.Entry(
            span_row,
            textvariable=self.variables["follow_ship_view_span_m"],
            width=12,
            style="Predictor.TEntry",
        ).pack(side="right")
        actions = tk.Frame(self, bg=CONTROL_BACKGROUND, padx=14, pady=12)
        actions.pack(fill="x")
        create_styled_button(actions, text="Apply", width=12, command=self.apply).pack(
            side="right", padx=(8, 0)
        )
        create_styled_button(actions, text="Cancel", width=12, command=self.close).pack(
            side="right"
        )
        self.protocol("WM_DELETE_WINDOW", self.close)
        localize_widgets(self)
        self.update_idletasks()
        window_width = max(PLOT_DISPLAY_WINDOW_WIDTH, self.winfo_reqwidth())
        window_height = max(PLOT_DISPLAY_WINDOW_HEIGHT, self.winfo_reqheight())
        left = max(
            0,
            parent.winfo_rootx() + (parent.winfo_width() - window_width) // 2,
        )
        top = max(
            0,
            parent.winfo_rooty() + (parent.winfo_height() - window_height) // 2,
        )
        self.geometry(f"{window_width}x{window_height}+{left}+{top}")
        self.deiconify()

    def apply(self):
        """Validate and commit the local display draft without closing the editor."""
        try:
            values = validate_dialog_values(
                "plot",
                {key: variable.get() for key, variable in self.variables.items()},
            )
        except (TypeError, ValueError) as error:
            messagebox.showerror(
                translate_for(self, "Plot display"),
                translate_for(self, str(error)),
                parent=self,
            )
            return
        for key, value in values.items():
            if key == "prediction_region_style":
                value = PREDICTION_REGION_STYLE_DISPLAY_LABELS[value]
            self.panel.variables["data"][key].set(value)
        self.close()

    def close(self):
        """Discard the local display draft and close the editor."""
        if self._closed:
            return
        self._closed = True
        if self._on_close is not None:
            self._on_close()
        self.destroy()


class SettingsDialog(tk.Toplevel):
    """Edit a local draft; commit only validated values and never start inference."""

    def __init__(self, parent, panel, group):
        super().__init__(parent)
        self.withdraw()
        self.panel = panel
        self.group = group
        self.transient(parent)
        self.configure(bg=CONTROL_BACKGROUND)
        title = {
            "priors": "Priors",
            "data": "Analysis setup",
            "plot": "Plot display",
        }.get(group, f"Inference parameters — {group.upper()}")
        self.title(title)
        width = dialog_width_for_group(group, parent.winfo_screenwidth())
        self.columnconfigure(0, weight=1)
        form_row = 0 if group == "priors" else 1
        self.rowconfigure(form_row, weight=1)
        self._header = None
        if group != "priors":
            self._header = tk.Label(
                self,
                text="Apply updates these settings.\n"
                "A running analysis remains unchanged until “Start analysis”.",
                font=FONT,
                bg=CONTROL_BACKGROUND,
                fg=TEXT_COLOR,
                justify="left",
                wraplength=width - 50,
                padx=14,
                pady=12,
            )
            self._header.grid(row=0, column=0, sticky="ew")
        fields = panel.values()["data"] if group == "plot" else panel.values()[group]
        if group == "data":
            fields = {key: fields[key] for key in DATA_OPTION_FIELDS}
            method = normalize_inference_method(
                panel.values()["data"]["inference_method"]
            )
            if method not in {"vi", "mcmc"}:
                fields.pop("batch_observation_count")
        elif group == "plot":
            fields = {key: fields[key] for key in PLOT_DISPLAY_FIELDS}
        self.variables = create_variables(self, fields)
        self._form = ScrollableForm(self, width=max(360, width - 70))
        self._form.grid(row=form_row, column=0, sticky="nsew")
        if group == "data":
            data_section = tk.LabelFrame(
                self._form.body,
                text="Analysis setup",
                font=FONT,
                bg=CONTROL_BACKGROUND,
                fg=TEXT_COLOR,
                padx=10,
                pady=8,
            )
            data_section.pack(fill="x", pady=(0, 8))
            data_section.columnconfigure(1, weight=1)
            populate_fields(
                data_section,
                self.variables,
                choose_file=self.panel.choose_file,
            )
        elif group == "priors":
            label_width = prior_label_width()
            for title, field_names in PRIOR_FIELD_GROUPS:
                if not field_names:
                    tk.Label(
                        self._form.body,
                        text=title,
                        font=("Arial", 10, "bold"),
                        bg=CONTROL_BACKGROUND,
                        fg=TEXT_COLOR,
                        anchor="w",
                    ).pack(fill="x", pady=(0, 8), padx=4)
                    continue
                prior_section = tk.LabelFrame(
                    self._form.body,
                    text=title,
                    font=("Arial", 10, "bold"),
                    bg=CONTROL_BACKGROUND,
                    fg=TEXT_COLOR,
                    padx=10,
                    pady=8,
                )
                prior_section.pack(fill="x", pady=(0, 8))
                prior_section.columnconfigure(1, weight=1)
                populate_fields(
                    prior_section,
                    {name: self.variables[name] for name in field_names},
                    label_width=label_width,
                )
        else:
            populate_fields(self._form.body, self.variables)
        self._form.bind_mouse_wheel()
        self._actions = tk.Frame(self, bg=CONTROL_BACKGROUND, padx=14, pady=12)
        self._actions.grid(row=2, column=0, sticky="ew")
        create_styled_button(self._actions, text="Apply", command=self.apply).pack(
            side="right", padx=(8, 0)
        )
        create_styled_button(self._actions, text="Cancel", command=self.cancel).pack(
            side="right"
        )
        self.protocol("WM_DELETE_WINDOW", self.cancel)
        self.bind("<Escape>", lambda _: self.cancel())
        # Wait for mapping via an event, not a nested/blocking wait_visibility.
        self.bind("<Map>", self._on_map, add="+")
        localize_widgets(self)
        self.update_idletasks()
        content_height = (
            (self._header.winfo_reqheight() if self._header is not None else 0)
            + self._form.body.winfo_reqheight()
            + self._actions.winfo_reqheight()
            + DIALOG_CONTENT_PADDING
        )
        height = dialog_height_for_content(content_height, self.winfo_screenheight())
        left = max(0, parent.winfo_rootx() + (parent.winfo_width() - width) // 2)
        top = max(0, parent.winfo_rooty() + (parent.winfo_height() - height) // 2)
        self.geometry(f"{width}x{height}+{left}+{top}")
        self.minsize(min(520, width), min(DIALOG_MINIMUM_HEIGHT, height))
        self.deiconify()

    def _on_map(self, event):
        if event.widget is self:
            self.focus_set()

    def apply(self):
        """Validate this section before touching the shared form variables."""
        try:
            values = validate_dialog_values(
                self.group,
                {key: variable.get() for key, variable in self.variables.items()},
            )
        except (ValueError, TypeError) as error:
            messagebox.showerror(
                translate_for(self, "Check settings"),
                translate_for(self, str(error)),
                parent=self,
            )
            return
        target_group = "data" if self.group == "plot" else self.group
        for key, value in values.items():
            if self.group == "plot" and key == "prediction_region_style":
                value = PREDICTION_REGION_STYLE_DISPLAY_LABELS[value]
            self.panel.variables[target_group][key].set("" if value is None else value)
        self.cancel()

    def cancel(self):
        """Discard the draft and close the non-modal editor."""
        if self.grab_current() is self:
            self.grab_release()
        self.destroy()
