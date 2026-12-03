"""Tk dialogs for IMM Predictor settings and help."""

from __future__ import annotations

import tkinter as tk
from dataclasses import replace
from tkinter import messagebox, ttk

from bayesian_predictor.localization import localize_widgets, translate, translate_for

from bayestraj.numeric_validation import validate_positive_finite
from bayestraj.validation.runtime_plotting import METRIC_CURVES, METRIC_DISPLAY_FIELDS

from .player import (
    PLOT_DISPLAY_OPTIONS,
    POSTERIOR_REPRESENTATION_LABELS,
    PREDICTION_REGION_STYLE_LABELS,
    IMMPlayerConfig,
)
from .view import CONTROL_BACKGROUND, FONT, TEXT_COLOR, create_button


class PlaybackSettingsDialog:
    """Edit local drafts without blocking the main window."""

    def __init__(
        self, parent, config: IMMPlayerConfig, on_apply, *, plot_only=False
    ) -> None:
        self.window = tk.Toplevel(parent)
        self.window.withdraw()
        self._closed = False
        self._plot_only = plot_only
        self.window.title("Plot display" if plot_only else "Analysis setup")
        self.window.configure(bg=CONTROL_BACKGROUND)
        self.window.transient(parent)
        self._config = config
        self._on_apply = on_apply
        self._variables = {
            "prediction_sample_count": tk.StringVar(
                self.window, value=str(config.prediction_sample_count)
            ),
            "forecast_seed": tk.StringVar(self.window, value=str(config.forecast_seed)),
            **{
                name: tk.BooleanVar(self.window, value=getattr(config, name))
                for name in PLOT_DISPLAY_OPTIONS
            },
            "start_index": tk.StringVar(self.window, value=str(config.start_index)),
            "position_noise_std_m": tk.StringVar(
                self.window, value=f"{config.position_noise_std_m:g}"
            ),
            "position_noise_seed": tk.StringVar(
                self.window, value=str(config.position_noise_seed)
            ),
            "measurement_noise_std_m": tk.StringVar(
                self.window, value=f"{config.measurement_noise_std_m:g}"
            ),
            "prediction_region_style": tk.StringVar(
                self.window,
                value=PREDICTION_REGION_STYLE_LABELS[config.prediction_region_style],
            ),
            "posterior_representation": tk.StringVar(
                self.window, value=config.posterior_representation
            ),
            "prediction_count": tk.StringVar(
                self.window, value=str(config.prediction_count)
            ),
            "playback_interval_seconds": tk.StringVar(
                self.window, value=f"{config.playback_interval_ms / 1000:g}"
            ),
            "follow_ship_view_span_meters": tk.StringVar(
                self.window, value=f"{config.follow_ship_view_span_meters:g}"
            ),
            "metric_window_width": tk.StringVar(
                self.window, value=f"{config.metric_window_width:g}"
            ),
        }
        self._build()
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Escape>", lambda _: self.close())
        localize_widgets(self.window)
        self.window.update_idletasks()
        width = (
            max(430, self.window.winfo_reqwidth())
            if plot_only
            else min(560, max(400, parent.winfo_screenwidth() - 80))
        )
        height = (
            max(360, self.window.winfo_reqheight())
            if plot_only
            else min(
                max(320, self._content.winfo_reqheight() + 100),
                max(320, parent.winfo_screenheight() - 120),
            )
        )
        left = max(0, parent.winfo_rootx() + (parent.winfo_width() - width) // 2)
        top = max(0, parent.winfo_rooty() + (parent.winfo_height() - height) // 2)
        self.window.geometry(f"{width}x{height}+{left}+{top}")
        if plot_only:
            self.window.resizable(False, False)
        else:
            self.window.minsize(min(520, width), min(320, height))
        self.window.deiconify()

    def _build(self) -> None:
        if self._plot_only:
            self._build_plot_display()
            return
        self.window.columnconfigure(0, weight=1)
        self.window.rowconfigure(1, weight=1)
        tk.Label(
            self.window,
            text="Apply updates these settings.\n"
            "A running analysis remains unchanged until \u201cStart analysis\u201d.",
            font=FONT,
            bg=CONTROL_BACKGROUND,
            fg=TEXT_COLOR,
            justify="left",
            padx=14,
            pady=12,
        ).grid(row=0, column=0, sticky="ew")
        form = tk.Frame(self.window, bg=CONTROL_BACKGROUND)
        form.grid(row=1, column=0, sticky="nsew")
        canvas = tk.Canvas(form, bg=CONTROL_BACKGROUND, highlightthickness=0)
        scrollbar = tk.Scrollbar(form, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        self._content = tk.Frame(canvas, bg=CONTROL_BACKGROUND, padx=12, pady=12)
        window = canvas.create_window((0, 0), window=self._content, anchor="nw")
        self._content.bind(
            "<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.bind(
            "<Configure>", lambda event: canvas.itemconfigure(window, width=event.width)
        )
        frame = tk.LabelFrame(
            self._content,
            text="Analysis setup",
            font=FONT,
            bg=CONTROL_BACKGROUND,
            fg=TEXT_COLOR,
            padx=10,
            pady=8,
        )
        frame.pack(fill="x", pady=(0, 8))
        frame.columnconfigure(1, weight=1)
        labels = (
            ("Start index (from 0)", "start_index"),
            ("Position measurement std. [m]", "measurement_noise_std_m"),
            ("Additional position noise [m]", "position_noise_std_m"),
            ("Position-noise seed", "position_noise_seed"),
            ("Forecast steps (0 = off)", "prediction_count"),
            ("Future trajectories (0 = off)", "prediction_sample_count"),
            ("Trajectory-sampling seed", "forecast_seed"),
        )
        for row, (label, name) in enumerate(labels):
            tk.Label(
                frame,
                text=label,
                bg=CONTROL_BACKGROUND,
                fg=TEXT_COLOR,
                font=FONT,
            ).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=(6, 0))
            ttk.Entry(
                frame,
                textvariable=self._variables[name],
                width=16,
                style="IMMPredictor.TEntry",
            ).grid(row=row, column=1, sticky="ew", pady=(6, 0))

        def scroll(event):
            if canvas.yview() == (0.0, 1.0):
                return None
            direction = -1 if getattr(event, "num", None) == 4 or event.delta > 0 else 1
            canvas.yview_scroll(direction, "units")
            return "break"

        widgets = [canvas]
        while widgets:
            widget = widgets.pop()
            for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                widget.bind(event, scroll)
            widgets.extend(widget.winfo_children())
        buttons = tk.Frame(self.window, bg=CONTROL_BACKGROUND, padx=14, pady=12)
        buttons.grid(row=2, column=0, sticky="ew")
        create_button(buttons, "Apply", self.apply).pack(side="right", padx=(8, 0))
        create_button(buttons, "Cancel", self.close).pack(side="right")

    def _build_plot_display(self) -> None:
        tk.Label(
            self.window,
            text="Changes are applied only after selecting Apply.",
            font=FONT,
            bg=CONTROL_BACKGROUND,
            fg=TEXT_COLOR,
            anchor="w",
            padx=14,
            pady=12,
        ).pack(fill="x")
        body = tk.Frame(self.window, bg=CONTROL_BACKGROUND, padx=14, pady=4)
        body.pack(fill="both", expand=True)
        left = tk.Frame(body, bg=CONTROL_BACKGROUND)
        left.grid(row=0, column=0, sticky="nw", padx=(0, 18))
        right = tk.Frame(body, bg=CONTROL_BACKGROUND)
        right.grid(row=0, column=1, sticky="nw")

        def group(parent, title):
            frame = tk.LabelFrame(
                parent,
                text=title,
                font=FONT,
                bg=CONTROL_BACKGROUND,
                fg=TEXT_COLOR,
                padx=8,
                pady=4,
            )
            frame.pack(fill="x", pady=(0, 10))
            return frame

        def checkbox(parent, name):
            tk.Checkbutton(
                parent,
                text=PLOT_DISPLAY_OPTIONS[name],
                variable=self._variables[name],
                bg=CONTROL_BACKGROUND,
                activebackground=CONTROL_BACKGROUND,
                fg=TEXT_COLOR,
                font=FONT,
                anchor="w",
            ).pack(fill="x", pady=3)

        def number_entry(parent, label, name):
            row = tk.Frame(parent, bg=CONTROL_BACKGROUND)
            row.pack(fill="x", pady=(8, 3))
            tk.Label(
                row, text=label, bg=CONTROL_BACKGROUND, fg=TEXT_COLOR, font=FONT
            ).pack(side="left")
            ttk.Entry(
                row,
                textvariable=self._variables[name],
                width=10,
                style="IMMPredictor.TEntry",
            ).pack(side="right", padx=(8, 0))

        groups = {
            "General": ("show_legend",),
            "Trajectory": (
                "show_recorded_trajectory",
                "show_reference_points",
                "show_imm_track",
                "show_current_position",
            ),
            "Forecast": (
                "show_sample_trajectories",
                "show_forecast_median",
                "show_forecast_mean",
                "show_forecast_points",
            ),
            "Prediction uncertainty": (
                "show_prediction_region_50",
                "show_prediction_region_90",
                "show_prediction_region_99",
            ),
        }
        frames = {}
        for title, names in groups.items():
            frames[title] = group(left, title)
            for name in names:
                checkbox(frames[title], name)
        number_entry(
            frames["Trajectory"],
            "Follow-ship view span [m]",
            "follow_ship_view_span_meters",
        )
        ttk.Combobox(
            frames["Prediction uncertainty"],
            textvariable=self._variables["prediction_region_style"],
            values=tuple(PREDICTION_REGION_STYLE_LABELS.values()),
            state="readonly",
            width=30,
        ).pack(fill="x", pady=(8, 3))
        posterior_section = group(right, "Posterior representation")
        for representation, label in POSTERIOR_REPRESENTATION_LABELS.items():
            tk.Radiobutton(
                posterior_section,
                text=label,
                value=representation,
                variable=self._variables["posterior_representation"],
                bg=CONTROL_BACKGROUND,
                activebackground=CONTROL_BACKGROUND,
                fg=TEXT_COLOR,
                font=FONT,
                anchor="w",
            ).pack(fill="x", pady=3)
        metric_section = group(right, "Metric selection")
        self._metric_selector = ttk.Combobox(
            metric_section,
            values=[METRIC_CURVES[field][1] for field in METRIC_DISPLAY_FIELDS],
            state="readonly",
        )
        self._metric_selector.current(
            next(
                (
                    index
                    for index, field in enumerate(METRIC_DISPLAY_FIELDS)
                    if self._variables[field].get()
                ),
                0,
            )
        )
        self._metric_selector.pack(fill="x", pady=3)

        def select_metric(_event):
            selected = self._metric_selector.current()
            for index, field in enumerate(METRIC_DISPLAY_FIELDS):
                self._variables[field].set(index == selected)

        self._metric_selector.bind("<<ComboboxSelected>>", select_metric)
        time_axis = group(right, "Metric time axis")
        checkbox(time_axis, "follow_metric_time")
        number_entry(time_axis, "Window width [s]", "metric_window_width")
        number_entry(
            group(right, "Playback"),
            "Playback interval [s]",
            "playback_interval_seconds",
        )
        actions = tk.Frame(self.window, bg=CONTROL_BACKGROUND, padx=14, pady=12)
        actions.pack(fill="x")
        create_button(actions, "Apply", self.apply, width=12).pack(
            side="right", padx=(8, 0)
        )
        create_button(actions, "Cancel", self.close, width=12).pack(side="right")

    def apply(self) -> None:
        """Parse every field before handing one fresh configuration to the app."""
        if self._closed:
            return
        try:
            if self._plot_only:
                values = dict(
                    **{
                        name: self._variables[name].get()
                        for name in PLOT_DISPLAY_OPTIONS
                    },
                    prediction_region_style=next(
                        key
                        for key, label in PREDICTION_REGION_STYLE_LABELS.items()
                        if label
                        == translate(
                            self._variables["prediction_region_style"].get(), "en"
                        )
                    ),
                    posterior_representation=self._variables[
                        "posterior_representation"
                    ].get(),
                    follow_ship_view_span_meters=float(
                        self._variables["follow_ship_view_span_meters"].get()
                    ),
                    metric_window_width=float(
                        self._variables["metric_window_width"].get()
                    ),
                    playback_interval_ms=round(
                        validate_positive_finite(
                            "Playback interval",
                            self._variables["playback_interval_seconds"].get(),
                        )
                        * 1000
                    ),
                )
            else:
                values = dict(
                    start_index=int(self._variables["start_index"].get()),
                    position_noise_std_m=float(
                        self._variables["position_noise_std_m"].get()
                    ),
                    position_noise_seed=int(
                        self._variables["position_noise_seed"].get()
                    ),
                    measurement_noise_std_m=float(
                        self._variables["measurement_noise_std_m"].get()
                    ),
                    prediction_count=int(self._variables["prediction_count"].get()),
                    prediction_sample_count=int(
                        self._variables["prediction_sample_count"].get()
                    ),
                    forecast_seed=int(self._variables["forecast_seed"].get()),
                )
            config = replace(self._config, **values)
            applied = self._on_apply(config)
        except (TypeError, ValueError) as error:
            messagebox.showerror(
                translate_for(self.window, "Check settings"),
                translate_for(self.window, str(error)),
                parent=self.window,
            )
            return
        if applied:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.window.destroy()


IMM_HELP_SECTIONS = (
    (
        "Keyboard shortcuts",
        (
            ("Space", "Start or pause plot playback after starting analysis"),
            (
                "\u2190 / \u2192",
                "Move one radar cycle backward or forward; pause playback",
            ),
            ("Toolbar", "Pan, zoom, or reset the plot view"),
        ),
    ),
    (
        "Menu",
        (
            (
                "File \u2192 Open CSV",
                "Select time,x,y positions in meters, raw BR24 radar cycles, or associated Cartesian fixes with cov_xx, cov_xy, cov_yy",
            ),
            ("File \u2192 Exit", "Exit IMM Predictor"),
            (
                "View",
                "Show or hide settings, choose units, or open plot options; pause playback first",
            ),
            (
                "Settings",
                "Configure analysis setup; locked until the active analysis is cancelled",
            ),
            ("Help", "Open this help window"),
            (
                "Language",
                "Switch between English and German without restarting the analysis",
            ),
        ),
    ),
    (
        "Controls",
        (
            (
                "Start analysis",
                "Load the selected CSV and show the N = 0 reference preview",
            ),
            (
                "Cancel analysis",
                "Stop the active analysis, clear displayed values, and unlock settings",
            ),
            (
                "Follow ship",
                "Center the plot on the current IMM position while retaining manual zoom",
            ),
            (
                "N slider",
                "N counts input steps from the selected start: local positions, raw radar cycles or supplied associated fixes. Each step refreshes the forecast",
            ),
            (
                "Display group",
                "With Show settings enabled, switch between Motion state (three current-state marginals) and Forecast uncertainty (future model probabilities and position uncertainty, not inferred noise parameters). Hide settings to show both groups side by side; showing settings again restores the selected group",
            ),
            (
                "Motion state",
                "Weighted CV/CTRV/CA posterior mixture, using the same local Gaussian state conversions as MATLAB output fusion but keeping the model components separate. Available from N = 1; each cycle and its model probabilities are cached",
            ),
            (
                "Posterior density",
                "The shared legend appears only in the Speed posterior plot. Each blue curve sums continuous model densities with their current probabilities; it can have several peaks. Discrete probability components are omitted, so the displayed curve can integrate to less than one. This remains an IMM filter approximation, not an exact nonlinear posterior. Headings use one local angle branch; Gaussian tails are not truncated, so negative speeds or angles outside the usual range can appear",
            ),
            (
                "Fixed values",
                "Zero-variance model components are not given artificial noise. CV assumes exactly zero turn rate. Point-mass labels and markers are hidden. If no continuous density exists, the plot lists the fixed values. All components remain included in the calculations",
            ),
            (
                "Gaussian approximation",
                "Fallback for older local IMM backends exposing only a fused mean and covariance; it is labelled separately and cannot retain multiple model peaks",
            ),
            (
                "IMM state estimate",
                "Sidebar speed, heading and turn rate come from the fused IMM state, matching MATLAB output fusion. These values can differ from the medians of the mixture shown in the motion plots. No estimated-position field or inferred noise parameters are shown",
            ),
            (
                "N = 0",
                "Preview only; reference-state, IMM-state-estimate and evaluation values are not displayed",
            ),
            (
                "Analysis errors",
                "Playback stops and settings unlock after an error. Start a new analysis; a possibly partially updated filter is never retried",
            ),
            (
                "Diagnostics",
                "Error details are printed to the launching terminal. No diagnostic log files are created",
            ),
        ),
    ),
    (
        "Analysis setup",
        (
            (
                "Start index",
                "First input step, counting from 0; initializes from its position, associated fix or the first detection of a raw radar cycle",
            ),
            (
                "Position measurement std.",
                "Measurement standard deviation per x/y axis for time,x,y input only. Default 0 treats positions as exact; a numerical variance of 1e-12 m^2 keeps matrix operations stable. This is a supplied uncertainty, not an inferred parameter. BR24 input always retains its supplied covariances",
            ),
            (
                "Additional position noise",
                "Extra Gaussian noise per position axis in meters; 0 keeps input positions unchanged. Nominal measurement uncertainties and reference values stay unchanged",
            ),
            (
                "Position-noise seed",
                "Seed for reproducible additional position noise",
            ),
            (
                "Forecast steps",
                "Number of future input timestamps to predict; 0 disables forecasts and forecast metrics",
            ),
            ("Future trajectories", "Number of sampled IMM paths; 0 disables sampling"),
            (
                "Trajectory-sampling seed",
                "Seed for reproducible paths at each radar cycle; does not alter the analytic forecast",
            ),
        ),
    ),
    (
        "State displays",
        (
            (
                "Reference state",
                "Supplied ground-truth position and motion, when available. For time,x,y input without ground_truth_x/y, the unperturbed recorded positions form the reference; they are not independent ground truth. Time is elapsed since the selected input origin",
            ),
            (
                "Reference motion",
                "Optional ground_truth_velocity [m/s], ground_truth_yaw [rad] and ground_truth_turn_rate [rad/s] take priority independently, including zero. Position CSVs also accept speed/velocity, theta/yaw and omega/turn_rate. Missing motion quantities are derived and marked (derived); invalid supplied values are reported",
            ),
            (
                "Derived direction",
                "Without yaw, Heading is the movement course from consecutive positions, not vessel orientation. It is unavailable at rest. Speed/course need two positions; course-change rate needs three",
            ),
            (
                "Reference turn rate",
                "Use supplied rates, otherwise wrapped yaw differences, or course differences if yaw is absent, over the actual preceding time interval. Shown in degrees/s with (derived); unavailable values show a dash",
            ),
            (
                "IMM state estimate",
                "The current CV/CTRV/CA states are converted to common CTRV coordinates and combined with their model probabilities, as in MATLAB. Sidebar values use this cached fused state, without sampling. Heading is displayed in [-180, 180) degrees",
            ),
            (
                "Reference boundary",
                "Ground truth is used only for display and evaluation, never for radar association, filtering or forecasts",
            ),
            (
                "Missing values",
                "A dash means no value is available, including absent reference labels or disabled forecast metrics",
            ),
        ),
    ),
    (
        "Evaluation metrics",
        (
            (
                "Forecast ADE (mean)",
                "Mean 2D position error of the fused IMM mean across the current forecast steps in meters; lower is better",
            ),
            (
                "Forecast FDE (mean)",
                "Position error of the fused IMM mean at the final forecast step in meters; lower is better",
            ),
            (
                "Forecast RMSE (mean)",
                "Root mean squared 2D position error of the fused IMM mean across the current forecast steps in meters; lower is better",
            ),
            (
                "Forecast Energy Score",
                "Energy Score of the joint 2D Gaussian moment approximation to latent forecast positions; lower is better.",
            ),
            (
                "NLPD",
                "Mean negative log density of future reference positions under a joint 2D Gaussian approximation to the latent forecast. Uses the predictive mean and full covariance, without additional sensor noise; lower is better. Unavailable without a forecast or future reference positions.",
            ),
            (
                "Joint 50% coverage",
                "Cumulative share of evaluated future positions inside per-step 2D 50% Gaussian moment ellipses, shown as percentage and count; not whole-path coverage.",
            ),
            (
                "Joint 90% coverage",
                "Cumulative share of evaluated future positions inside per-step 2D 90% Gaussian moment ellipses, shown as percentage and count; not whole-path coverage.",
            ),
            (
                "Fit + forecast time",
                "Wall-clock time for inference or filter updates plus forecast generation, matching fit_runtime_seconds in evaluation CSVs. Excludes display-only sampling, summaries, metrics, dataset loading, result export and drawing. Cached results retain their original time.",
            ),
        ),
    ),
    (
        "Measurements / association",
        (
            (
                "Status",
                "Position from CSV for time,x,y input. Initial measurement for the first BR24 fix; Measurement from CSV for later supplied associations; Associated for raw-radar selections; Prediction only when no detection is accepted",
            ),
            (
                "Step / cycle",
                "Original radar-cycle counter or sorted position-row number; can differ from N when the start index is not 0. Plain position CSVs have no radar detection IDs or NIS",
            ),
            ("Detection ID", "Detection selected within the current radar cycle"),
            (
                "NIS",
                "Normalized innovation squared: position discrepancy relative to predicted measurement uncertainty; not computed for initialization or supplied CSV associations",
            ),
            (
                "cov_xx / cov_xy / cov_yy",
                "Cartesian measurement covariance entries in square meters, not forecast covariance",
            ),
        ),
    ),
    (
        "Plot display and uncertainty",
        (
            (
                "Playback interval",
                "Pause playback, then use View → Plot display → Playback to change the wait between steps. Smaller values play faster; computation can take longer.",
            ),
            (
                "Metrics",
                "Choose one metric above the trajectory. Click the diagram to select the nearest evaluated forecast origin. Follow metric time is off by default.",
            ),
            (
                "Apply / Cancel",
                "Apply commits the local display changes; Cancel discards unapplied edits. The non-modal editor keeps playback accessible",
            ),
            (
                "Display layers",
                "Toggle the legend, reference trajectory, observations through N, current position, sampled paths, forecast median and mean. The blue history shows the filtered IMM positions",
            ),
            (
                "Forecast (median)",
                "Dashed red coordinate-wise median of each future CV/CTRV/CA position mixture, independent of the displayed path count; off by default. For a fused Gaussian-only backend, median equals mean",
            ),
            (
                "Forecast (mean)",
                "Solid red fused IMM mean from the original backend; on by default. Mean and median can be shown together without restarting analysis",
            ),
            (
                "Prediction uncertainty",
                "Each forecast step has the same distinct color as in the Bayesian Predictor and an h=step label. Stronger shading marks 50%, lighter shading marks 90% / 99%, with solid / dashed / dotted contour outlines. Toggle each level separately or hide the regions.",
            ),
            (
                "Density regions",
                "Approximate Gaussian IMM position distributions. Horizon views pool future steps and are not simultaneous trajectory probability bands",
            ),
            (
                "Follow-ship view span",
                "Visible Y-axis range in meters for all views. The X-axis range adapts to the plot shape with equal spatial scale; subsequent manual zoom is retained.",
            ),
            (
                "Mode probabilities",
                "Forecast probabilities of the CV, CTRV and CA motion models",
            ),
            (
                "Forecast uncertainty",
                "Forecast position covariance components Pxx, Pxy and Pyy in square meters for each future position; Pxy can be negative. The trajectory plot shows the corresponding 50% and 90% ellipses",
            ),
            (
                "Sampled IMM trajectories",
                "Monte Carlo extension with uncertain posterior origins, model switches and process noise. Sample moments need not match the analytic IMM forecast exactly",
            ),
            (
                "Forecast summaries / metrics",
                "ADE, FDE and RMSE always evaluate the cached fused IMM mean, matching scripts/model_evaluation/imm.py. Energy Score, Gaussian NLPD and coverage use the Gaussian mean and covariance. Student-t NLPD uses ν = 5 with the same mean and covariance. No score changes when forecast lines are hidden or the displayed path count changes",
            ),
            (
                "Metrics view",
                "Select Metrics below the plots for one score above the trajectory. Choose the score in Plot display. The curve uses a solid line without point markers; View → Metric Y axis selects linear (default) or symlog, including zero and negative scores.",
            ),
            (
                "Follow metric time",
                "On by default: a moving 60-second window follows the selected N. Adjust Window width in Plot display or disable following to show the full recording. Only computed forecasts are shown; the display never advances the tracker",
            ),
        ),
    ),
)


class IMMHelpWindow(tk.Toplevel):
    """Predictor-style non-modal help with aligned, scrollable sections."""

    def __init__(self, parent, *, on_close=None):
        super().__init__(parent)
        self._on_close = on_close
        self._closed = False
        self.withdraw()
        self.transient(parent)
        self.title("Help")
        self.configure(bg=CONTROL_BACKGROUND)
        self.resizable(False, False)
        main = tk.Frame(self, bg=CONTROL_BACKGROUND)
        main.pack(fill="both", expand=True)
        tk.Label(
            main,
            text="IMM Predictor",
            font=("Arial", 13, "bold"),
            bg=CONTROL_BACKGROUND,
            fg=TEXT_COLOR,
            anchor="w",
        ).pack(fill="x", padx=24, pady=(18, 12))
        form = tk.Frame(main, bg=CONTROL_BACKGROUND)
        form.pack(fill="both", expand=True, padx=24)
        canvas = self._canvas = tk.Canvas(
            form, bg=CONTROL_BACKGROUND, highlightthickness=0, width=600
        )
        scrollbar = tk.Scrollbar(form, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        body = self._body = tk.Frame(canvas, bg=CONTROL_BACKGROUND, padx=12, pady=12)
        window = canvas.create_window((0, 0), window=body, anchor="nw")
        body.bind(
            "<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.bind(
            "<Configure>", lambda event: canvas.itemconfigure(window, width=event.width)
        )
        for title, rows in IMM_HELP_SECTIONS:
            section = tk.LabelFrame(
                body,
                text=title,
                font=FONT,
                bg=CONTROL_BACKGROUND,
                fg=TEXT_COLOR,
                padx=12,
                pady=10,
            )
            section.pack(fill="x", pady=(0, 12))
            section.columnconfigure(1, weight=1)
            for row, (label, description) in enumerate(rows):
                tk.Label(
                    section,
                    text=label,
                    width=24,
                    font=("Arial", 10, "bold"),
                    bg=CONTROL_BACKGROUND,
                    fg=TEXT_COLOR,
                    anchor="nw",
                    justify="left",
                ).grid(row=row, column=0, sticky="nw", padx=(0, 20), pady=3)
                tk.Label(
                    section,
                    text=description,
                    font=FONT,
                    bg=CONTROL_BACKGROUND,
                    fg=TEXT_COLOR,
                    anchor="nw",
                    justify="left",
                    wraplength=300,
                ).grid(row=row, column=1, sticky="nw", pady=3)
        widgets = [canvas]
        while widgets:
            widget = widgets.pop()
            for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                widget.bind(event, self._scroll)
            widgets.extend(widget.winfo_children())
        actions = tk.Frame(main, bg=CONTROL_BACKGROUND)
        actions.pack(fill="x", padx=24, pady=(12, 18))
        create_button(actions, "OK", self.close, width=12).pack(anchor="e")
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda _: self.close())
        localize_widgets(self)
        self.update_idletasks()
        canvas.configure(
            height=min(body.winfo_reqheight(), int(self.winfo_screenheight() * 0.65))
        )
        self.update_idletasks()
        height = min(
            max(320, main.winfo_reqheight() + 16),
            max(320, self.winfo_screenheight() - 120),
        )
        self.geometry(f"660x{height}+0+0")
        self.deiconify()
        self.focus_set()

    def _scroll(self, event):
        if self._canvas.yview() == (0.0, 1.0):
            return None
        direction = -1 if getattr(event, "num", None) == 4 or event.delta > 0 else 1
        self._canvas.yview_scroll(direction, "units")
        return "break"

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._on_close is not None:
            self._on_close()
        self.destroy()
