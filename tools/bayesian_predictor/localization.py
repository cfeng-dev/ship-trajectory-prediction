"""Presentation-only English/German translations shared by the Predictor GUIs."""

import re
from string import Formatter

from matplotlib.text import Text

TRANSLATIONS = {
    "Energy Score of the joint 2D Gaussian moment approximation to latent forecast positions; lower is better.": "Energy Score der gemeinsamen 2D-Gauß-Näherung der latenten Positionsprognose; kleiner ist besser.",
    "Cumulative share of evaluated future positions inside per-step 2D 50% Gaussian moment ellipses, shown as percentage and count; not whole-path coverage.": "Kumulativer Anteil ausgewerteter zukünftiger Positionen innerhalb zeitschrittweiser 2D-50%-Gauß-Ellipsen, als Prozentwert und Anzahl; keine Abdeckung vollständiger Pfade.",
    "Cumulative share of evaluated future positions inside per-step 2D 90% Gaussian moment ellipses, shown as percentage and count; not whole-path coverage.": "Kumulativer Anteil ausgewerteter zukünftiger Positionen innerhalb zeitschrittweiser 2D-90%-Gauß-Ellipsen, als Prozentwert und Anzahl; keine Abdeckung vollständiger Pfade.",
    "Per-step 2D Gaussian ellipses from the full forecast mean and covariance; the same regions are used for coverage scoring": "Zeitschrittweise 2D-Gauß-Ellipsen aus Mittelwert und vollständiger Kovarianz der Prognose; dieselben Regionen werden für die Abdeckung verwendet",
    "NLPD (Gaussian)": "NLPD (Gauß)",
    "NLPD (Student-t, ν=5)": "NLPD (Student-t, ν=5)",
    "Student-t NLPD uses ν = 5 and the same predictive mean and covariance as Gaussian NLPD.": "Student-t-NLPD verwendet ν = 5 und denselben Prognosemittelwert und dieselbe Kovarianz wie Gauß-NLPD.",
    "Mean negative log density of future reference positions under a joint 2D Gaussian approximation to the latent forecast. Uses the predictive mean and full covariance, without additional sensor noise; lower is better. Unavailable without a forecast or future reference positions.": "Mittlere negative logarithmische Dichte zukünftiger Referenzpositionen unter einer gemeinsamen 2D-Gauß-Näherung der latenten Prognose. Verwendet den prädiktiven Mittelwert und die vollständige Kovarianz ohne zusätzliches Sensorrauschen; kleiner ist besser. Ohne Prognose oder zukünftige Referenzpositionen nicht verfügbar.",
    "Bayesian Predictor": "Bayesian Predictor",
    "File": "Datei",
    "Open CSV…": "CSV öffnen…",
    "Exit": "Beenden",
    "View": "Ansicht",
    "Settings": "Einstellungen",
    "Help": "Hilfe",
    "Show Help": "Hilfe anzeigen",
    "Language": "Sprache",
    "English": "English",
    "Deutsch": "Deutsch",
    "Local [m]": "Lokal [m]",
    "Local [km]": "Lokal [km]",
    "Priors…": "Prior-Verteilungen…",
    "Inference parameters…": "Inferenzparameter…",
    "Analysis setup…": "Analyseeinstellungen…",
    "Plot display…": "Plot-Darstellung…",
    "Playback": "Wiedergabe",
    "Pause playback, then use View → Plot display → Playback to change the wait between steps. Smaller values play faster; computation can take longer.": "Wiedergabe pausieren und dann unter Ansicht → Plot-Darstellung → Wiedergabe die Wartezeit zwischen den Schritten ändern. Kleinere Werte spielen schneller ab; die Berechnung kann länger dauern.",
    "Posterior analysis": "Posterior-Analyse",
    "Analysis": "Analyse",
    "Start analysis": "Analyse starten",
    "Cancel analysis": "Analyse abbrechen",
    "Data": "Daten",
    "CSV file": "CSV-Datei",
    "Select CSV file": "CSV-Datei auswählen",
    "Select trajectory CSV": "Trajektorien-CSV auswählen",
    "CSV files": "CSV-Dateien",
    "All files": "Alle Dateien",
    "Inference method": "Inferenzverfahren",
    "SMC – Sequential Monte Carlo": "SMC – Sequenzielles Monte Carlo",
    "VI – Variational inference": "VI – Variationsinferenz",
    "MCMC – Markov chain Monte Carlo": "MCMC – Markov-Chain-Monte-Carlo",
    "Reference state": "Referenzzustand",
    "Posterior medians": "Posterior-Mediane",
    "Posterior means": "Posterior-Mittelwerte",
    "Posterior means of the approximate fused IMM state, matching MATLAB output fusion. Heading is normalized to [-180, 180) degrees. These values can differ from medians of the model mixture. No inferred noise parameters are shown.": "Posterior-Mittelwerte des approximierten fusionierten IMM-Zustands entsprechend der MATLAB-Ausgabefusion. Der Kurswinkel wird auf [-180, 180) Grad normiert. Die Werte können von den Medianen der Modellmischung abweichen. Geschätzte Rauschparameter werden nicht angezeigt.",
    "Position": "Position",
    "Speed": "Geschwindigkeit",
    "Heading": "Kurswinkel",
    "Turn rate": "Drehrate",
    "Time": "Zeit",
    "Position-observation noise": "Beobachtungsrauschen",
    "Speed-process noise": "Geschwindigkeitsrauschen",
    "Turn-rate-process noise": "Drehratenrauschen",
    "Evaluation metrics": "Evaluationsmetriken",
    "Forecast ADE (mean)": "Prognose-ADE (Mittelwert)",
    "Forecast FDE (mean)": "Prognose-FDE (Mittelwert)",
    "Forecast RMSE (mean)": "Prognose-RMSE (Mittelwert)",
    "Forecast Energy Score": "Prognose-Energy-Score",
    "Joint 50% coverage": "2D-Abdeckung 50%",
    "Joint 90% coverage": "2D-Abdeckung 90%",
    "Fit + forecast time": "Schätz- und Vorhersagezeit",
    "BR24 radar association": "BR24-Radarzuordnung",
    "Cycle": "Zyklus",
    "Detection ID": "Detektions-ID",
    "Initial measurement": "Erste Messung",
    "Measurement from CSV": "Messung aus CSV übernommen",
    "Associated": "Zugeordnet",
    "Prediction only": "Nur Prädiktion",
    "Priors": "Prior-Verteilungen",
    "Analysis setup": "Analyseeinstellungen",
    "Inference parameters — {method}": "Inferenzparameter — {method}",
    "Plot display": "Plot-Darstellung",
    "Apply": "Übernehmen",
    "Cancel": "Abbrechen",
    "Check settings": "Einstellungen prüfen",
    "Coordinate display": "Koordinatendarstellung",
    "Metric Y axis": "Metrik-Y-Achse",
    "Pause playback, then use View → Metric Y axis to select linear (default) or symlog. Symlog supports zero and negative scores; changing the scale reuses cached forecasts.": "Wiedergabe pausieren und dann unter Ansicht → Metrik-Y-Achse linear (Standard) oder symlog wählen. Symlog unterstützt Null und negative Scores; ein Skalenwechsel verwendet gespeicherte Prognosen.",
    "metric_y_scale must be 'linear' or 'symlog'.": "Die Metrik-Y-Achse muss 'linear' oder 'symlog' verwenden.",
    "Start index (from 0)": "Startindex (ab 0)",
    "Observation interval [s] (empty = original)": "Beobachtungsintervall [s] (leer = original)",
    "Maximum observations (empty = all)": "Maximale Beobachtungen (leer = alle)",
    "Observation window size T (MCMC / VI)": "Beobachtungsfenstergröße T (MCMC / VI)",
    "Additional position noise [m]": "Zusätzliches Positionsrauschen [m]",
    "Position-noise seed": "Zufallsstartwert für Positionsrauschen",
    "Forecast steps (0 = off)": "Prognoseschritte (0 = aus)",
    "Future trajectories (0 = off)": "Zukünftige Trajektorien (0 = aus)",
    "Inference seed": "Zufallsstartwert für Inferenz",
    "Playback interval [s]": "Wiedergabeintervall [s]",
    "Show legend": "Legende anzeigen",
    "Show reference trajectory": "Referenztrajektorie anzeigen",
    "Show reference points": "Referenzpunkte anzeigen",
    "Show forecast points": "Forecast-Punkte anzeigen",
    "Show observations through N": "Beobachtungen bis N anzeigen",
    "Show current position": "Aktuelle Position anzeigen",
    "Show possible future trajectories": "Mögliche zukünftige Trajektorien anzeigen",
    "Connect samples to current position": "Samples mit aktueller Position verbinden",
    "Show forecast (median)": "Prognose (Median) anzeigen",
    "Show forecast (mean)": "Prognose (Mittelwert) anzeigen",
    "Show 50% posterior-predictive region": "50%-Posterior-Prädiktionsregion anzeigen",
    "Show 90% posterior-predictive region": "90%-Posterior-Prädiktionsregion anzeigen",
    "Show 99% posterior-predictive region": "99%-Posterior-Prädiktionsregion anzeigen",
    "Prediction uncertainty": "Prognoseunsicherheit",
    "Follow-ship view span [m]": "Ansichtsgröße beim Verfolgen [m]",
    "Visible Y-axis range in meters for all views. The X-axis range adapts to the plot shape with equal spatial scale. Manual pan/zoom stays available; disable Follow ship to keep the view fixed.": "Sichtbare Spanne der Y-Achse in Metern für alle Ansichten. Die X-Achse passt sich dem Plotformat bei gleichem räumlichem Maßstab an. Manuelles Verschieben und Zoomen bleibt verfügbar; Schiff verfolgen deaktivieren, um die Ansicht festzuhalten.",
    "Speed: upper threshold [m/s]": "Geschwindigkeit: oberer Schwellenwert [m/s]",
    "Speed: tail probability": "Geschwindigkeit: Überschreitungswahrscheinlichkeit",
    "Turn rate: threshold [°/s]": "Drehrate: Schwellenwert [°/s]",
    "Turn rate: tail probability": "Drehrate: Überschreitungswahrscheinlichkeit",
    "Additional noise: threshold [m]": "Zusatzrauschen: Schwellenwert [m]",
    "Additional noise: tail probability": "Zusatzrauschen: Überschreitungswahrscheinlichkeit",
    "Speed process: threshold [m/s]": "Geschwindigkeitsprozess: Schwellenwert [m/s]",
    "Speed process: tail probability": "Geschwindigkeitsprozess: Überschreitungswahrscheinlichkeit",
    "Turn-rate process: threshold [°/s]": "Drehratenprozess: Schwellenwert [°/s]",
    "Turn-rate process: tail probability": "Drehratenprozess: Überschreitungswahrscheinlichkeit",
    "Particle count": "Partikelanzahl",
    "Posterior draws": "Posterior-Samples",
    "Resampling: ESS fraction": "Resampling: ESS-Anteil",
    "Rejuvenation scale": "Skalierung der Partikelverjüngung",
    "Require VI convergence": "VI-Konvergenz voraussetzen",
    "VI algorithm": "VI-Algorithmus",
    "Maximum VI iterations": "Maximale VI-Iterationen",
    "Gradient samples": "Gradienten-Samples",
    "ELBO samples": "ELBO-Samples",
    "VI learning rate": "VI-Lernrate",
    "VI adaptation iterations": "VI-Adaptionsiterationen",
    "Relative ELBO tolerance": "Relative ELBO-Toleranz",
    "ELBO evaluation interval": "ELBO-Auswertungsintervall",
    "Show CmdStan console": "CmdStan-Konsole anzeigen",
    "Speed — half-normal distribution": "Geschwindigkeit — Halbnormalverteilung",
    "Heading — uniform distribution": "Kurswinkel — Gleichverteilung",
    "Heading — uniform distribution (−180° to 180°)": "Kurswinkel — Gleichverteilung (−180° bis 180°)",
    "Turn rate — normal distribution": "Drehrate — Normalverteilung",
    "Turn rate — normal distribution around 0": "Drehrate — Normalverteilung um 0",
    "Additional observation noise — exponential distribution": "Zusätzliches Beobachtungsrauschen — Exponentialverteilung",
    "Speed process noise — exponential distribution": "Geschwindigkeitsprozessrauschen — Exponentialverteilung",
    "Turn-rate process noise — exponential distribution": "Drehratenprozessrauschen — Exponentialverteilung",
    "Apply updates these settings.\nA running analysis remains unchanged until “Start analysis”.": "Übernehmen speichert diese Einstellungen.\nSie gelten nach dem nächsten Klick auf „Analyse starten“.",
    "Changes are applied only after selecting Apply.": "Änderungen werden erst mit „Übernehmen“ angewendet.",
    "Trajectory and posterior evolution\n\nSelect CSV, run, and method on the left.\nThen click “Start analysis”.": "Trajektorie und Posterior-Entwicklung\n\nLinks CSV-Datei und Inferenzverfahren auswählen.\nAnschließend auf „Analyse starten“ klicken.",
    "Ready. No analysis started yet.": "Bereit. Noch keine Analyse gestartet.",
    "Preparing analysis …": "Analyse wird vorbereitet …",
    "Loading data / initializing inference. Any previous fit is stopped first.": "Daten werden geladen / Inferenz wird initialisiert. Eine vorherige Berechnung wird zuerst beendet.",
    "Analysis cancelled. Settings unlocked.": "Analyse abgebrochen. Einstellungen sind wieder verfügbar.",
    "Analysis failed": "Analyse fehlgeschlagen",
    "Analysis failed. Check settings.": "Analyse fehlgeschlagen. Bitte Einstellungen prüfen.",
    "Playing": "Wiedergabe läuft",
    "Paused": "Pausiert",
    "Computing": "Berechnung",
    "Target": "Ziel",
    "Error: {detail} — Start a new analysis to continue.": "Fehler: {detail} — Zum Fortfahren eine neue Analyse starten.",
    "Closing … a running calculation is finishing.": "Wird geschlossen … eine laufende Berechnung wird beendet.",
    "Follow ship": "Schiff verfolgen",
    "Show settings": "Einstellungen anzeigen",
    "Motion state": "Bewegungszustand",
    "Uncertainties": "Unsicherheiten",
    "Metrics": "Metriken",
    "Metric time axis": "Zeitachse der Metriken",
    "General": "Allgemein",
    "Trajectory": "Trajektorie",
    "Forecast": "Vorhersage",
    "Region style": "Regionendarstellung",
    "Follow metric time": "Zeitachse mitlaufen lassen",
    "Window width [s / observations]": "Fensterbreite [s / Beobachtungen]",
    "Metric window width must be greater than 0.": "Die Fensterbreite muss größer als 0 sein.",
    "Follow the selected forecast origin in a moving window. Width is in seconds, or observations when timestamps are unavailable; disable to show the full timeline.": "Dem gewählten Prognosestart mit einem mitlaufenden Fenster folgen. Breite in Sekunden oder bei fehlenden Zeitstempeln in Beobachtungen; deaktivieren zeigt den gesamten Zeitraum.",
    "ADE": "ADE",
    "RMSE": "RMSE",
    "FDE": "FDE",
    "Energy Score": "Energy Score",
    "NLPD": "NLPD",
    "Point prediction": "Punktvorhersage",
    "Probabilistic prediction": "Probabilistische Vorhersage",
    "Joint coverage": "Gemeinsame Abdeckung",
    "Forecast origin time [s]": "Zeitpunkt der Prognose [s]",
    "Observation count N": "Beobachtungsanzahl N",
    "Position error [m]": "Positionsfehler [m]",
    "Energy Score [m]": "Energy Score [m]",
    "Coverage [%]": "Abdeckung [%]",
    "No metrics selected": "Keine Metriken ausgewählt",
    "No reference trajectory": "Keine Referenztrajektorie",
    "No complete evaluated forecasts": "Keine vollständig ausgewerteten Prognosen",
    "No evaluated forecasts": "Keine ausgewerteten Prognosen",
    "Joint coverage through N = {count}": "Gemeinsame Abdeckung bis N = {count}",
    "Evaluated forecast positions: {count}": "Ausgewertete Prognosepositionen: {count}",
    "{percent}% region": "{percent}%-Region",
    "Target: {percent}%": "Sollwert: {percent}%",
    "One metric above the trajectory. Click the metric diagram to jump to the nearest evaluated forecast origin.": "Eine Metrik über der Trajektorie. Ein Klick ins Metrikdiagramm springt zum nächstgelegenen ausgewerteten Prognosestart.",
    "Choose one metric in Plot display. Only complete forecast horizons contribute to the curve.": "In der Plot-Darstellung eine Metrik auswählen. Die Kurve berücksichtigt vollständige Prognosehorizonte.",
    "Metric selection": "Metrikauswahl",
    "Posterior group": "Posterior-Gruppe",
    "Restart": "Neu starten",
    "Reference trajectory": "Referenztrajektorie",
    "Reference points": "Referenzpunkte",
    "Forecast points": "Forecast-Punkte",
    "Point markers on the median and mean forecast lines; on by default": "Punktmarkierungen auf den Forecast-Linien für Median und Mittelwert; standardmäßig eingeschaltet",
    "Observations through N": "Beobachtungen bis N",
    "Current position": "Aktuelle Position",
    "Possible future trajectories": "Mögliche zukünftige Trajektorien",
    "Possible future trajectories (n = {count})": "Mögliche zukünftige Trajektorien (n = {count})",
    "Forecast (median)": "Prognose (Median)",
    "Forecast (mean)": "Prognose (Mittelwert)",
    "Horizon density region": "Dichteregion über den Prognosehorizont",
    "Horizon density contours": "Dichtekonturen über den Prognosehorizont",
    "Per-step density regions": "Dichteregionen je Zeitschritt",
    "Per-step density contours": "Dichtekonturen je Zeitschritt",
    "Covariance ellipses": "Kovarianzellipsen",
    "No uncertainty region": "Keine Unsicherheitsregion",
    "Horizon density region ({percent} %)": "Dichteregion über den Prognosehorizont ({percent} %)",
    "Horizon density contour ({percent} %)": "Dichtekontur über den Prognosehorizont ({percent} %)",
    "Per-step density region ({percent} %)": "Dichteregion je Zeitschritt ({percent} %)",
    "Per-step density contour ({percent} %)": "Dichtekontur je Zeitschritt ({percent} %)",
    "Covariance ellipse ({percent} %)": "Kovarianzellipse ({percent} %)",
    "Bayesian CTRV posterior update — N = {count}": "Bayessches CTRV: Posterior-Update — N = {count}",
    "Bayesian CTRV prior predictive — N = {count}": "Bayessches CTRV: Prior-Prädiktion — N = {count}",
    "Bayesian CTRV prior prediction — N = {count}": "Bayessches CTRV: Prior-Prognose — N = {count}",
    "Ship movement": "Schiffsbewegung",
    "Ship movement · Forecast +{seconds} s": "Schiffsbewegung · Prognose +{seconds} s",
    "Forecast from N = {count}": "Prognose ab N = {count}",
    "End of recorded trajectory: no further forecast times.": "Ende der Referenztrajektorie: keine weiteren Prognosezeitpunkte.",
    "Mean forecast unavailable: no posterior draws.": "Mittelwertprognose nicht verfügbar: keine Posterior-Samples.",
    "Speed posterior": "Posterior der Geschwindigkeit",
    "Heading posterior": "Posterior des Kurswinkels",
    "Turn-rate posterior": "Posterior der Drehrate",
    "Position-observation-noise posterior": "Posterior des Beobachtungsrauschens",
    "Speed-process-noise posterior": "Posterior des Geschwindigkeitsrauschens",
    "Turn-rate-process-noise posterior": "Posterior des Drehratenrauschens",
    "Initial speed prior": "Anfangsprior der Geschwindigkeit",
    "Initial heading prior": "Anfangsprior des Kurswinkels",
    "Initial turn-rate prior": "Anfangsprior der Drehrate",
    "Initial position-observation-noise prior": "Anfangsprior des Beobachtungsrauschens",
    "Initial speed-process-noise prior": "Anfangsprior des Geschwindigkeitsrauschens",
    "Initial turn-rate-process-noise prior": "Anfangsprior des Drehratenrauschens",
    "Initial prior": "Anfangsprior",
    "Posterior density": "Posterior-Dichte",
    "Density": "Dichte",
    "Easting x [m]": "Ostkoordinate x [m]",
    "Northing y [m]": "Nordkoordinate y [m]",
    "Easting x [km]": "Ostkoordinate x [km]",
    "Northing y [km]": "Nordkoordinate y [km]",
    "chains": "MCMC-Ketten",
    "parallel_chains": "Parallele MCMC-Ketten",
    "iter_sampling": "Sampling-Iterationen",
    "iter_warmup": "Warmup-Iterationen",
    "max_treedepth": "Maximale Baumtiefe",
    "Invalid value for {field}.": "Ungültiger Wert für {field}.",
    "{field} must be at least {minimum}.": "{field} muss mindestens {minimum} betragen.",
    "{field} must be greater than 0.": "{field} muss größer als 0 sein.",
    "VI algorithm must be meanfield or fullrank.": "Der VI-Algorithmus muss meanfield oder fullrank sein.",
    "At least two MCMC draws are required.": "Mindestens zwei MCMC-Samples sind erforderlich.",
    "adapt_delta must be between 0 and 1.": "adapt_delta muss zwischen 0 und 1 liegen.",
    "parallel_chains must not exceed chains.": "parallel_chains darf chains nicht überschreiten.",
    "Maximum observations must be an integer.": "Die maximale Beobachtungsanzahl muss ganzzahlig sein.",
    "Select an existing CSV file.": "Eine vorhandene CSV-Datei auswählen.",
    "Inference method must be smc, vi, or mcmc.": "Das Inferenzverfahren muss smc, vi oder mcmc sein.",
    "Unknown settings group: {group}": "Unbekannter Einstellungsbereich: {group}",
}

TRANSLATIONS.update(
    {
        "Keyboard shortcuts": "Tastenkürzel",
        "Space": "Leertaste",
        "Toolbar": "Werkzeugleiste",
        "Menu": "Menü",
        "Controls": "Bedienelemente",
        "Input and state displays": "Eingabedaten und Zustandsanzeigen",
        "Priors and inference": "Prior-Verteilungen und Inferenz",
        "Display": "Darstellung",
        "File → Open CSV": "Datei → CSV öffnen",
        "File → Exit": "Datei → Beenden",
        "Main-window X": "Schließen des Hauptfensters",
        "N slider": "N-Schieberegler",
        "Early updates": "Frühe Updates",
        "Analysis errors": "Analysefehler",
        "Diagnostics": "Diagnose",
        "Start index": "Startindex",
        "Observation interval": "Beobachtungsintervall",
        "Maximum observations": "Maximale Beobachtungen",
        "Additional position noise": "Zusätzliches Positionsrauschen",
        "Forecast steps": "Prognoseschritte",
        "Future trajectories": "Zukünftige Trajektorien",
        "Playback interval": "Wiedergabeintervall",
        "CSV input": "CSV-Eingabe",
        "Reference motion": "Referenzbewegung",
        "Optional CSV columns": "Optionale CSV-Spalten",
        "Reference turn rate": "Referenzdrehrate",
        "Reference boundary": "Verwendung der Referenzdaten",
        "Missing values": "Fehlende Werte",
        "Units and time": "Einheiten und Zeit",
        "Inference parameters": "Inferenzparameter",
        "Apply / Cancel": "Übernehmen / Abbrechen",
        "Radar input": "Radareingabe",
        "No reference labels": "Fehlende Referenzdaten",
        "Blue trajectory": "Blaue Trajektorie",
        "Forecast metrics": "Prognosemetriken",
        "Connect samples": "Samples verbinden",
        "Follow-ship view span": "Ansichtsgröße beim Verfolgen",
        "50% / 90% / 99% regions": "50%- / 90%- / 99%-Regionen",
        "Coverage versus display": "Abdeckung und Darstellung",
        "Start or pause plot playback after starting analysis": "Nach dem Analysestart die Plot-Wiedergabe starten oder pausieren",
        "Move one observation backward or forward and pause playback": "Eine Beobachtung zurück- oder vorgehen und die Wiedergabe pausieren",
        "Pan, zoom, or reset the plot view": "Die Plot-Ansicht verschieben, vergrößern oder zurücksetzen",
        "Select the CSV file for analysis": "CSV-Datei für die Analyse auswählen",
        "Exit Bayesian Predictor": "Bayesian Predictor beenden",
        "Show or hide settings, choose units, or open plot options; pause playback first": "Einstellungen ein- oder ausblenden, Einheiten wählen oder Plot-Optionen öffnen; zuvor die Wiedergabe pausieren",
        "Configure priors, inference, and analysis setup; locked during analysis": "Prior-Verteilungen, Inferenz und Analyse konfigurieren; während der Analyse gesperrt",
        "Configure priors, inference and analysis setup": "Prior-Verteilungen, Inferenz und Analyse konfigurieren",
        "Switch between English and German without restarting the analysis": "Zwischen Englisch und Deutsch wechseln, ohne die Analyse neu zu starten",
        "Open or focus this non-modal help window": "Dieses nicht modale Hilfefenster öffnen oder in den Vordergrund holen",
        "Close child windows and stop analysis; a running calculation finishes before exit": "Unterfenster schließen und die Analyse beenden; eine laufende Berechnung wird vor dem Beenden abgeschlossen",
        "Analyse the selected CSV with the current settings": "Ausgewählte CSV-Datei mit den aktuellen Einstellungen analysieren",
        "Discard displayed results and unlock settings; an ongoing fit may finish in the background": "Angezeigte Ergebnisse verwerfen und Einstellungen freigeben; eine laufende Anpassung kann im Hintergrund fertig werden",
        "Select SMC, VI, or MCMC for the next analysis": "SMC, VI oder MCMC für die nächste Analyse auswählen",
        "Refit the latest {count} steps at each update; BR24 windows count radar cycles, including misses": "Bei jedem Update die letzten {count} Schritte neu anpassen; bei BR24 zählen Radarzyklen einschließlich fehlender Zuordnungen",
        "Refit up to T latest steps at each update; set T in Analysis setup. Raw BR24 counts cycles including misses; associated CSVs count supplied fixes": "Bei jedem Update höchstens die letzten T Schritte neu anpassen; T wird in den Analyseeinstellungen festgelegt. BR24-Rohdaten zählen Zyklen einschließlich fehlender Zuordnungen; zugeordnete CSVs zählen vorhandene Messpunkte",
        "Center the plot on the current position while retaining manual zoom": "Die Ansicht auf die aktuelle Position zentrieren; manuelles Zoomen bleibt möglich",
        "Show or hide the left sidebar without restarting analysis": "Linke Seitenleiste ein- oder ausblenden, ohne die Analyse neu zu starten",
        "Show the prior at N = 0 and posterior updates afterward": "Bei N = 0 die Prior-Verteilung und danach die Posterior-Updates anzeigen",
        "With too few observations, forecasts may remain prior-predictive; the plot title identifies this phase": "Bei zu wenigen Beobachtungen können Prognosen noch aus der Prior-Prädiktion stammen; der Plot-Titel kennzeichnet diese Phase",
        "Playback stops and settings unlock after an error. Start a new analysis before continuing; failed filter states are not reused": "Nach einem Fehler stoppt die Wiedergabe und die Einstellungen werden freigegeben. Zum Fortfahren eine neue Analyse starten; fehlerhafte Filterzustände werden nicht wiederverwendet",
        "Error details are printed to the launching terminal. No diagnostic log files are created": "Fehlerdetails erscheinen im startenden Terminal. Es werden keine Diagnose-Logdateien erzeugt",
        "First CSV position to include; counting begins at 0": "Erste einzubeziehende CSV-Position; die Zählung beginnt bei 0",
        "Optional minimum position spacing in seconds; leave empty to use every original timestamp": "Optionaler Mindestabstand zwischen Positionen in Sekunden; leer lassen, um alle ursprünglichen Zeitstempel zu verwenden",
        "Limit selected positions; leave empty for all": "Anzahl ausgewählter Positionen begrenzen; leer lassen für alle",
        "Gaussian standard deviation per local position axis in meters; 0 keeps processed-trajectory positions unchanged": "Gaußsche Standardabweichung je lokaler Positionsachse in Metern; bei 0 bleiben die aufbereiteten Positionen unverändert",
        "Seed used for the additional position noise": "Zufallsstartwert für das zusätzliche Positionsrauschen",
        "Number of steps predicted after each position; 0 disables forecasts": "Anzahl vorhergesagter Schritte nach jeder Position; 0 deaktiviert Prognosen",
        "Number of posterior forecast samples to draw; 0 hides them": "Anzahl gezeichneter Posterior-Prognosepfade; 0 blendet sie aus",
        "Seed used to make stochastic inference reproducible": "Zufallsstartwert für reproduzierbare stochastische Inferenz",
        "Minimum wait before requesting the next N; computation can take longer": "Mindestwartezeit bis zur Anforderung des nächsten N; die Berechnung kann länger dauern",
        "Load a time,x,y trajectory, raw BR24 radar cycles, or associated BR24 Cartesian fixes with cov_xx, cov_xy, cov_yy": "Eine time,x,y-Trajektorie, BR24-Radarrohdaten oder zugeordnete kartesische BR24-Messpunkte mit cov_xx, cov_xy, cov_yy laden",
        "Reference position and elapsed time since the first selected input timestamp; motion values come from reference fields or position differences, not the posterior": "Referenzposition und verstrichene Zeit seit dem ersten ausgewählten Eingabezeitpunkt; Bewegungsgrößen stammen aus Referenzfeldern oder Positionsdifferenzen, nicht aus dem Posterior",
        "Ground-truth position, speed, heading and elapsed time since the first selected input timestamp, when available": "Ground-Truth-Position, Geschwindigkeit, Orientierung und verstrichene Zeit seit dem ersten ausgewählten Eingabezeitpunkt, soweit verfügbar",
        "Supplied speed, yaw and turn rate take priority independently, including zero values. Missing quantities are marked (derived). Speed/course need two positions; course-change rate needs three. Course is undefined at rest and is not vessel orientation": "Vorhandene Geschwindigkeit, Orientierung und Drehrate werden jeweils bevorzugt, auch bei Nullwerten. Fehlende Größen werden als (abgeleitet) markiert. Geschwindigkeit und Kurs benötigen zwei Positionen, die Kursänderungsrate drei. Im Stillstand ist der Kurs undefiniert und entspricht nicht der Schiffsausrichtung",
        "BR24: ground_truth_velocity [m/s], ground_truth_yaw [rad], ground_truth_turn_rate [rad/s]. Processed time,x,y files also accept speed/velocity, theta/yaw and omega/turn_rate. Invalid supplied values are reported, not replaced": "BR24: ground_truth_velocity [m/s], ground_truth_yaw [rad], ground_truth_turn_rate [rad/s]. Aufbereitete time,x,y-Dateien erlauben auch speed/velocity, theta/yaw und omega/turn_rate. Ungültige vorhandene Werte werden gemeldet und nicht ersetzt",
        "Use supplied reference rates when available; otherwise derive backward wrapped yaw differences, or course differences if yaw is absent, using actual time spacing. Derived values are marked (derived) and displayed in degrees/s; unavailable values show a dash": "Vorhandene Referenzdrehraten verwenden; sonst aus rückwärts gerichteten, winkelkorrigierten Orientierungsdifferenzen oder bei fehlender Orientierung aus Kursdifferenzen mit tatsächlichen Zeitabständen ableiten. Abgeleitete Werte sind als (abgeleitet) markiert und werden in Grad/s angezeigt; fehlende Werte als Strich",
        "Estimated speed, heading, turn rate and noise levels after conditioning on the available observations": "Geschätzte Geschwindigkeit, Kurswinkel, Drehrate und Rauschgrößen unter Berücksichtigung der verfügbaren Beobachtungen",
        "BR24 ground truth is used only for display and evaluation, never for radar association or inference. Processed trajectories supply the position observations": "BR24-Ground-Truth wird ausschließlich für Anzeige und Evaluation verwendet, niemals für Radarzuordnung oder Inferenz. Aufbereitete Trajektorien liefern die Positionsbeobachtungen",
        "A dash means unavailable or not yet identifiable; motion and noise estimates need sufficient observations": "Ein Strich bedeutet nicht verfügbar oder noch nicht identifizierbar; Bewegungs- und Rauschschätzungen benötigen genügend Beobachtungen",
        "Position uses the selected m/km display, speed m/s, angles degrees and turn rate degrees/s; time is shown as h, min, s": "Position in der gewählten Einheit m/km, Geschwindigkeit in m/s, Winkel in Grad und Drehrate in Grad/s; Zeit in h, min, s",
        "Set plausible thresholds and tail probabilities for speed, turn rate and noise; thresholds are not hard limits": "Plausible Schwellenwerte und Überschreitungswahrscheinlichkeiten für Geschwindigkeit, Drehrate und Rauschen festlegen; Schwellenwerte sind keine harten Grenzen",
        "Sequential Monte Carlo updates a weighted particle approximation as observations arrive": "Sequenzielles Monte Carlo aktualisiert eine gewichtete Partikelapproximation mit jeder eintreffenden Beobachtung",
        "Edit settings for the selected method, such as particle count, posterior draws or convergence controls": "Einstellungen des gewählten Verfahrens bearbeiten, etwa Partikelanzahl, Posterior-Samples oder Konvergenzvorgaben",
        "Apply saves validated settings for the next analysis; Cancel or the dialog X discards unapplied edits": "Übernehmen speichert geprüfte Einstellungen für die nächste Analyse; Abbrechen oder das Fenster-X verwirft ungespeicherte Änderungen",
        "Mean 2D error of the current mean forecast against available future reference positions, in meters; lower is better.": "Mittlerer 2D-Fehler der aktuellen Mittelwertprognose gegenüber verfügbaren zukünftigen Referenzpositionen in Metern; kleiner ist besser.",
        "Position error of the mean at the final forecast step in meters; lower is better.": "Positionsfehler des Mittelwerts beim letzten Prognoseschritt in Metern; kleiner ist besser.",
        "Root mean squared 2D position error of the mean across all forecast steps in meters; lower is better.": "Wurzel des mittleren quadrierten 2D-Positionsfehlers des Mittelwerts über alle Prognoseschritte in Metern; kleiner ist besser.",
        "Joint 2D probabilistic forecast error; lower is better.": "Gemeinsames probabilistisches 2D-Prognosefehlermaß; kleiner ist besser.",
        "Mean negative log predictive density of future reference positions across the forecast horizon; unavailable without a forecast or future reference positions.": "Mittlere negative logarithmische prädiktive Dichte zukünftiger Referenzpositionen über den Prognosehorizont; ohne Prognose oder zukünftige Referenzpositionen nicht verfügbar.",
        "Cumulative share of evaluated future positions inside per-step 2D 50% covariance ellipses, shown as percentage and count; not whole-path coverage.": "Kumulativer Anteil ausgewerteter zukünftiger Positionen innerhalb der zeitschrittweisen 2D-50%-Kovarianzellipsen, als Prozentwert und Anzahl; keine Abdeckung vollständiger Pfade.",
        "Cumulative share of evaluated future positions inside per-step 2D 90% covariance ellipses, shown as percentage and count; not whole-path coverage.": "Kumulativer Anteil ausgewerteter zukünftiger Positionen innerhalb der zeitschrittweisen 2D-90%-Kovarianzellipsen, als Prozentwert und Anzahl; keine Abdeckung vollständiger Pfade.",
        "Wall-clock time for inference or filter updates plus forecast generation, matching fit_runtime_seconds in evaluation CSVs. Excludes display-only sampling, summaries, metrics, dataset loading, result export and drawing. Cached results retain their original time.": "Reale Laufzeit für Inferenz oder Filterupdates plus Vorhersage, entsprechend fit_runtime_seconds in Evaluations-CSVs. Ohne zusätzliche Anzeigesamples, Zusammenfassungen, Metriken, Laden des Datensatzes, Ergebnisexport und Zeichnen. Gespeicherte Ergebnisse behalten ihre ursprüngliche Zeit.",
        "Raw and associated BR24 inputs support all three methods from index 0 with original timestamps and no added noise. Associated fixes use their CSV covariances and bypass detection selection": "BR24-Rohdaten und zugeordnete Messpunkte unterstützen alle drei Methoden ab Index 0 mit ursprünglichen Zeitstempeln und ohne Zusatzrauschen. Zugeordnete Messpunkte verwenden ihre CSV-Kovarianzen ohne erneute Detektionsauswahl",
        "Initial measurement only for the first processed fix; Measurement from CSV for later supplied associations; Associated for raw-radar selections; Prediction only when no detection is accepted": "Erste Messung nur für den ersten verarbeiteten Messpunkt; Messung aus CSV übernommen für spätere vorgegebene Zuordnungen; Zugeordnet bei Auswahl aus Radar-Rohdaten; Nur Prädiktion, wenn keine Detektion akzeptiert wird",
        "Original radar-cycle counter; N counts displayed updates, not detection IDs": "Ursprünglicher Radarzykluszähler; N zählt angezeigte Updates und keine Detektions-IDs",
        "Detection selected within the current radar cycle": "Innerhalb des aktuellen Radarzyklus ausgewählte Detektion",
        "Normalized innovation squared: position discrepancy relative to predicted measurement uncertainty; not computed for initialization or supplied CSV associations": "Normiertes Innovationsquadrat: Positionsabweichung relativ zur vorhergesagten Messunsicherheit; bei Initialisierung und vorgegebenen CSV-Zuordnungen nicht berechnet",
        "Cartesian measurement covariance entries in square meters, not posterior or forecast covariance; cov_xy may be negative": "Einträge der kartesischen Messkovarianz in Quadratmetern, nicht der Posterior- oder Prognosekovarianz; cov_xy kann negativ sein",
        "Tracking remains available; reference-state and reference-based forecast metrics show dashes": "Tracking bleibt verfügbar; Referenzzustand und referenzbasierte Prognosemetriken zeigen Striche",
        "Select layers, forecast regions, and the follow-ship view span": "Darstellungsebenen, Prognoseregionen und die Ansichtsgröße beim Verfolgen wählen",
        "Posterior for speed, heading, and turn rate": "Posterior für Geschwindigkeit, Kurswinkel und Drehrate",
        "Posterior for observation and process noise": "Posterior für Beobachtungs- und Prozessrauschen",
        "Dashed gray reference path; visibility does not affect inference or evaluation": "Gestrichelter grauer Referenzpfad; seine Sichtbarkeit beeinflusst Inferenz und Evaluation nicht",
        "Optional point markers on the reference trajectory; off by default": "Optionale Punktmarkierungen auf der Referenztrajektorie; standardmäßig ausgeschaltet",
        "Positions through N; BR24 positions are filtered estimates": "Positionen bis N; bei BR24 werden gefilterte Positionsschätzungen dargestellt",
        "Dashed red coordinate-wise median of all future latent-position draws; off by default, not a single sampled trajectory": "Gestrichelter roter koordinatenweiser Median aller zukünftigen latenten Positions-Samples; standardmäßig aus, keine einzelne gezogene Trajektorie",
        "Solid red mean of all future latent-position draws, independent of the displayed path count; on by default. Mean and median can be shown together": "Durchgezogener roter Mittelwert aller zukünftigen latenten Positions-Samples, unabhängig von der angezeigten Pfadanzahl; standardmäßig aktiv. Mittelwert und Median können gemeinsam angezeigt werden",
        "ADE, FDE and RMSE always evaluate the mean, regardless of visible forecast lines; display switches do not change inference, regions or scores": "ADE, FDE und RMSE bewerten immer den Mittelwert, unabhängig von sichtbaren Prognoselinien; Anzeigeoptionen verändern Inferenz, Regionen und Metriken nicht",
        "Sampled future paths illustrating uncertainty; their display count does not change the full draws used for regions and metrics": "Gezogene zukünftige Pfade zur Darstellung der Unsicherheit; ihre Anzeigeanzahl verändert die für Regionen und Metriken genutzten vollständigen Samples nicht",
        "Off by default: paths start at their sampled current latent positions. On: replace the drawn start with the current displayed point for orientation only; forecasts and metrics stay unchanged": "Standardmäßig aus: Pfade beginnen an ihren gezogenen aktuellen latenten Positionen. Eingeschaltet wird der gezeichnete Start nur zur Orientierung durch die angezeigte aktuelle Position ersetzt; Prognosen und Metriken bleiben unverändert",
        "Apply commits plot changes without restarting inference; Cancel or X discards unapplied edits. Playback stays accessible": "Übernehmen wendet Plot-Änderungen ohne Neustart der Inferenz an; Abbrechen oder X verwirft ungespeicherte Änderungen. Die Wiedergabe bleibt zugänglich",
        "Viewport size in meters; manual pan/zoom stays available. Disable Follow ship to keep the view fixed": "Ansichtsgröße in Metern; manuelles Verschieben und Zoomen bleiben möglich. Schiff verfolgen deaktivieren, um die Ansicht festzuhalten",
        "Toggle each level independently; regions describe future latent positions, not added measurement noise": "Beide Niveaus unabhängig schalten; die Regionen beschreiben zukünftige latente Positionen und kein zusätzliches Messrauschen",
        "Filled density region pooling draws across future steps; not a simultaneous probability band for the whole path": "Gefüllte Dichteregion aus gemeinsam betrachteten Samples zukünftiger Schritte; kein simultanes Wahrscheinlichkeitsband für den gesamten Pfad",
        "Contour outlines of the pooled horizon density instead of a filled region": "Konturlinien der gepoolten Horizontdichte anstelle einer gefüllten Region",
        "A distinct color and h=step label identify each future timestamp. Within each color, stronger shading marks 50% and lighter shading marks 90% / 99%; contour outlines separate overlapping regions.": "Eine eigene Farbe und die Beschriftung h=Schritt kennzeichnen jeden zukünftigen Zeitpunkt. Innerhalb einer Farbe zeigt eine kräftigere Füllung die 50%-Region und eine hellere Füllung die 90%- / 99%-Region; Konturränder unterscheiden überlagerte Regionen.",
        "Separate density contour outlines for each future timestamp": "Getrennte Dichtekonturen für jeden zukünftigen Zeitstempel",
        "Per-step 2D regions from empirical means and covariances; an elliptical approximation to the forecast draws": "Zeitschrittweise 2D-Regionen aus empirischen Mittelwerten und Kovarianzen; elliptische Approximation der Prognose-Samples",
        "Hide spatial regions without disabling forecasts, sampled paths or evaluation": "Räumliche Regionen ausblenden, ohne Prognosen, gezogene Pfade oder Evaluation zu deaktivieren",
        "Coverage always uses per-step covariance ellipses, independently of the selected visual uncertainty style": "Die Abdeckung verwendet stets zeitschrittweise Kovarianzellipsen, unabhängig von der gewählten Unsicherheitsdarstellung",
    }
)


TRANSLATIONS.update(
    {
        "IMM — Ship Trajectory Predictor": "IMM — Schiffstrajektorienvorhersage",
        "IMM online analysis": "IMM-Online-Analyse",
        "IMM state estimate": "IMM-Zustandsschätzung",
        "IMM online update - N = {count}": "IMM-Online-Update - N = {count}",
        "Analysis setup...": "Analyseeinstellungen...",
        "Open trajectory CSV": "Trajektorien-CSV öffnen",
        "Position from CSV": "Position aus CSV",
        "Measurements / association": "Messungen / Zuordnung",
        "Status": "Status",
        "Step / cycle": "Schritt / Zyklus",
        "Position measurement std. [m]": "Standardabweichung der Positionsmessung [m]",
        "Position measurement std.": "Standardabweichung der Positionsmessung",
        "Trajectory-sampling seed": "Seed für Trajektoriensamples",
        "Posterior representation": "Posterior-Darstellung",
        "Gaussian approximation (Moment matching)": "Gauß-Näherung (Momentenanpassung)",
        "Gaussian approximation": "Gauß-Näherung",
        "Gaussian mixture": "Gauß-Mischung",
        "Forecast uncertainty": "Vorhersageunsicherheit",
        "Forecast mode probabilities": "Modellwahrscheinlichkeiten der Prognose",
        "Forecast position covariance": "Positionskovarianz der Prognose",
        "Horizon [s]": "Horizont [s]",
        "Probability": "Wahrscheinlichkeit",
        "Covariance [m²]": "Kovarianz [m²]",
        "Forecast disabled (0 steps)": "Prognose deaktiviert (0 Schritte)",
        "Available after\nN = 1": "Verfügbar ab\nN = 1",
        "Fused state posterior\nunavailable": "Posterior des fusionierten Zustands\nnicht verfügbar",
        "Fixed value: {value}": "Fester Wert: {value}",
        "Fused-state fallback\nFixed value: {value}": "Rückfall auf fusionierten Zustand\nFester Wert: {value}",
        "Reference preview is unavailable.\nFirst IMM update: N = 1.": "Referenzvorschau nicht verfügbar.\nErstes IMM-Update: N = 1.",
        "Trajectory and IMM evolution\n\nSelect a BR24 or time,x,y CSV and configure the analysis on the left.\nThen click 'Start analysis'.": "Trajektorie und IMM-Verlauf\n\nEine BR24- oder time,x,y-CSV auswählen und links die Analyse konfigurieren.\nAnschließend auf 'Analyse starten' klicken.",
        "Start a new analysis to continue.": "Zum Fortfahren eine neue Analyse starten.",
        "Window width [s]": "Fensterbreite [s]",
        "Move one radar cycle backward or forward; pause playback": "Einen Radarzyklus zurück oder vorwärts wechseln; Wiedergabe pausieren",
        "Select time,x,y positions in meters, raw BR24 radar cycles, or associated Cartesian fixes with cov_xx, cov_xy, cov_yy": "time,x,y-Positionen in Metern, rohe BR24-Radarzyklen oder zugeordnete kartesische Messungen mit cov_xx, cov_xy und cov_yy auswählen",
        "Exit IMM Predictor": "IMM Predictor beenden",
        "Configure analysis setup; locked until the active analysis is cancelled": "Analyse konfigurieren; gesperrt, bis die aktive Analyse abgebrochen wird",
        "Open this help window": "Dieses Hilfefenster öffnen",
        "Load the selected CSV and show the N = 0 reference preview": "Die ausgewählte CSV laden und die Referenzvorschau für N = 0 anzeigen",
        "Stop the active analysis, clear displayed values, and unlock settings": "Die aktive Analyse beenden, angezeigte Werte leeren und Einstellungen freigeben",
        "Center the plot on the current IMM position while retaining manual zoom": "Den Plot auf die aktuelle IMM-Position zentrieren und den manuellen Zoom beibehalten",
        "N counts input steps from the selected start: local positions, raw radar cycles or supplied associated fixes. Each step refreshes the forecast": "N zählt Eingabeschritte ab dem gewählten Start: lokale Positionen, rohe Radarzyklen oder bereitgestellte zugeordnete Messungen. Jeder Schritt aktualisiert die Prognose",
        "Display group": "Anzeigegruppe",
        "With Show settings enabled, switch between Motion state (three current-state marginals) and Forecast uncertainty (future model probabilities and position uncertainty, not inferred noise parameters). Hide settings to show both groups side by side; showing settings again restores the selected group": "Bei eingeblendeten Einstellungen zwischen Bewegungszustand (drei marginale Zustandsverteilungen) und Vorhersageunsicherheit (zukünftige Modellwahrscheinlichkeiten und Positionsunsicherheit, keine geschätzten Rauschparameter) wechseln. Bei ausgeblendeten Einstellungen erscheinen beide Gruppen nebeneinander; erneutes Einblenden stellt die gewählte Gruppe wieder her",
        "Weighted CV/CTRV/CA posterior mixture, using the same local Gaussian state conversions as MATLAB output fusion but keeping the model components separate. Available from N = 1; each cycle and its model probabilities are cached": "Gewichtete CV/CTRV/CA-Posterior-Mischung mit denselben lokalen Gauß-Zustandsumrechnungen wie bei der MATLAB-Ausgabefusion, jedoch mit getrennten Modellkomponenten. Ab N = 1 verfügbar; jeder Zyklus und seine Modellwahrscheinlichkeiten werden gespeichert",
        "The shared legend appears only in the Speed posterior plot. Each blue curve sums continuous model densities with their current probabilities; it can have several peaks. Discrete probability components are omitted, so the displayed curve can integrate to less than one. This remains an IMM filter approximation, not an exact nonlinear posterior. Headings use one local angle branch; Gaussian tails are not truncated, so negative speeds or angles outside the usual range can appear": "Die gemeinsame Legende erscheint nur beim Geschwindigkeits-Posterior. Jede blaue Kurve summiert kontinuierliche Modelldichten mit ihren aktuellen Wahrscheinlichkeiten und kann mehrere Maxima haben. Diskrete Wahrscheinlichkeitsanteile werden ausgeblendet, daher kann das Integral kleiner als eins sein. Die Darstellung bleibt eine IMM-Filternäherung und kein exakter nichtlinearer Posterior. Kurswinkel verwenden einen lokalen Winkelzweig; Gauß-Verteilungsschwänze werden nicht abgeschnitten, sodass negative Geschwindigkeiten oder Winkel außerhalb des üblichen Bereichs auftreten können",
        "Fixed values": "Feste Werte",
        "Zero-variance model components are not given artificial noise. CV assumes exactly zero turn rate. Point-mass labels and markers are hidden. If no continuous density exists, the plot lists the fixed values. All components remain included in the calculations": "Modellkomponenten mit Varianz null erhalten kein künstliches Rauschen. CV nimmt eine Drehrate von exakt null an. Beschriftungen und Marker für Punktmassen sind ausgeblendet. Liegt keine kontinuierliche Dichte vor, nennt der Plot die festen Werte. Alle Komponenten bleiben in den Berechnungen enthalten",
        "Fallback for older local IMM backends exposing only a fused mean and covariance; it is labelled separately and cannot retain multiple model peaks": "Rückfall für ältere lokale IMM-Backends, die nur fusionierten Mittelwert und Kovarianz liefern; separat gekennzeichnet und ohne Erhalt mehrerer Modellmaxima",
        "Sidebar speed, heading and turn rate come from the fused IMM state, matching MATLAB output fusion. These values can differ from the medians of the mixture shown in the motion plots. No estimated-position field or inferred noise parameters are shown": "Geschwindigkeit, Kurswinkel und Drehrate in der Seitenleiste stammen entsprechend der MATLAB-Ausgabefusion aus dem fusionierten IMM-Zustand. Sie können von den Medianen der dargestellten Mischung abweichen. Geschätzte Positionen und geschätzte Rauschparameter werden nicht als eigene Felder angezeigt",
        "Preview only; reference-state, IMM-state-estimate and evaluation values are not displayed": "Nur Vorschau; Referenzzustand, IMM-Zustandsschätzung und Evaluationswerte werden nicht angezeigt",
        "Playback stops and settings unlock after an error. Start a new analysis; a possibly partially updated filter is never retried": "Nach einem Fehler stoppt die Wiedergabe und die Einstellungen werden freigegeben. Eine neue Analyse starten; ein möglicherweise nur teilweise aktualisierter Filter wird nicht erneut verwendet",
        "First input step, counting from 0; initializes from its position, associated fix or the first detection of a raw radar cycle": "Erster Eingabeschritt, ab 0 gezählt; Initialisierung anhand seiner Position, zugeordneten Messung oder der ersten Detektion eines rohen Radarzyklus",
        "Measurement standard deviation per x/y axis for time,x,y input only. Default 0 treats positions as exact; a numerical variance of 1e-12 m^2 keeps matrix operations stable. This is a supplied uncertainty, not an inferred parameter. BR24 input always retains its supplied covariances": "Messstandardabweichung je x/y-Achse nur für time,x,y-Eingaben. Der Standardwert 0 behandelt Positionen als exakt; eine numerische Varianz von 1e-12 m^2 stabilisiert Matrixoperationen. Dies ist eine vorgegebene Unsicherheit, kein geschätzter Parameter. BR24-Eingaben behalten ihre bereitgestellten Kovarianzen",
        "Extra Gaussian noise per position axis in meters; 0 keeps input positions unchanged. Nominal measurement uncertainties and reference values stay unchanged": "Zusätzliches Gauß-Rauschen je Positionsachse in Metern; 0 erhält die Eingabepositionen. Nominelle Messunsicherheiten und Referenzwerte bleiben unverändert",
        "Seed for reproducible additional position noise": "Seed für reproduzierbares zusätzliches Positionsrauschen",
        "Number of future input timestamps to predict; 0 disables forecasts and forecast metrics": "Anzahl vorherzusagender zukünftiger Eingabezeitpunkte; 0 deaktiviert Prognosen und Prognosemetriken",
        "Number of sampled IMM paths; 0 disables sampling": "Anzahl gezogener IMM-Trajektorien; 0 deaktiviert das Sampling",
        "Seed for reproducible paths at each radar cycle; does not alter the analytic forecast": "Seed für reproduzierbare Trajektorien je Radarzyklus; verändert die analytische Prognose nicht",
        "State displays": "Zustandsanzeigen",
        "Supplied ground-truth position and motion, when available. For time,x,y input without ground_truth_x/y, the unperturbed recorded positions form the reference; they are not independent ground truth. Time is elapsed since the selected input origin": "Bereitgestellte Ground-Truth-Position und Bewegung, sofern verfügbar. Bei time,x,y-Eingaben ohne ground_truth_x/y dienen die unverrauschten aufgezeichneten Positionen als Referenz; sie sind keine unabhängige Ground Truth. Die Zeit läuft ab dem gewählten Eingabestart",
        "Optional ground_truth_velocity [m/s], ground_truth_yaw [rad] and ground_truth_turn_rate [rad/s] take priority independently, including zero. Position CSVs also accept speed/velocity, theta/yaw and omega/turn_rate. Missing motion quantities are derived and marked (derived); invalid supplied values are reported": "Optionale ground_truth_velocity [m/s], ground_truth_yaw [rad] und ground_truth_turn_rate [rad/s] haben jeweils unabhängig Vorrang, einschließlich null. Positions-CSVs akzeptieren auch speed/velocity, theta/yaw und omega/turn_rate. Fehlende Bewegungsgrößen werden abgeleitet und mit (abgeleitet) markiert; ungültige Werte werden gemeldet",
        "Derived direction": "Abgeleitete Richtung",
        "Without yaw, Heading is the movement course from consecutive positions, not vessel orientation. It is unavailable at rest. Speed/course need two positions; course-change rate needs three": "Ohne yaw bezeichnet der Kurswinkel die Bewegungsrichtung aus aufeinanderfolgenden Positionen, nicht die Schiffsausrichtung. Im Stillstand ist er nicht verfügbar. Geschwindigkeit und Kurs benötigen zwei Positionen; die Kursänderungsrate benötigt drei",
        "Use supplied rates, otherwise wrapped yaw differences, or course differences if yaw is absent, over the actual preceding time interval. Shown in degrees/s with (derived); unavailable values show a dash": "Bereitgestellte Raten verwenden; sonst zyklisch korrigierte yaw-Differenzen oder bei fehlendem yaw Kursdifferenzen über das tatsächliche vorhergehende Zeitintervall. Anzeige in Grad/s mit (abgeleitet); fehlende Werte erscheinen als Strich",
        "The current CV/CTRV/CA states are converted to common CTRV coordinates and combined with their model probabilities, as in MATLAB. Sidebar values use this cached fused state, without sampling. Heading is displayed in [-180, 180) degrees": "Die aktuellen CV/CTRV/CA-Zustände werden wie in MATLAB in gemeinsame CTRV-Koordinaten umgerechnet und anhand ihrer Modellwahrscheinlichkeiten fusioniert. Die Seitenleiste nutzt diesen gespeicherten Zustand ohne Sampling. Der Kurswinkel wird in [-180, 180) Grad angezeigt",
        "Ground truth is used only for display and evaluation, never for radar association, filtering or forecasts": "Ground Truth dient ausschließlich der Darstellung und Evaluation, niemals der Radarzuordnung, Filterung oder Prognose",
        "A dash means no value is available, including absent reference labels or disabled forecast metrics": "Ein Strich kennzeichnet fehlende Werte, etwa nicht vorhandene Referenzangaben oder deaktivierte Prognosemetriken",
        "Mean 2D position error of the fused IMM mean across the current forecast steps in meters; lower is better": "Mittlerer 2D-Positionsfehler des fusionierten IMM-Mittelwerts über die aktuellen Prognoseschritte in Metern; kleiner ist besser",
        "Position error of the fused IMM mean at the final forecast step in meters; lower is better": "Positionsfehler des fusionierten IMM-Mittelwerts am letzten Prognoseschritt in Metern; kleiner ist besser",
        "Root mean squared 2D position error of the fused IMM mean across the current forecast steps in meters; lower is better": "Wurzel des mittleren quadrierten 2D-Positionsfehlers des fusionierten IMM-Mittelwerts über die aktuellen Prognoseschritte in Metern; kleiner ist besser",
        "Position from CSV for time,x,y input. Initial measurement for the first BR24 fix; Measurement from CSV for later supplied associations; Associated for raw-radar selections; Prediction only when no detection is accepted": "Position aus CSV bei time,x,y-Eingaben. Erste Messung für die erste BR24-Messung; Messung aus CSV für spätere bereitgestellte Zuordnungen; Zugeordnet für ausgewählte Roh-Radardetektionen; Nur Prädiktion ohne akzeptierte Detektion",
        "Original radar-cycle counter or sorted position-row number; can differ from N when the start index is not 0. Plain position CSVs have no radar detection IDs or NIS": "Ursprünglicher Radarzykluszähler oder sortierte Positionszeilennummer; kann bei Startindex ungleich 0 von N abweichen. Reine Positions-CSVs haben keine Radar-Detektions-IDs oder NIS",
        "Cartesian measurement covariance entries in square meters, not forecast covariance": "Einträge der kartesischen Messkovarianz in Quadratmetern, keine Prognosekovarianz",
        "Plot display and uncertainty": "Plot-Darstellung und Unsicherheit",
        "Choose one metric above the trajectory. Click the diagram to select the nearest evaluated forecast origin. Follow metric time is off by default.": "Eine Metrik oberhalb der Trajektorie auswählen. Ein Klick im Diagramm wählt den nächsten ausgewerteten Prognoseursprung. Das Folgen der Metrikzeit ist standardmäßig deaktiviert.",
        "Apply commits the local display changes; Cancel discards unapplied edits. The non-modal editor keeps playback accessible": "Übernehmen speichert die lokalen Darstellungsänderungen; Abbrechen verwirft nicht übernommene Änderungen. Die Wiedergabe bleibt bei geöffnetem Editor zugänglich",
        "Display layers": "Darstellungsebenen",
        "Toggle the legend, reference trajectory, observations through N, current position, sampled paths, forecast median and mean. The blue history shows the filtered IMM positions": "Legende, Referenztrajektorie, Beobachtungen bis N, aktuelle Position, gezogene Trajektorien sowie Prognosemedian und -mittelwert ein- oder ausblenden. Der blaue Verlauf zeigt gefilterte IMM-Positionen",
        "Dashed red coordinate-wise median of each future CV/CTRV/CA position mixture, independent of the displayed path count; off by default. For a fused Gaussian-only backend, median equals mean": "Rot gestrichelter koordinatenweiser Median jeder zukünftigen CV/CTRV/CA-Positionsmischung, unabhängig von der dargestellten Trajektorienanzahl; standardmäßig ausgeblendet. Bei einem rein gaußschen fusionierten Backend sind Median und Mittelwert identisch",
        "Solid red fused IMM mean from the original backend; on by default. Mean and median can be shown together without restarting analysis": "Rot durchgezogener fusionierter IMM-Mittelwert aus dem ursprünglichen Backend; standardmäßig eingeblendet. Mittelwert und Median lassen sich ohne Analyseneustart gemeinsam anzeigen",
        "Each forecast step has the same distinct color as in the Bayesian Predictor and an h=step label. Stronger shading marks 50%, lighter shading marks 90% / 99%, with solid / dashed / dotted contour outlines. Toggle each level separately or hide the regions.": "Jeder Prognoseschritt hat dieselbe eigene Farbe wie im Bayesian Predictor und die Beschriftung h=Schritt. Eine kräftigere Füllung kennzeichnet 50%, eine hellere 90% / 99%; Konturränder sind durchgezogen / gestrichelt / gepunktet. Jedes Niveau lässt sich separat schalten oder alle Regionen ausblenden.",
        "Density regions": "Dichteregionen",
        "Approximate Gaussian IMM position distributions. Horizon views pool future steps and are not simultaneous trajectory probability bands": "Angenäherte gaußsche IMM-Positionsverteilungen. Horizontansichten fassen zukünftige Schritte zusammen und sind keine simultanen Wahrscheinlichkeitsbänder für Trajektorien",
        "Visible Y-axis range in meters for all views. The X-axis range adapts to the plot shape with equal spatial scale; subsequent manual zoom is retained.": "Sichtbarer Y-Achsenbereich in Metern für alle Ansichten. Der X-Achsenbereich passt sich bei gleichem räumlichem Maßstab der Plotform an; anschließender manueller Zoom bleibt erhalten.",
        "Mode probabilities": "Modellwahrscheinlichkeiten",
        "Forecast probabilities of the CV, CTRV and CA motion models": "Prognostizierte Wahrscheinlichkeiten der Bewegungsmodelle CV, CTRV und CA",
        "Forecast position covariance components Pxx, Pxy and Pyy in square meters for each future position; Pxy can be negative. The trajectory plot shows the corresponding 50% and 90% ellipses": "Komponenten Pxx, Pxy und Pyy der prognostizierten Positionskovarianz in Quadratmetern für jede zukünftige Position; Pxy kann negativ sein. Der Trajektorienplot zeigt die zugehörigen 50%- und 90%-Ellipsen",
        "Sampled IMM trajectories": "Gezogene IMM-Trajektorien",
        "Monte Carlo extension with uncertain posterior origins, model switches and process noise. Sample moments need not match the analytic IMM forecast exactly": "Monte-Carlo-Erweiterung mit unsicheren Posterior-Ausgangspositionen, Modellwechseln und Prozessrauschen. Sample-Momente müssen nicht exakt mit der analytischen IMM-Prognose übereinstimmen",
        "Forecast summaries / metrics": "Prognosezusammenfassungen / Metriken",
        "ADE, FDE and RMSE always evaluate the cached fused IMM mean, matching scripts/model_evaluation/imm.py. Energy Score, Gaussian NLPD and coverage use the Gaussian mean and covariance. Student-t NLPD uses ν = 5 with the same mean and covariance. No score changes when forecast lines are hidden or the displayed path count changes": "ADE, FDE und RMSE bewerten stets den gespeicherten fusionierten IMM-Mittelwert, entsprechend scripts/model_evaluation/imm.py. Energy Score, Gauß-NLPD und Abdeckung verwenden Gauß-Mittelwert und -Kovarianz. Student-t-NLPD nutzt ν = 5 mit denselben Momenten. Das Ausblenden von Prognoselinien oder Ändern der sichtbaren Trajektorienanzahl verändert keine Metrik",
        "Metrics view": "Metrikansicht",
        "Select Metrics below the plots for one score above the trajectory. Choose the score in Plot display. The curve uses a solid line without point markers; View → Metric Y axis selects linear (default) or symlog, including zero and negative scores.": "Unterhalb der Plots Metriken wählen, um eine Metrik oberhalb der Trajektorie anzuzeigen. Die Metrik wird in der Plot-Darstellung ausgewählt. Die Kurve ist durchgezogen und ohne Punktmarker; Ansicht → Metrik-Y-Achse wählt linear (Standard) oder symlog, einschließlich null und negativer Werte.",
        "On by default: a moving 60-second window follows the selected N. Adjust Window width in Plot display or disable following to show the full recording. Only computed forecasts are shown; the display never advances the tracker": "Standardmäßig folgt ein gleitendes 60-Sekunden-Fenster dem gewählten N. Die Fensterbreite in der Plot-Darstellung ändern oder das Folgen deaktivieren, um die gesamte Aufzeichnung anzuzeigen. Es erscheinen nur berechnete Prognosen; die Darstellung führt den Tracker nicht weiter",
        "Unsupported prediction uncertainty style.": "Nicht unterstützte Darstellung der Prognoseunsicherheit.",
        "Unsupported posterior representation.": "Nicht unterstützte Posterior-Darstellung.",
        "{field} must be a non-negative integer.": "{field} muss eine nicht negative ganze Zahl sein.",
        "{field} must be a positive integer.": "{field} muss eine positive ganze Zahl sein.",
        "{field} must be finite and non-negative.": "{field} muss endlich und nicht negativ sein.",
        "{field} must be a positive finite number.": "{field} muss eine positive endliche Zahl sein.",
    }
)


def normalize_language(language):
    """Accept the two explicitly supported presentation languages."""
    if language not in {"en", "de"}:
        raise ValueError("Language must be 'en' or 'de'.")
    return language


def _pattern(template):
    parts = []
    for literal, field, _format_spec, _conversion in Formatter().parse(template):
        parts.append(re.escape(literal))
        if field is not None:
            parts.append(f"(?P<{field}>.*?)")
    return re.compile("".join(parts), re.DOTALL)


def translate(text, language="en"):
    """Translate labels and complete templates; keep numbers and paths intact."""
    normalize_language(language)
    text = str(text)
    source = _ENGLISH.get(text, text)
    if source in TRANSLATIONS:
        return TRANSLATIONS[source] if language == "de" else source
    for english_pattern, german_pattern, english, german in _TEMPLATES:
        if "\n" in text and "\n" not in english:
            continue  # Keep one numeric template from consuming several labels.
        match = english_pattern.fullmatch(text) or german_pattern.fullmatch(text)
        if match is not None:
            fields = match.groupdict()
            if "field" in fields:
                fields["field"] = translate(fields["field"], language)
            return (german if language == "de" else english).format_map(fields)
    if "\n" in text:
        return "\n".join(translate(line, language) for line in text.split("\n"))
    if text.endswith(":"):
        return translate(text[:-1], language) + ":"
    for suffix in (" (derived)", " (abgeleitet)"):
        if text.endswith(suffix):
            return text[: -len(suffix)] + (
                " (abgeleitet)" if language == "de" else " (derived)"
            )
    return text


def widget_language(widget):
    """Resolve language from the owning application, without global state."""
    while widget is not None:
        attributes = getattr(widget, "__dict__", {})
        if "_trajectory_language" in attributes:
            return attributes["_trajectory_language"]
        widget = attributes.get("master")
    return "en"


def translate_for(widget, text):
    return translate(text, widget_language(widget))


def localize_widgets(widget, language=None):
    """Refresh display labels and dropdown captions while retaining field values."""
    if language is None:
        language = widget_language(widget)
        if language == "en":
            return
    normalize_language(language)
    pending = [widget]
    while pending:
        current = pending.pop()
        options = current.keys()
        if "text" in options:
            current.configure(text=translate(current.cget("text"), language))
            if current.winfo_class() == "Label" and int(current.cget("width")) > 0:
                original_wrap = vars(current).setdefault(
                    "_trajectory_wrap", current.cget("wraplength")
                )
                wrap = original_wrap
                if language == "de" and not int(original_wrap):
                    from tkinter import font as tkfont

                    font = tkfont.Font(root=current, font=current.cget("font"))
                    wrap = font.measure("0" * int(current.cget("width")))
                current.configure(wraplength=wrap)
        if current.winfo_class() in {"Tk", "Toplevel"}:
            current.title(translate(current.title(), language))
        if "textvariable" in options and current.winfo_class() in {"Label", "TLabel"}:
            variable = str(current.cget("textvariable"))
            if variable:
                current.setvar(variable, translate(current.getvar(variable), language))
        if "values" in options:
            choices = current.cget("values")
            selected = current.get()
            if selected in choices:
                current.configure(
                    values=tuple(translate(item, language) for item in choices)
                )
                translated = translate(selected, language)
                if translated != selected:
                    current.set(translated)
        pending.extend(current.winfo_children())


def localize_figure(figure, language):
    """Translate Matplotlib text artists without changing data or navigation."""
    for artist in figure.findobj(Text):
        text = artist.get_text()
        translated = translate(text, language)
        if translated != text:
            artist.set_text(translated)


_ENGLISH = {german: english for english, german in TRANSLATIONS.items()}
_TEMPLATES = tuple(
    (_pattern(english), _pattern(german), english, german)
    for english, german in TRANSLATIONS.items()
    if "{" in english
)
