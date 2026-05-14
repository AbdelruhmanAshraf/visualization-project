"""
========================================================================
 US Car Accidents Analysis Dashboard — Production Build
========================================================================
 A professional Dash application analyzing 7.7M+ US traffic accidents.
 Features: Parquet I/O, DBC light theme, 3-tab layout, 15 charts,
 dynamic KPIs, choropleth map, and Key Insights engine.

 Run:  python3 app.py
 Open: http://localhost:8051
========================================================================
"""

import dash
from dash import dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc
import pandas as pd

from data_loader import load_data, generate_insights
from charts import (
    empty_figure, fig_choropleth, fig_state_bar, fig_severity_pie,
    fig_weather_bar, fig_temp_hist, fig_correlation, fig_day_night,
    fig_distance_box, fig_visibility_box, fig_yearly, fig_monthly,
    fig_hourly, fig_day_of_week, fig_time_severity, fig_scatter,
)

# ══════════════════════════════════════════════════════════════════════
# APP INIT
# ══════════════════════════════════════════════════════════════════════
FONT_URL = "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"
ICONS_URL = "https://unpkg.com/@phosphor-icons/web"

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP, FONT_URL],
    external_scripts=[ICONS_URL],
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
app.title = "US Accidents Analytics"
server = app.server

# ── Load Data ──
try:
    df = load_data()
    data_error = None
except Exception as exc:
    df = pd.DataFrame()
    data_error = str(exc)

# ── Filter Options ──
if not df.empty:
    states = sorted(df["State"].dropna().unique())
    state_options = [{"label": "All States", "value": "All"}] + [
        {"label": s, "value": s} for s in states
    ]
    years = sorted(df["Year"].dropna().unique())
    year_options = [{"label": "All Years", "value": "All"}] + [
        {"label": str(int(y)), "value": int(y)} for y in years
    ]
else:
    state_options = [{"label": "All States", "value": "All"}]
    year_options = [{"label": "All Years", "value": "All"}]


# ══════════════════════════════════════════════════════════════════════
# LAYOUT COMPONENTS
# ══════════════════════════════════════════════════════════════════════
def kpi_card(id_val, id_label, icon_class, color_class, default_val="—", default_label=""):
    return html.Div(className="card-kpi", children=[
        html.Div(className=f"kpi-icon-container {color_class}", children=[
            html.I(className=icon_class)
        ]),
        html.Div(default_val, id=id_val, className="kpi-value"),
        html.Div(default_label, id=id_label, className="kpi-label"),
    ])


def chart_card(title, graph_id, height="400px"):
    return html.Div(className="chart-card", children=[
        html.Div(title, className="chart-title"),
        dcc.Graph(id=graph_id, config={"displayModeBar": False},
                  style={"height": height, "background": "transparent"}),
    ])


# ── Sidebar ──
sidebar = html.Div(className="sidebar-panel", style={
    "width": "300px", "position": "sticky", "top": "20px",
    "height": "fit-content", "flexShrink": 0,
}, children=[
    html.Div("FILTERS", style={
        "fontSize": "0.75rem", "fontWeight": "700", "color": "var(--text-dim)",
        "letterSpacing": "2px", "marginBottom": "24px",
    }),
    html.Label("State", style={"fontSize": "0.85rem", "fontWeight": "600", "color": "var(--text)", "marginBottom": "8px"}),
    dcc.Dropdown(id="selected-state", options=state_options, value=["All"],
                 multi=True, clearable=False,
                 style={"marginBottom": "24px"}),
    
    html.Label("Severity", style={"fontSize": "0.85rem", "fontWeight": "600", "color": "var(--text)", "marginBottom": "8px"}),
    html.Div(style={"padding": "0 10px 24px 10px"}, children=[
        dcc.RangeSlider(id="severity-filter", min=1, max=4, step=1, value=[1, 4],
                        marks={i: {"label": str(i), "style": {"color": "var(--text-dim)", "fontWeight": "500", "marginTop": "8px"}} for i in range(1, 5)})
    ]),
    
    html.Label("Year", style={"fontSize": "0.85rem", "fontWeight": "600", "color": "var(--text)", "marginBottom": "8px"}),
    dcc.Dropdown(id="selected-year", options=year_options, value="All",
                 clearable=False,
                 style={"marginBottom": "24px"}),
                 
    html.Hr(style={"borderColor": "var(--border-dark)", "margin": "32px 0"}),
    
    html.Div([
        html.Div("DATASET", style={"fontSize": "0.7rem", "color": "var(--text-dim)",
                                     "letterSpacing": "2px", "marginBottom": "12px", "fontWeight": "700"}),
        html.Div(f"{len(df):,} records" if not df.empty else "No data",
                 style={"fontSize": "1.1rem", "color": "var(--text)", "fontWeight": "700", "marginBottom": "4px"}),
        html.Div(f"{df['State'].nunique()} states across the US" if not df.empty else "",
                 style={"fontSize": "0.85rem", "color": "var(--text-dim)"}),
    ]),
])

# ── Tab 1: Overview ──
tab_overview = html.Div(style={"padding": "0"}, children=[
    dbc.Row([
        dbc.Col(kpi_card("kpi-total-val", "kpi-total-lbl", "ph-light ph-car", "icon-blue", "—", "Total Accidents"), md=3, sm=6),
        dbc.Col(kpi_card("kpi-sev-val", "kpi-sev-lbl", "ph-light ph-warning-circle", "icon-orange", "—", "Avg Severity"), md=3, sm=6),
        dbc.Col(kpi_card("kpi-states-val", "kpi-states-lbl", "ph-light ph-map-pin", "icon-purple", "—", "States"), md=3, sm=6),
        dbc.Col(kpi_card("kpi-cities-val", "kpi-cities-lbl", "ph-light ph-buildings", "icon-teal", "—", "Cities"), md=3, sm=6),
    ], className="g-4 mb-4"),
    chart_card("US Accident Distribution by State", "fig-choropleth", "450px"),
    dbc.Row([
        dbc.Col(chart_card("Top States by Accident Count", "fig-state-bar"), md=7),
        dbc.Col(chart_card("Severity Distribution", "fig-severity-pie"), md=5),
    ], className="g-4"),
    html.Div(className="chart-card", children=[
        html.Div("KEY INSIGHTS", className="chart-title"),
        html.Div(id="insights-panel", children=[
            html.Div("Loading insights...", className="insight-item")
        ]),
    ]),
])

# ── Tab 2: Environmental ──
tab_environment = html.Div(children=[
    dbc.Row([
        dbc.Col(chart_card("Top Weather Conditions", "fig-weather"), md=6),
        dbc.Col(chart_card("Temperature Distribution", "fig-temp"), md=6),
    ], className="g-4"),
    dbc.Row([
        dbc.Col(chart_card("Correlation Heatmap", "fig-corr"), md=7),
        dbc.Col(chart_card("Day vs Night", "fig-daynight"), md=5),
    ], className="g-4"),
    dbc.Row([
        dbc.Col(chart_card("Distance by Severity", "fig-dist-box"), md=6),
        dbc.Col(chart_card("Visibility by Severity", "fig-vis-box"), md=6),
    ], className="g-4"),
])

# ── Tab 3: Time Analysis ──
tab_time = html.Div(children=[
    dbc.Row([
        dbc.Col(chart_card("Accidents per Year", "fig-yearly"), md=6),
        dbc.Col(chart_card("Monthly Trend", "fig-monthly"), md=6),
    ], className="g-4"),
    dbc.Row([
        dbc.Col(chart_card("Hourly Distribution", "fig-hourly"), md=6),
        dbc.Col(chart_card("Day of Week", "fig-dow"), md=6),
    ], className="g-4"),
    dbc.Row([
        dbc.Col(chart_card("Time of Day × Severity", "fig-time-sev"), md=6),
        dbc.Col(chart_card("Temp vs Distance Scatter", "fig-scatter"), md=6),
    ], className="g-4"),
])

# ── Main Layout ──
app.layout = html.Div([
    # Header
    html.Div(style={
        "padding": "40px 40px 20px", "maxWidth": "1400px", "margin": "0 auto",
    }, children=[
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "16px"}, children=[
            html.Div(html.I(className="ph-light ph-squares-four"), style={"fontSize": "2.5rem", "color": "var(--accent)"}),
            html.Div([
                html.H1("US Accidents Analytics", style={
                    "fontSize": "1.8rem", "fontWeight": "700", "margin": "0",
                    "color": "var(--text)", "letterSpacing": "-0.5px",
                }),
                html.Div("7.7M+ traffic incidents · 2016–2023", style={
                    "fontSize": "0.95rem", "color": "var(--text-dim)", "marginTop": "4px", "fontWeight": "500"
                }),
            ]),
        ]),
    ]),
    # Error banner
    html.Div(
        dbc.Alert(f"⚠️ {data_error}", color="danger", className="mt-3 mx-4")
        if data_error else html.Div(),
    ),
    # Body
    html.Div(style={
        "display": "flex", "gap": "32px", "padding": "16px 40px 40px",
        "maxWidth": "1400px", "margin": "0 auto",
    }, className="dashboard-flex", children=[
        sidebar,
        html.Div(style={"flex": "1", "minWidth": 0}, children=[
            dbc.Tabs(id="main-tabs", active_tab="overview", children=[
                dbc.Tab(tab_overview, tab_id="overview", label="Overview"),
                dbc.Tab(tab_environment, tab_id="environment", label="Environmental"),
                dbc.Tab(tab_time, tab_id="time", label="Time Analysis"),
            ], style={"marginBottom": "32px"}),
        ]),
    ]),
])


# ══════════════════════════════════════════════════════════════════════
# CALLBACKS
# ══════════════════════════════════════════════════════════════════════
@callback(
    # KPIs
    Output("kpi-total-val", "children"),
    Output("kpi-sev-val", "children"),
    Output("kpi-states-val", "children"),
    Output("kpi-cities-val", "children"),
    # Overview charts
    Output("fig-choropleth", "figure"),
    Output("fig-state-bar", "figure"),
    Output("fig-severity-pie", "figure"),
    Output("insights-panel", "children"),
    # Environmental charts
    Output("fig-weather", "figure"),
    Output("fig-temp", "figure"),
    Output("fig-corr", "figure"),
    Output("fig-daynight", "figure"),
    Output("fig-dist-box", "figure"),
    Output("fig-vis-box", "figure"),
    # Time charts
    Output("fig-yearly", "figure"),
    Output("fig-monthly", "figure"),
    Output("fig-hourly", "figure"),
    Output("fig-dow", "figure"),
    Output("fig-time-sev", "figure"),
    Output("fig-scatter", "figure"),
    # Inputs
    Input("selected-state", "value"),
    Input("severity-filter", "value"),
    Input("selected-year", "value"),
)
def update_dashboard(selected_state, severity_filter, selected_year):
    """Master callback — filters data and updates all 15 charts + KPIs + insights."""
    no = empty_figure
    blank = (
        "—", "—", "—", "—",
        no(), no(), no(), [html.Div("No data", className="insight-item")],
        no(), no(), no(), no(), no(), no(),
        no(), no(), no(), no(), no(), no(),
    )

    if df.empty:
        return blank

    if not selected_state:
        selected_state = ["All"]
    if not severity_filter or len(severity_filter) != 2:
        severity_filter = [1, 4]

    # ── Filter ──
    mask = df["Severity"].between(severity_filter[0], severity_filter[1])
    if "All" not in selected_state:
        mask &= df["State"].isin(selected_state)
    if selected_year != "All":
        mask &= df["Year"] == int(selected_year)

    fdf = df.loc[mask]
    if fdf.empty:
        return blank

    # ── Sample for heavy charts (box plots, histograms) ──
    MAX_HEAVY = 500_000
    if len(fdf) > MAX_HEAVY:
        fdf_sampled = fdf.sample(n=MAX_HEAVY, random_state=42)
    else:
        fdf_sampled = fdf

    # ── KPIs (use full data for accurate counts) ──
    kpi1 = f"{len(fdf):,}"
    kpi2 = f"{fdf['Severity'].mean():.2f}"
    kpi3 = f"{fdf['State'].nunique()}"
    kpi4 = f"{fdf['City'].nunique():,}"

    # ── Insights ──
    insights_list = generate_insights(fdf)
    insights_ui = [html.Div(dcc.Markdown(i), className="insight-item") for i in insights_list]

    return (
        kpi1, kpi2, kpi3, kpi4,
        # Overview — aggregated charts use full data
        fig_choropleth(fdf), fig_state_bar(fdf), fig_severity_pie(fdf), insights_ui,
        # Environmental — heavy charts use sampled data
        fig_weather_bar(fdf), fig_temp_hist(fdf_sampled), fig_correlation(fdf_sampled),
        fig_day_night(fdf), fig_distance_box(fdf_sampled), fig_visibility_box(fdf_sampled),
        # Time — aggregated charts use full data
        fig_yearly(fdf), fig_monthly(fdf), fig_hourly(fdf),
        fig_day_of_week(fdf), fig_time_severity(fdf), fig_scatter(fdf),
    )


if __name__ == "__main__":
    app.run(debug=False, port=8051, dev_tools_silence_routes_logging=True)

