"""
Chart Factory Module — All 15 visualizations with docstrings for oral defense.
"""
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# ── Theme Constants ──
BG = "rgba(0,0,0,0)"
PAPER = "rgba(0,0,0,0)"
GRID = "rgba(0,0,0,0.04)"
TEXT_COLOR = "#1d1d1f"
ACCENT = "#007aff"
ACCENT2 = "#34c759"
ACCENT3 = "#ff2d55"
COLORS_SEQ = ["#007aff", "#5ac8fa", "#ff3b30", "#ff9500", "#af52de"]
TEMPLATE = "plotly_white"


def _style(fig, margin=None):
    """Apply consistent Apple light theme styling to all figures."""
    fig.update_layout(
        template=TEMPLATE,
        paper_bgcolor=PAPER, plot_bgcolor=BG,
        font=dict(family="Inter, -apple-system, sans-serif", color=TEXT_COLOR, size=12),
        margin=margin or dict(l=40, r=20, t=40, b=40),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        coloraxis_colorbar=dict(tickfont=dict(color=TEXT_COLOR)),
    )
    return fig


def empty_figure(title="No data available"):
    fig = go.Figure()
    fig.add_annotation(text=title, xref="paper", yref="paper",
                       x=0.5, y=0.5, showarrow=False, font=dict(size=16, color=TEXT_COLOR))
    fig.update_layout(template=TEMPLATE, paper_bgcolor=PAPER, plot_bgcolor=BG,
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


# ══════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════

def fig_choropleth(df):
    """
    🗺️ Choropleth Map: US accident density by state.
    RATIONALE: Choropleth maps are the standard for showing geographic
    distribution of a metric across political boundaries.
    ORAL DEFENSE: "We use a choropleth to instantly reveal accident
    hotspots — California, Texas, and Florida dominate visually."
    """
    state_counts = df["State"].value_counts().reset_index()
    state_counts.columns = ["State", "Accidents"]
    fig = px.choropleth(
        state_counts, locations="State", locationmode="USA-states",
        color="Accidents", scope="usa",
        color_continuous_scale=["#f2f2f7", "#cce0ff", "#5ac8fa", "#007aff", "#004080"],
    )
    fig.update_layout(
        geo=dict(bgcolor="rgba(0,0,0,0)", lakecolor="rgba(0,0,0,0)",
                 landcolor="#e5e5ea", subunitcolor="#ffffff"),
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAPER, font=dict(color=TEXT_COLOR, family="Inter"),
        coloraxis_colorbar=dict(title="Count", tickfont=dict(color=TEXT_COLOR),
                                 title_font=dict(color=TEXT_COLOR)),
    )
    return fig


def fig_state_bar(df):
    """
    📊 Horizontal Bar: Top 15 states by accident count.
    RATIONALE: Horizontal bars allow easy label reading for state names.
    """
    data = df["State"].value_counts().head(15).sort_values()
    fig = px.bar(x=data.values, y=data.index, orientation="h",
                 color=data.values, color_continuous_scale=["#5ac8fa", "#007aff"])
    fig.update_layout(yaxis_title="", xaxis_title="Accidents", coloraxis_showscale=False)
    return _style(fig)


def fig_severity_pie(df):
    """
    🍩 Donut Chart: Severity level distribution.
    RATIONALE: Pie/donut charts show proportion of a whole — ideal for
    categorical distributions with few categories (4 severity levels).
    """
    data = df["Severity"].value_counts().reset_index()
    data.columns = ["Severity", "Count"]
    data["Severity"] = data["Severity"].astype(str)
    fig = px.pie(data, names="Severity", values="Count", hole=0.55,
                 color_discrete_sequence=COLORS_SEQ)
    fig.update_traces(textinfo="percent+label", textfont_size=12)
    return _style(fig)


# ══════════════════════════════════════════════════════════════════════
# TAB 2 — ENVIRONMENTAL FACTORS
# ══════════════════════════════════════════════════════════════════════

def fig_weather_bar(df):
    """
    ☁️ Horizontal Bar: Top 10 weather conditions.
    ORAL DEFENSE: "Clear and Overcast dominate — severe weather like
    fog or snow is less frequent but may correlate with higher severity."
    """
    data = df["Weather_Condition"].value_counts().head(10).sort_values()
    fig = px.bar(x=data.values, y=data.index, orientation="h",
                 color=data.values, color_continuous_scale=["#5ac8fa", "#007aff"])
    fig.update_layout(yaxis_title="", xaxis_title="Count", coloraxis_showscale=False)
    return _style(fig)


def fig_temp_hist(df):
    """
    🌡️ Histogram: Temperature distribution at accident time.
    RATIONALE: Histograms reveal the shape of continuous distributions —
    we expect a peak around 60–80°F (comfortable driving temps).
    """
    fig = px.histogram(df, x="Temperature(F)", nbins=60,
                       color_discrete_sequence=[ACCENT])
    fig.update_layout(xaxis_title="Temperature (°F)", yaxis_title="Count")
    return _style(fig)


def fig_correlation(df):
    """
    🔥 Heatmap: Correlation matrix of numeric variables.
    RATIONALE: Heatmaps reveal linear relationships between variables.
    ORAL DEFENSE: "Low correlations suggest accidents are multi-factorial —
    no single variable is a strong predictor of severity."
    """
    cols = ["Severity", "Temperature(F)", "Visibility(mi)",
            "Distance(mi)", "Humidity(%)", "Wind_Speed(mph)"]
    valid = [c for c in cols if c in df.columns]
    corr = df[valid].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale=["#f2f2f7", "#007aff"],
                    aspect="auto")
    fig.update_layout(xaxis_title="", yaxis_title="")
    return _style(fig)


def fig_day_night(df):
    """
    ☀️🌙 Pie: Day vs Night accidents.
    ORAL DEFENSE: "Despite fewer driving hours at night, the proportion
    of nighttime accidents is notable — suggesting higher per-hour risk."
    """
    data = df["Sunrise_Sunset"].value_counts().reset_index()
    data.columns = ["Period", "Count"]
    fig = px.pie(data, names="Period", values="Count", hole=0.5,
                 color_discrete_sequence=[ACCENT, ACCENT2, ACCENT3])
    fig.update_traces(textinfo="percent+label")
    return _style(fig)


def fig_distance_box(df):
    """
    📦 Box Plot: Distance(mi) by Severity level.
    RATIONALE: Box plots expose median, IQR, and outliers — far richer
    than a simple bar chart of means.
    ORAL DEFENSE: "Severity 4 shows significant outliers in distance,
    indicating major highway closures from severe accidents."
    """
    tmp = df[["Severity", "Distance(mi)"]].copy()
    tmp["Severity"] = tmp["Severity"].astype(str)
    fig = px.box(tmp, x="Severity", y="Distance(mi)",
                 color="Severity", color_discrete_sequence=COLORS_SEQ)
    fig.update_layout(showlegend=False)
    return _style(fig)


def fig_visibility_box(df):
    """
    👁️ Box Plot: Visibility(mi) by Severity.
    ORAL DEFENSE: "Surprisingly, most accidents happen in good visibility,
    suggesting driver behavior matters more than weather visibility."
    """
    tmp = df[["Severity", "Visibility(mi)"]].copy()
    tmp["Severity"] = tmp["Severity"].astype(str)
    fig = px.box(tmp, x="Severity", y="Visibility(mi)",
                 color="Severity", color_discrete_sequence=COLORS_SEQ)
    fig.update_layout(showlegend=False)
    return _style(fig)


# ══════════════════════════════════════════════════════════════════════
# TAB 3 — TIME ANALYSIS
# ══════════════════════════════════════════════════════════════════════

def fig_yearly(df):
    """📅 Bar: Accidents per year — reveals dataset growth and real trends."""
    data = df.groupby("Year").size().reset_index(name="Count")
    fig = px.bar(data, x="Year", y="Count", color="Count",
                 color_continuous_scale=["#5ac8fa", "#007aff"])
    fig.update_layout(coloraxis_showscale=False, xaxis=dict(dtick=1))
    return _style(fig)


def fig_monthly(df):
    """📈 Line: Monthly trend — reveals seasonal patterns (winter peaks)."""
    data = df.groupby("Month").size().reset_index(name="Count")
    fig = px.line(data, x="Month", y="Count", markers=True,
                  color_discrete_sequence=[ACCENT])
    fig.update_layout(xaxis=dict(dtick=1))
    return _style(fig)


def fig_hourly(df):
    """⏰ Area: Hourly distribution — shows clear AM/PM rush-hour peaks."""
    data = df.groupby("Hour").size().reset_index(name="Count")
    fig = px.area(data, x="Hour", y="Count", color_discrete_sequence=[ACCENT])
    fig.update_layout(xaxis=dict(dtick=2))
    return _style(fig)


def fig_day_of_week(df):
    """📅 Bar: Day of week — weekdays dominate due to commute traffic."""
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    data = df.groupby("DayOfWeek").size().reset_index(name="Count")
    data["DayOfWeek"] = pd.Categorical(data["DayOfWeek"], categories=order, ordered=True)
    data = data.sort_values("DayOfWeek")
    fig = px.bar(data, x="DayOfWeek", y="Count", color="Count",
                 color_continuous_scale=["#5ac8fa", "#007aff"])
    fig.update_layout(xaxis_title="", coloraxis_showscale=False)
    return _style(fig)


def fig_time_severity(df):
    """🌙 Grouped Bar: Time of Day vs Severity."""
    data = df.groupby(["Time_of_Day", "Severity"]).size().reset_index(name="Count")
    data["Severity"] = data["Severity"].astype(str)
    fig = px.bar(data, x="Time_of_Day", y="Count", color="Severity",
                 barmode="group", color_discrete_sequence=COLORS_SEQ)
    fig.update_layout(xaxis_title="")
    return _style(fig)


def fig_scatter(df):
    """
    🔍 Scatter: Temperature vs Distance, colored by Severity, sized by Visibility.
    RATIONALE: Scatter plots reveal multi-dimensional relationships.
    We sample 3000 points for performance.
    """
    sample = df.sample(n=min(len(df), 3000), random_state=42)
    sample = sample.dropna(subset=["Temperature(F)", "Distance(mi)", "Visibility(mi)"])
    sample.loc[sample["Visibility(mi)"] <= 0, "Visibility(mi)"] = 0.1
    if sample.empty:
        return empty_figure()
    tmp = sample.copy()
    tmp["Severity"] = tmp["Severity"].astype(str)
    fig = px.scatter(tmp, x="Temperature(F)", y="Distance(mi)",
                     color="Severity", size="Visibility(mi)",
                     hover_data=["City"], opacity=0.7,
                     color_discrete_sequence=COLORS_SEQ)
    return _style(fig)
