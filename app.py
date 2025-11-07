import numpy as np
import pandas as pd
from dash import Dash, dcc, html, Input, Output
import plotly.graph_objs as go

# -------------------------------------------------------------------
# 1) Cargar CSV
# -------------------------------------------------------------------
df_result = pd.read_csv("exposition_dash.csv")

# Si 'count' está como índice, lo pasamos a columna:
if "count" not in df_result.columns:
    df_result = df_result.copy()
    df_result["count"] = df_result.index

# Asegurar orden y tipos
df_result = df_result.sort_values("count").reset_index(drop=True)
country_cols = [c for c in df_result.columns if c != "count"]
df_result[country_cols] = df_result[country_cols].apply(pd.to_numeric, errors="coerce")

# Rango seguro para slider
min_count = int(np.nanmin(df_result["count"]))
max_count = int(np.nanmax(df_result["count"]))
min_count = max(0, min_count)
max_count = min(100, max_count)

# -------------------------------------------------------------------
# 2) Interpolación por umbral (0..100)
# -------------------------------------------------------------------
def interpolate_shares(thr):
    counts = df_result["count"].to_numpy(dtype=float)
    shares = {}

    for c in country_cols:
        y = df_result[c].to_numpy(dtype=float)

        if thr <= counts.min():
            shares[c] = 100.0
            continue
        if thr >= counts.max():
            shares[c] = 0.0
            continue

        i = np.searchsorted(counts, thr, side="left")
        if counts[i] == thr:
            shares[c] = float(y[i])
            continue

        x0, x1 = counts[i-1], counts[i]
        y0, y1 = y[i-1], y[i]

        if x1 == x0:
            shares[c] = float(y0)
        else:
            t = (thr - x0) / (x1 - x0)
            shares[c] = float(y0 + t * (y1 - y0))

    return shares

# -------------------------------------------------------------------
# 3) App Dash
# -------------------------------------------------------------------
app = Dash(__name__)
server = app.server
app.title = "Población expuesta a la IA generativa por país"

app.layout = html.Div(
    style={
        "maxWidth": "1100px",
        "margin": "0 auto",
        "fontFamily": "system-ui, -apple-system, Segoe UI, Roboto"
    },
    children=[
        html.H2("Población ocupada expuesta a la IA generativa por país",
                style={"marginTop": "20px"}),

        html.Div([
            html.Label("Umbral de exposición (0–100):", style={"fontWeight": 600}),
            dcc.Slider(
                id="thr-slider",
                min=0, max=100, step=1, value=10,
                marks={i: str(i) for i in range(0, 101, 10)},
                tooltip={"placement": "bottom", "always_visible": True},
            ),
        ], style={"marginTop": "10px", "marginBottom": "18px"}),

        html.Div(id="thr-display",
                 style={"marginBottom": "8px", "fontWeight": 600}),
        dcc.Graph(id="bars-graph", config={"displayModeBar": True}),
        html.Div("Cada barra muestra el % de población con exposición ≥ umbral.",
                 style={"color": "#555", "fontSize": "14px"}),
    ]
)

# -------------------------------------------------------------------
# 4) Callback
# -------------------------------------------------------------------
@app.callback(
    Output("bars-graph", "figure"),
    Output("thr-display", "children"),
    Input("thr-slider", "value"),
)
def update_chart(thr):
    shares = interpolate_shares(thr)
    paises = list(shares.keys())
    valores = [shares[p] for p in paises]

    # Ordenar de mayor a menor
    order = np.argsort(valores)[::-1]
    paises = [paises[i] for i in order]
    valores = [valores[i] for i in order]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=valores,
        y=paises,
        orientation="h",
        text=[f"{v:.2f}%" for v in valores],
        textposition="auto",
        hovertemplate="<b>%{y}</b><br>%{x:.2f}%<extra></extra>"
    ))

    fig.update_layout(
        title=f"Exposición ≥ {thr}% de las tareas por país",
        xaxis_title="Porcentaje de población",
        xaxis=dict(range=[0, 100]),
        margin=dict(l=90, r=30, t=60, b=50),
        height=560,
    )

    subtitle = f""
    return fig, subtitle

# -------------------------------------------------------------------
# 5) Main
# -------------------------------------------------------------------
if __name__ == "__main__":
    app.run_server(debug=True, host="0.0.0.0", port=8050)

server = app.server
