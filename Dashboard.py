"""Dashboard de Dash + Plotly: ¿Qué hace que un show de streaming sea un hit?

Dataset: https://www.kaggle.com/datasets/vedauv/what-makes-a-netflix-show-a-hit-6000-titles
Ejecutar:  python dashboard.py   y abrir http://127.0.0.1:8050
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

# ---------------------------------------------------------------- Datos
RUTA_LOCAL = Path(__file__).parent / "streaming_show_hits.csv"
URL = "https://raw.githubusercontent.com/Camimonza/Dashboards-Plotly/refs/heads/main/streaming_show_hits.csv"
df = pd.read_csv(RUTA_LOCAL if RUTA_LOCAL.exists() else URL)

# ---------------------------------------------------------------- Paletas
base = "#E30B13"
comp = ["#E30B13", "#0AE3DA"]  # Complementario
analogo = ["#E30A7F", "#E30B13", "#E36E0A"]  # Análogo
triadico = ["#E30B13", "#13E30A", "#0A13E3"]  # Triádico
comp_div = ["#E30B13", "#0AE36F", "#0A7EE3"]  # Complementarios divididos
tetradico = ["#E30B13", "#7FE30A", "#0AE3DA", "#6E0AE3"]  # Tetrádico
monocromatico = ["#330204", "#660408", "#99070C", "#CC0911", "#FF0C15"]  # Monocromático

# ---------------------------------------------------------------- Gráficos
def grafica_1(df):
    df_vistas = df.groupby("release_year", as_index=False)["views_28d_m"].mean()

    etiquetas = {
        "release_year": "Año de lanzamiento",
        "views_28d_m": "Vistas promedio (Millones)",
    }

    fig = px.line(
        df_vistas,
        x="release_year",
        y="views_28d_m",
        markers=True,
        color_discrete_sequence=[base],
        labels=etiquetas,
        title="Las vistas promedio alcanzan su punto más alto en 2024: de 6.86M a 8.42M",
    )
    return fig


def grafica_2(df):
    etiquetas = {
        "budget_musd": "Presupuesto (Millones USD)",
        "views_28d_m": "Vistas 28 días (Millones)",
    }

    fig = px.scatter(
        df,
        x="budget_musd",
        y="views_28d_m",
        color_discrete_sequence=[base],
        marginal_x="rug",
        marginal_y="rug",
        hover_name="title",
        hover_data=["content_type", "imdb_rating"],
        labels=etiquetas,
        title="En escala lineal, la mayoría de títulos de bajo presupuesto se amontonan a la izquierda",
    )

    fig.add_annotation(
        x=19.3,
        y=346.58,
        text="Máximo: Hidden Dawn (346.58M)",
        showarrow=True,
        arrowhead=2,
    )
    return fig


def grafica_3(df):
    etiquetas = {
        "budget_musd": "Presupuesto (Millones USD, escala log)",
        "views_28d_m": "Vistas 28 días (Millones)",
        "content_type": "Tipo",
    }

    fig = px.scatter(
        df,
        x="budget_musd",
        y="views_28d_m",
        color="content_type",
        size="social_buzz_k",
        color_discrete_sequence=comp_div,
        size_max=40,
        hover_name="title",
        hover_data={"social_buzz_k": ":,.1f", "imdb_rating": True},
        log_x=True,
        labels=etiquetas,
        title="Mayor presupuesto y buzz social se asocian con más vistas (r = 0.26 en escala log)",
    )

    fig.add_annotation(
        x=42.6,
        y=277.0,
        text="Alto buzz y presupuesto: Dark Outpost",
        showarrow=True,
        arrowhead=2,
    )
    return fig


def grafica_4(df):
    vistas_genero = df.groupby("genre", as_index=False)["views_28d_m"].sum()
    vistas_genero = vistas_genero.sort_values("views_28d_m")

    fig = px.bar(
        vistas_genero,
        x="views_28d_m",
        y="genre",
        orientation="h",
        text_auto=",.0f",
        color="views_28d_m",
        color_continuous_scale=monocromatico,
        hover_data={"views_28d_m": ":,.2f"},
        labels={"views_28d_m": "Vistas acumuladas (millones)", "genre": "Género"},
        title="Drama reúne ~8,901 millones de vistas: liderando todo el catálogo",
    )

    fig.add_annotation(
        x=8900.56, y="Drama", text="Género líder", showarrow=True, arrowhead=2, ax=45, ay=0
    )
    fig.update_coloraxes(showscale=False)
    return fig


def grafica_5(df):
    df_2024 = df[df["release_year"] == 2024]
    etiquetas = {
        "content_type": "Tipo de contenido",
        "imdb_rating": "Calificación IMDb",
    }

    fig = px.strip(
        df_2024,
        x="content_type",
        y="imdb_rating",
        color="content_type",
        color_discrete_sequence=triadico,
        hover_name="title",
        hover_data=["genre", "views_28d_m"],
        labels=etiquetas,
        title="4 de los 5 títulos con menor calificación IMDb en 2024 son películas",
    )

    fig.add_annotation(
        x="Movie", y=4.2, text="Mínimo: Savage Vault (4.2)", showarrow=True, arrowhead=2
    )
    fig.update_layout(showlegend=False)
    return fig


def grafica_6(df):
    cols = {
        "views_28d_m": "Vistas 28d",
        "imdb_rating": "IMDb",
        "social_buzz_k": "Buzz social",
        "star_power": "Star power",
        "budget_musd": "Presupuesto",
        "marketing_musd": "Marketing",
        "weeks_in_top10": "Semanas Top 10",
        "runtime_min": "Duración",
    }
    corr = df[list(cols)].rename(columns=cols).corr().round(2)

    fig = px.imshow(
        corr,
        text_auto=".2f",
        zmin=-1,
        zmax=1,
        color_continuous_scale=[comp[1], "#FFFFFF", comp[0]],  # complementario divergente
        aspect="auto",
        title=f"El buzz social es el mejor predictor de vistas (r = {corr.loc['Vistas 28d', 'Buzz social']:.2f}); el presupuesto apenas pesa (r = {corr.loc['Vistas 28d', 'Presupuesto']:.2f})",
    )
    fig.add_annotation(
        x="Marketing",
        y="Presupuesto",
        text=f"Presupuesto y marketing casi duplican información (r = {corr.loc['Presupuesto', 'Marketing']:.2f})",
        showarrow=True,
        arrowhead=2,
        ax=-120,
        ay=-70,
        bgcolor="white",
    )
    fig.update_layout(coloraxis_colorbar_title="r de Pearson")
    return fig


def grafica_7(df):
    orden = ["TV-Y", "TV-PG", "TV-14", "TV-MA"]
    etiquetas = {
        "maturity_rating": "Clasificación de edad",
        "views_28d_m": "Vistas 28 días (Millones, escala log)",
    }
    med = df.groupby("maturity_rating")["views_28d_m"].median()

    fig = px.box(
        df,
        x="maturity_rating",
        y="views_28d_m",
        color="maturity_rating",
        color_discrete_sequence=tetradico,  # tetrádico: una categoría = un tono
        category_orders={"maturity_rating": orden},
        points="outliers",
        log_y=True,
        hover_name="title",
        hover_data=["genre", "content_type", "imdb_rating"],
        labels=etiquetas,
        title=f"La clasificación de edad casi no afecta las vistas: medianas entre {med.min():.1f}M y {med.max():.1f}M",
    )
    fig.add_annotation(
        x=df.loc[df["views_28d_m"].idxmax(), "maturity_rating"],
        y=np.log10(df["views_28d_m"].max()),
        text=f"Máximo: {df.loc[df['views_28d_m'].idxmax(), 'title']} ({df['views_28d_m'].max():.0f}M)",
        showarrow=True,
        arrowhead=2,
        ax=90,
        ay=10,
    )
    fig.update_layout(showlegend=False)
    return fig


def grafica_8(df):
    t = df.groupby(["country_of_origin", "content_type"], as_index=False).agg(
        vistas=("views_28d_m", "sum"),
        titulos=("title_id", "count"),
        promedio=("views_28d_m", "mean"),
    )
    total = t["vistas"].sum()
    pct_us = t.loc[t["country_of_origin"] == "United States", "vistas"].sum() / total * 100

    fig = px.treemap(
        t,
        path=[px.Constant("Mundo"), "country_of_origin", "content_type"],
        values="vistas",
        color="promedio",
        color_continuous_scale=monocromatico,
        hover_data={"titulos": True, "promedio": ":.2f"},
        labels={
            "vistas": "Vistas acumuladas (M)",
            "promedio": "Vistas promedio por título (M)",
            "titulos": "Títulos",
        },
        title=f"Estados Unidos concentra el {pct_us:.0f}% de las vistas del catálogo",
    )
    fig.update_traces(textinfo="label+value", texttemplate="%{label}<br>%{value:,.0f}M")
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=1,
        y=-0.06,
        text="Tamaño = vistas acumuladas · Color = vistas promedio por título",
        showarrow=False,
        xanchor="right",
    )
    return fig


def grafica_9(df):
    d = df.assign(Resultado=df["top10_hit"].map({1: "Hit (Top 10)", 0: "No hit"}))
    m = d.groupby("Resultado")["imdb_rating"].mean()

    fig = px.histogram(
        d,
        x="imdb_rating",
        color="Resultado",
        marginal="rug",
        barmode="overlay",
        opacity=0.65,
        nbins=40,
        histnorm="probability density",
        color_discrete_map={"Hit (Top 10)": comp[0], "No hit": comp[1]},  # complementario
        hover_name="title",
        hover_data=["genre", "views_28d_m"],
        labels={"imdb_rating": "Calificación IMDb", "density": "Densidad"},
        title=f"Los hits promedian {m['Hit (Top 10)']:.1f} en IMDb frente a {m['No hit']:.1f} de los no-hits",
    )
    fig.add_vline(
        x=m["Hit (Top 10)"],
        line_dash="dash",
        line_color=comp[0],
        annotation_text=f"Media hits: {m['Hit (Top 10)']:.2f}",
        annotation_position="top right",
        row=2,
        col=1,
    )
    fig.add_vline(
        x=m["No hit"],
        line_dash="dash",
        line_color=comp[1],
        annotation_text=f"Media no-hits: {m['No hit']:.2f}",
        annotation_position="top left",
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Densidad", row=2, col=1)
    return fig


def grafica_10(df):
    niveles = ["0–2", "2–4", "4–6", "6–10"]
    d = df.assign(
        nivel=pd.cut(df["star_power"], [-0.01, 2, 4, 6, 10], labels=niveles).astype(str)
    )
    t = (
        d.groupby(["nivel", "content_type"], as_index=False)
        .agg(tasa=("top10_hit", "mean"), titulos=("title_id", "count"))
    )
    t["tasa"] = t["tasa"] * 100
    glob = d.groupby("nivel")["top10_hit"].mean() * 100

    fig = px.bar(
        t,
        x="nivel",
        y="tasa",
        color="content_type",
        barmode="group",
        color_discrete_sequence=analogo,  # análogo: tres formatos emparentados
        category_orders={"nivel": niveles},
        hover_data={"titulos": True, "tasa": ":.1f"},
        labels={
            "nivel": "Nivel de star power",
            "tasa": "% de títulos que llegan al Top 10",
            "content_type": "Tipo",
            "titulos": "Títulos",
        },
        title=f"Más star power, más hits: la tasa sube de {glob.iloc[0]:.0f}% a {glob.iloc[-1]:.0f}% en el nivel más alto",
    )
    fig.add_hline(
        y=d["top10_hit"].mean() * 100,
        line_dash="dash",
        annotation_text=f"Promedio global: {d['top10_hit'].mean() * 100:.1f}%",
        annotation_position="top left",
    )
    return fig


GRAFICAS = {1: grafica_1, 2: grafica_2, 3: grafica_3, 4: grafica_4, 5: grafica_5, 6: grafica_6, 7: grafica_7, 8: grafica_8, 9: grafica_9, 10: grafica_10}

# ---------------------------------------------------------------- Descripciones
DESCRIPCIONES = {
    1: '**Qué se muestra:** el promedio de vistas a 28 días (en millones) de los títulos agrupados por año de lanzamiento, de 2015 a 2025.\n\n**Conclusión:** no hay una tendencia fuerte: el promedio oscila entre 6.86M (2015) y 8.42M (2024). El mínimo es 2015 y el máximo 2024, aunque 2018 (8.23M) ya había marcado un pico previo; en 2025 baja a 7.51M. El año de lanzamiento por sí solo explica muy poco del desempeño (correlación con las vistas ≈ 0.02).',
    2: '**Qué se muestra:** cada punto es un título; el eje X es el presupuesto y el eje Y las vistas a 28 días. Los *rugs* en los márgenes marcan dónde se concentran los datos y el *hover* muestra título, tipo y calificación IMDb.\n\n**Conclusión:** en escala lineal casi todos los títulos se amontonan en la esquina inferior izquierda: el 76% tiene presupuesto menor a 20M y la mediana es 10.7M. Un presupuesto alto no garantiza vistas, y el máximo del catálogo (Hidden Dawn, 346.58M de vistas) tuvo un presupuesto de solo 19.3M. La escala lineal oculta la relación, por eso el siguiente gráfico usa escala logarítmica.',
    3: '**Qué se muestra:** la misma relación presupuesto–vistas pero con eje X logarítmico, color por tipo de contenido y tamaño de burbuja según el buzz social (en miles).\n\n**Conclusión:** al usar escala log aparece una relación positiva (r = 0.26 en log-log), pero moderada. Las burbujas más grandes (más buzz social) se ubican arriba, lo que sugiere que el buzz explica más que el presupuesto: entre buzz y vistas la correlación log-log sube a 0.76. Dark Outpost es un ejemplo de alto presupuesto y alto buzz con vistas muy por encima del resto.',
    4: '**Qué se muestra:** vistas acumuladas (suma en millones) por género, ordenadas de menor a mayor; la intensidad del rojo refuerza la magnitud.\n\n**Conclusión:** Drama lidera con 8,901M, seguido de Comedy (6,063M) y Thriller (5,983M). Ojo: Drama también es el género con más títulos (1,114), así que parte de su liderazgo es volumen y no necesariamente mejor rendimiento por título. Por vistas promedio por título el orden cambia: Crime (9.3M) encabeza la lista.',
    5: '**Qué se muestra:** calificación IMDb de cada título lanzado en 2024 (559 títulos), separada por tipo de contenido (película, serie, documental). Cada punto es un título y el *hover* muestra género y vistas.\n\n**Conclusión:** las calificaciones medias son muy parecidas entre tipos (Movie 6.39, Series 6.30, Documentary 6.29), pero los extremos bajos son sobre todo películas: 4 de los 5 títulos con peor calificación en 2024 son *Movie* (el mínimo es 4.2, empatado entre Savage Vault y Shattered Vault).',
    6: '**Qué se muestra:** matriz de correlación de Pearson entre las variables numéricas principales. Rojo = correlación positiva, cian = negativa (esquema complementario divergente), blanco = sin relación.\n\n**Conclusión:** el buzz social es la variable más ligada a las vistas (r = 0.63), seguida de IMDb (0.46) y las semanas en el Top 10 (0.44). El presupuesto (0.18) y el marketing (0.20) pesan poco, y presupuesto y marketing están casi duplicados entre sí (r = 0.85). La duración no tiene relación con las vistas (-0.03).',
    7: '**Qué se muestra:** distribución de vistas a 28 días (escala log) por clasificación de edad. La caja marca mediana y cuartiles; los puntos son valores atípicos con *hover* de título, género y IMDb.\n\n**Conclusión:** la clasificación de edad prácticamente no cambia el rendimiento: las medianas van de 4.1M a 4.4M (TV-Y 4.14M, TV-PG 4.13M, TV-14 4.37M, TV-MA 4.26M). En todas las categorías hay hits extremos muy por encima de la caja, por lo que el éxito depende más de factores como buzz y calificación que del público objetivo.',
    8: '**Qué se muestra:** *treemap* jerárquico país de origen → tipo de contenido. El tamaño de cada bloque son las vistas acumuladas y el color (escala monocromática) la vista promedio por título.\n\n**Conclusión:** Estados Unidos concentra 38% de las vistas (17,346M de 46,072M), seguido de Reino Unido (12%) e India (9%). Buena parte de esa ventaja es volumen de títulos; la diferencia en vistas promedio entre países es mucho menor (de 6.5M a 8.9M por título).',
    9: '**Qué se muestra:** distribución de la calificación IMDb para títulos que llegaron al Top 10 (rojo) frente a los que no (cian), con *rug plot* arriba y líneas punteadas en las medias.\n\n**Conclusión:** los hits están desplazados hacia calificaciones más altas: media de 6.80 frente a 6.12 de los no-hits. Las distribuciones se traslapan bastante, así que una buena calificación ayuda pero no garantiza llegar al Top 10; entre los títulos con IMDb mayor a 8.0, el 81% son hits (frente a 26% en todo el catálogo).',
    10: '**Qué se muestra:** porcentaje de títulos que llegan al Top 10, por nivel de *star power* y tipo de contenido (colores análogos). La línea punteada es el promedio global (26.2%).\n\n**Conclusión:** la probabilidad de ser hit crece de forma consistente con el star power: de 13% en el nivel más bajo (0–2) a 43% en el más alto (6–10), unas 3.3 veces más, y el patrón se repite en documentales, películas y series.',
}

# ---------------------------------------------------------------- Opciones del dropdown
OPCIONES = [
    {"label": "1. Vistas promedio por año", "value": 1},
    {"label": "2. Presupuesto vs. vistas (lineal)", "value": 2},
    {"label": "3. Presupuesto vs. vistas (log, buzz)", "value": 3},
    {"label": "4. Vistas por género", "value": 4},
    {"label": "5. IMDb por tipo en 2024", "value": 5},
    {"label": "6. Matriz de correlación", "value": 6},
    {"label": "7. Vistas por clasificación de edad", "value": 7},
    {"label": "8. Treemap por país y tipo", "value": 8},
    {"label": "9. IMDb: hits vs. no hits", "value": 9},
    {"label": "10. Star power y tasa de hits", "value": 10},
]

# ---------------------------------------------------------------- App
app = Dash(__name__)
app.title = "Dashboard: ¿Qué hace un hit en streaming?"

app.layout = html.Div(
    style={"maxWidth": "1100px", "margin": "0 auto", "padding": "20px", "fontFamily": "Arial, sans-serif"},
    children=[
        html.H1("¿Qué hace que un show de streaming sea un hit?", style={"color": base, "marginBottom": "0"}),
        dcc.Markdown(
            """
**Integrantes:**
- Camila Montes Mendoza | A01711688
- Francisco Martin Rivera Salgado | A01712134

Dataset: [What Makes a Netflix Show a Hit? 6,000 Titles (Kaggle)](https://www.kaggle.com/datasets/vedauv/what-makes-a-netflix-show-a-hit-6000-titles)
"""
        ),
        html.Label("Selecciona un gráfico:", style={"fontWeight": "bold"}),
        dcc.Dropdown(id="selector-grafica", options=OPCIONES, value=1, clearable=False),
        dcc.Graph(id="grafica"),
        dcc.Markdown(id="descripcion", style={"padding": "10px 20px", "borderLeft": f"4px solid {base}"}),
    ],
)


@app.callback(
    Output("grafica", "figure"),
    Output("descripcion", "children"),
    Input("selector-grafica", "value"),
)
def actualizar(opcion):
    opcion = opcion or 1
    fig = GRAFICAS[opcion](df)
    fig.update_layout(height=600)
    return fig, DESCRIPCIONES[opcion]


if __name__ == "__main__":
    app.run(debug=True)