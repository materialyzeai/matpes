"""Main app."""

from __future__ import annotations

import argparse

import dash
import dash_bootstrap_components as dbc
import flask
from dash import Dash, Input, Output, State, dcc, html
from dash_bootstrap_templates import load_figure_template

load_figure_template("pulse")

app = Dash(
    "MatPES",
    use_pages=True,
    external_stylesheets=[dbc.themes.PULSE],
    title="MatPES",
    # Gzip callback responses and assets. Callback payloads shrink ~10x, which matters for distant users.
    compress=True,
)

BENCHMARKS_URL = "https://bench.matcalc.ai"

# Internal pages in registry order, with the external MatCalc benchmarks site after the Explorer.
NAV_ITEMS = [(page["name"], page["path"]) for page in dash.page_registry.values()]
NAV_ITEMS.insert(
    next((i + 1 for i, (_, path) in enumerate(NAV_ITEMS) if path == "/explorer"), len(NAV_ITEMS)),
    ("Benchmarks", BENCHMARKS_URL),
)


navbar = dbc.Navbar(
    dbc.Container(
        [
            dbc.Row(
                [
                    dbc.Col(
                        html.Img(src=dash.get_asset_url("logo.svg"), alt="MatPES", id="header-logo"),
                    ),
                    # dbc.Col(html.A(dbc.NavbarBrand("MatPES.ai", class_name="ms-2"), href="/")),
                ],
                align="center",
                class_name="g-0",
            ),
            dbc.NavbarToggler(id="navbar-toggler", n_clicks=0),
            dbc.Collapse(
                [
                    dbc.Row(
                        [
                            dbc.Col(
                                dbc.NavLink(
                                    name,
                                    href=href,
                                    class_name="ms-4 nav-link-item",
                                    active="exact",
                                    external_link=href.startswith("http"),
                                )
                            )
                            for name, href in NAV_ITEMS
                        ],
                        align="center",
                        class_name="g-0",
                    ),
                ],
                id="navbar-collapse",
                is_open=False,
                navbar=True,
            ),
        ]
    ),
    color="primary",
    dark=True,
)


content = html.Div(children=dash.page_container, id="page-content")

footer_style = {
    "border-top": "1px solid #111",  # Add a border at the top
    "text-align": "center",  # Center-align the text
    "padding": "10px",  # Add some padding for spacing
    "font-size": "0.8rem",
}

footer = html.Footer(["© ", html.A("Materialyze.AI lab", href="https://materialyze.ai")], style=footer_style)

app.index_string = """<!DOCTYPE html>
<html>
    <head>
        <!-- Google tag (gtag.js) -->
        <script async src="https://www.googletagmanager.com/gtag/js?id=G-0P0W73YK15"></script>
        <script>
          window.dataLayer = window.dataLayer || [];
          function gtag(){dataLayer.push(arguments);}
          gtag('js', new Date());

          gtag('config', 'G-0P0W73YK15');
        </script>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>"""

app.layout = html.Div([dcc.Location(id="url"), navbar, content, footer])


server = app.server


@server.route("/benchmarks")
def benchmarks_redirect():
    """Redirect the retired benchmarks page to the MatCalc benchmarks site."""
    return flask.redirect(BENCHMARKS_URL, code=301)


@app.callback(
    Output("navbar-collapse", "is_open"),
    [Input("navbar-toggler", "n_clicks")],
    [State("navbar-collapse", "is_open")],
)
def toggle_navbar_collapse(n, is_open):
    """Toggle navbar collapse on small screens."""
    if n:
        return not is_open
    return is_open


def main():
    """Main entry point for MatPES Webapp."""
    parser = argparse.ArgumentParser(
        description="""MatPES.ai is a Dash Interface for MatPES.""",
        epilog="Author: Shyue Ping Ong",
    )

    parser.add_argument(
        "-d",
        "--debug",
        dest="debug",
        action="store_true",
        help="Whether to run in debug mode.",
    )
    parser.add_argument(
        "-hh",
        "--host",
        dest="host",
        type=str,
        nargs="?",
        default="0.0.0.0",
        help="Host in which to run the server. Defaults to 0.0.0.0.",
    )
    parser.add_argument(
        "-p",
        "--port",
        dest="port",
        type=int,
        nargs="?",
        default=8050,
        help="Port in which to run the server. Defaults to 8050.",
    )

    args = parser.parse_args()

    app.run(debug=args.debug, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
