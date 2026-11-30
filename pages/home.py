"""Home page."""

from __future__ import annotations

from pathlib import Path

import dash
import dash_bootstrap_components as dbc
from dash import dcc, html

from matpes import MATPES_HF, MATPES_SRC

dash.register_page(__name__, path="/", order=1)

readme = Path(__file__).parent.absolute() / ".." / "README.md"

with open(readme, encoding="utf-8") as f:
    MARKDOWN_CONTENT = f.read()

MARKDOWN_CONTENT = "\n".join(MARKDOWN_CONTENT.split("\n")[2:])


def _download_menu(label: str, folder: str, color: str) -> dbc.DropdownMenu:
    """Dropdown of direct download links to the latest release's files for one functional."""
    items = [
        dbc.DropdownMenuItem(split, href=f"{MATPES_SRC}/{folder}/{split}.parquet?download=true", external_link=True)
        for split in ("train", "validation", "test")
    ]
    items += [
        dbc.DropdownMenuItem(divider=True),
        dbc.DropdownMenuItem(
            "atomic energies", href=f"{MATPES_SRC}/atoms/{folder}.parquet?download=true", external_link=True
        ),
        dbc.DropdownMenuItem(
            "browse on Hugging Face", href=f"{MATPES_HF}/tree/main/{folder}", external_link=True, target="_blank"
        ),
    ]
    return dbc.DropdownMenu(
        items,
        label=label,
        color=color,
        size="lg",
        class_name="me-1 download-button",
        id=f"{folder}-download-button",
    )


jumbotron = html.Div(
    dbc.Container(
        [
            html.H1("MatPES", className="display-3", id="matpes-title"),
            html.P(
                "A Foundational Potential Energy Surface Dataset for Materials.",
                className="lead",
            ),
            html.Hr(className="my-2"),
            dbc.Row(
                html.Div(
                    [
                        _download_menu("PBE", "pbe", "info"),
                        _download_menu("r2SCAN", "r2scan", "success"),
                    ],
                    className="d-flex",
                ),
            ),
        ],
        fluid=True,
        className="py-3",
    ),
    className="p-3 bg-body-secondary rounded-3",
)


layout = dbc.Container(
    [
        jumbotron,
        dbc.Row(
            html.Div([dcc.Markdown(MARKDOWN_CONTENT, id="versions-table")]),
            className="mt-4",
        ),
    ]
)
