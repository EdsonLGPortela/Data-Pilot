from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import src.data.data_loader as data_loader


def test_dashboard_shows_filtered_average_revenue_per_customer(monkeypatch):
    sales = pd.DataFrame(
        [
            {
                "pedido_id": "PED-1",
                "cliente_id": "CLI-1",
                "status": "concluido",
                "receita": 100.0,
                "data": pd.Timestamp("2025-01-10"),
                "categoria": "Categoria A",
            },
            {
                "pedido_id": "PED-2",
                "cliente_id": "CLI-3",
                "status": "cancelado",
                "receita": 0.0,
                "data": pd.Timestamp("2025-01-11"),
                "categoria": "Categoria A",
            },
            {
                "pedido_id": "PED-3",
                "cliente_id": "CLI-2",
                "status": "concluido",
                "receita": 300.0,
                "data": pd.Timestamp("2025-02-10"),
                "categoria": "Categoria B",
            },
            {
                "pedido_id": "PED-4",
                "cliente_id": "CLI-4",
                "status": "cancelado",
                "receita": 0.0,
                "data": pd.Timestamp("2025-02-11"),
                "categoria": "Categoria B",
            },
        ]
    )
    monkeypatch.setattr(data_loader, "load_sales_data", lambda: sales)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path).run()

    displayed_metrics = {metric.label: metric.value for metric in app.metric}
    assert displayed_metrics["Receita média por cliente"] == "R$ 200,00"

    app.multiselect[0].set_value(["Categoria A"]).run()

    displayed_metrics = {metric.label: metric.value for metric in app.metric}
    assert displayed_metrics["Receita média por cliente"] == "R$ 100,00"
