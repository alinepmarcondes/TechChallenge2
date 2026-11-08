"""Dados sintéticos compartilhados pelos testes."""

import pandas as pd
import pytest


@pytest.fixture
def dados_validos() -> pd.DataFrame:
    """Retorna sessões fictícias, sem depender do dataset original."""
    return pd.DataFrame(
        {
            "Administrative": [0, 2, 1],
            "Administrative_Duration": [0.0, 30.0, 10.0],
            "Informational": [0, 1, 0],
            "Informational_Duration": [0.0, 15.0, 0.0],
            "ProductRelated": [1, 5, 3],
            "ProductRelated_Duration": [10.0, 200.0, 70.0],
            "BounceRates": [0.1, 0.0, 0.02],
            "ExitRates": [0.2, 0.05, 0.1],
            "SpecialDay": [0.0, 0.5, 1.0],
            "Month": ["Feb", "Mar", "May"],
            "OperatingSystems": [1, 2, 1],
            "Browser": [1, 2, 1],
            "Region": [1, 2, 3],
            "TrafficType": [1, 2, 1],
            "VisitorType": ["New_Visitor", "Returning_Visitor", "New_Visitor"],
            "Weekend": [False, True, False],
            "PageValues": [0.0, 20.0, 0.0],
            "Revenue": [False, True, False],
        }
    )   