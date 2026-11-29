from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_docs_endpoint() -> None:
    response = client.get("/docs")
    assert response.status_code == 200


def test_openapi_schema() -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert "/api/ask" in response.json()["paths"]


def test_ask_endpoint_success() -> None:
    mock_response = {
        "question": "How do I descale the machine?",
        "answer": "Use descaling tablets with warm water.",
        "sources": [{"source": "user_manual_coffee.pdf", "page": 2}],
    }

    with patch("app.api.routes.rag_service.ask", return_value=mock_response):
        response = client.post(
            "/api/ask",
            json={"question": "How do I descale the machine?"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["question"] == mock_response["question"]
    assert data["answer"] == mock_response["answer"]
    assert len(data["sources"]) == 1
