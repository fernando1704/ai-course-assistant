def test_search_returns_results(client):
    response = client.post("/documents/search", json={"query": "when is python"})

    assert response.status_code == 200
    data = response.json()
    assert len(data["results"]) == 2
    assert data["results"][0]["content"] == "Python class is on Monday"
    assert data["results"][0]["distance"] == 0.1


def test_search_respects_limit(client):
    response = client.post(
        "/documents/search", json={"query": "when is python", "limit": 1}
    )

    assert response.status_code == 200
    data = response.json()
    assert len(data["results"]) == 1


def test_search_rejects_short_query(client):
    response = client.post("/documents/search", json={"query": "ab"})
    assert response.status_code == 422
