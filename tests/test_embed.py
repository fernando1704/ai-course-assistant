def test_embed_stores_document(client, fake_embedding_client, fake_repository):
    response = client.post(
        "/embed", json={"content": "Python class is on Monday and Wednesday"}
    )

    assert response.status_code == 200
    assert response.json() == {"message": "Document stored successfully"}
    assert fake_embedding_client.last_texts == [
        "Python class is on Monday and Wednesday"
    ]
    assert len(fake_repository.stored) == 1
    assert (
        fake_repository.stored[0]["content"]
        == "Python class is on Monday and Wednesday"
    )


def test_embed_rejects_short_content(client):
    response = client.post("/embed", json={"content": "short"})
    assert response.status_code == 422


def test_embed_rejects_missing_content(client):
    response = client.post("/embed", json={})
    assert response.status_code == 422
