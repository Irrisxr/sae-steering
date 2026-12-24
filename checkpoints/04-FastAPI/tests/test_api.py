import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

import main


PASSWORD = "password-used-only-in-tests"


@pytest.fixture(scope="session")
def users():
    password_hash = main.password_hasher.hash(PASSWORD)
    return json.dumps({"alice": password_hash, "bob": password_hash})


@pytest.fixture
def configured_api(tmp_path, monkeypatch, users):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "experiments.sqlite3"))
    monkeypatch.setenv("JWT_SECRET", "test-secret-for-signing-tokens-only")
    monkeypatch.setenv("API_USERS", users)
    monkeypatch.setenv("JWT_TTL_MINUTES", "10")
    monkeypatch.delenv("INFERENCE_ENABLED", raising=False)
    monkeypatch.setattr(main, "inference", main.InferenceService())
    return main.app


@pytest.fixture
def client(configured_api):
    with TestClient(configured_api) as client:
        yield client


def login_headers(client, user="alice"):
    response = client.post("/auth/token", json={"login": user, "password": PASSWORD})
    assert response.status_code == 200
    data = response.json()
    assert data["token_type"] == "bearer"
    assert data["expires_in"] == 600
    return {"Authorization": f'Bearer {data["access_token"]}'}


def create_run(client, source="ratings-06"):
    response = client.post(
        "/experiments",
        headers=login_headers(client),
        json={"source_experiment_id": source, "category": "travel", "n_boot": 100},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_info(client):
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["model"] == "google/gemma-3-1b-it"
    assert response.json()["protocols"] == ["ratings", "pairwise"]
    assert len(response.json()["targets"]) == 8


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "dataset_version": main.load_catalog().data.version,
        "inference": "disabled",
    }


def test_health_returns_503_without_database(client):
    store = client.app.state.experiment_store
    with store.connect() as connection:
        connection.execute("DROP TABLE experiments")
    assert client.get("/health").status_code == 503


def test_auth_token(client):
    login_headers(client)
    response = client.post("/auth/token", json={"login": "alice", "password": "wrong"})
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert client.post("/auth/token", json={"login": "alice"}).status_code == 422


def test_experiment_list_filters_and_pages(client):
    response = client.get("/experiments", params={"limit": 1, "offset": 1})
    assert response.status_code == 200
    assert response.json()["total"] == 2
    assert [run["id"] for run in response.json()["items"]] == ["pairs-01"]

    response = client.get("/experiments", params={"protocol": "ratings", "status": "completed"})
    assert [run["id"] for run in response.json()["items"]] == ["ratings-06"]
    assert client.get("/experiments", params={"limit": 101}).status_code == 422


@pytest.mark.parametrize(("run_id", "protocol"), [("ratings-06", "ratings"), ("pairs-01", "pairwise")])
def test_metrics(client, run_id, protocol):
    response = client.get(
        f"/experiments/{run_id}/metrics",
        params={"target": "Joy", "method": "prompting", "metric": "tone"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["protocol"] == protocol
    assert len(data["comparisons"]) == 1
    comparison = data["comparisons"][0]
    assert (comparison["target"], comparison["method"], comparison["metric"]) == ("Joy", "prompting", "tone")
    assert comparison["n"] == 100
    if protocol == "ratings":
        assert [mean["metric"] for mean in data["summaries"][0]["means"]] == ["tone"]
    else:
        assert comparison["valid"] + comparison["inconsistent"] == comparison["n"]
    assert client.get("/experiments/missing/metrics").status_code == 404


def test_model_comparison(client):
    params = {"experiment_id": "ratings-06", "target": "Sadness", "method": "steering"}
    response = client.get("/models/compare", params=params)
    assert response.status_code == 200
    data = response.json()
    assert data["protocol"] == "ratings"
    assert data["delta"] == pytest.approx(data["method_mean"] - data["reference_mean"])
    assert data["low95"] <= data["delta"] <= data["high95"]
    assert client.get("/models/compare", params={**params, "experiment_id": "pairs-01"}).status_code == 400


@pytest.mark.parametrize(("run_id", "has_votes"), [("ratings-06", False), ("pairs-01", True)])
def test_examples(client, run_id, has_votes):
    url = f"/experiments/{run_id}/examples"
    response = client.get(url, params={"target": "Joy", "limit": 2})
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 100
    assert len(data["items"]) == 2
    item = data["items"][0]
    assert item["prompt"] and item["target"] == "Joy"
    assert {answer["method"] for answer in item["answers"]} == {"baseline", "prompting"}
    assert bool(item["votes"]) == has_votes
    assert (item["answers"][0]["scores"] is None) == has_votes
    assert client.get(url, params={"prompt_id": "missing"}).status_code == 404


@pytest.mark.parametrize("source", ["ratings-06", "pairs-01"])
def test_create_experiment(client, source):
    assert client.post("/experiments", json={"source_experiment_id": source}).status_code == 401
    run = create_run(client, source)
    assert run["status"] == "completed" and run["n_prompts"] == 10
    assert run["parameters"]["category"] == "travel"
    with_params = {"target": "Joy", "method": "prompting", "metric": "tone"}
    response = client.get(f'/experiments/{run["id"]}/metrics', params=with_params)
    assert response.status_code == 200
    assert response.json()["comparisons"][0]["n"] == 10
    response = client.post("/experiments", headers=login_headers(client),
                           json={"source_experiment_id": run["id"]})
    assert response.status_code == 400


def test_delete_experiment_checks_ownership(client):
    run = create_run(client)
    url = f'/experiments/{run["id"]}'
    alice = login_headers(client)
    bob = login_headers(client, "bob")
    assert client.delete(url).status_code == 401
    assert client.delete(url, headers=bob).status_code == 403
    assert client.delete("/experiments/ratings-06", headers=alice).status_code == 403
    response = client.delete(url, headers=alice)
    assert response.status_code == 204 and response.content == b""
    assert client.get(f"{url}/metrics").status_code == 404
    assert client.delete(url, headers=alice).status_code == 404


def test_experiment_survives_restart(configured_api):
    with TestClient(configured_api) as first:
        run = create_run(first)
        url = f'/experiments/{run["id"]}'
        metrics = first.get(f"{url}/metrics").json()
        examples = first.get(f"{url}/examples", params={"limit": 1}).json()

    with TestClient(configured_api) as restarted:
        assert run in restarted.get("/experiments").json()["items"]
        assert restarted.get(f"{url}/metrics").json() == metrics
        assert restarted.get(f"{url}/examples", params={"limit": 1}).json() == examples
        assert restarted.delete(url, headers=login_headers(restarted)).status_code == 204

    with TestClient(configured_api) as restarted:
        assert restarted.get(f"{url}/metrics").status_code == 404


def test_interrupted_experiment_is_marked_failed(configured_api):
    with TestClient(configured_api) as first:
        run = create_run(first)
        with first.app.state.experiment_store.connect() as connection:
            connection.execute(
                "UPDATE experiments SET status = 'running', metrics = NULL WHERE id = ?",
                (run["id"],),
            )

    with TestClient(configured_api) as restarted:
        assert restarted.get("/experiments", params={"status": "failed"}).json()["items"] == [
            {**run, "status": "failed"}
        ]
        assert restarted.get(f'/experiments/{run["id"]}/metrics').status_code == 400


def test_forward_auth_validation_and_disabled_state(client):
    body = {"method": "baseline", "prompt": "Describe a park."}
    assert client.post("/forward", json=body).status_code == 401
    headers = login_headers(client)
    assert client.post("/forward", headers=headers, json={**body, "prompt": " "}).status_code == 422
    response = client.post("/forward", headers=headers, json={**body, "method": "steering", "target": "Joy"})
    assert response.status_code == 400
    assert client.post("/forward", headers=headers, json=body).status_code == 503


@pytest.mark.parametrize(("method", "target"), [("baseline", None), ("prompting", "Joy"), ("steering", "Sadness")])
def test_forward_success_with_fake_gemma(client, monkeypatch, method, target):
    class FakeGemma:
        def __init__(self, data):
            self.data = data

        def generate(self, request):
            assert request.prompt == "Describe a park."
            assert request.max_new_tokens == 8
            assert request.method == method
            assert getattr(request, "target", None) == target
            return main.ForwardRead(
                model=self.data.model, model_revision=self.data.revision,
                method=method, target=target, text="A park with trees.",
                n_tokens=5, hit_limit=False,
                feature=self.data.features[target] if method == "steering" else None,
            )

    monkeypatch.setenv("INFERENCE_ENABLED", "1")
    monkeypatch.setattr(main, "Gemma", FakeGemma)
    monkeypatch.setattr(main, "inference", main.InferenceService())
    body = {"method": method, "prompt": "Describe a park.", "max_new_tokens": 8}
    if target is not None:
        body["target"] = target
    response = client.post("/forward", headers=login_headers(client), json=body)
    assert response.status_code == 200
    data = response.json()
    assert data["text"] == "A park with trees."
    assert data["method"] == method and data["target"] == target
    assert (data["feature"] is not None) == (method == "steering")
    assert client.get("/health").json()["inference"] == "ready"


def test_swagger_and_openapi(client):
    assert client.get("/docs").status_code == 200
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema_file = Path(main.__file__).with_name("openapi.yaml")
    assert response.json() == yaml.safe_load(schema_file.read_text(encoding="utf-8"))
