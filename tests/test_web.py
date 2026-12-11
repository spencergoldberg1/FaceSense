import io
import time
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from facesense.web import create_app


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(tmp_path), base_url="http://localhost")


def png(shade):
    buffer = io.BytesIO()
    Image.new("L", (48, 48), shade).save(buffer, "PNG")
    return buffer.getvalue()


def zipped(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def upload(client, content, name="demo"):
    files = {"file": ("d.zip", content)}
    return client.post("/api/datasets/upload", data={"name": name}, files=files)


def test_page_and_hardware(client):
    assert "FaceSense" in client.get("/").text
    assert client.get("/api/system").json()["device"] in ("cpu", "cuda", "mps")


def test_other_sites_and_hosts_are_refused(client):
    headers = {"origin": "http://evil.example"}
    assert client.post("/api/runs/x/stop", headers=headers).status_code == 403
    assert client.get("/api/system", headers={"host": "evil.example"}).status_code == 400


def test_unsafe_uploads_are_refused(client, tmp_path):
    assert upload(client, zipped({"../a/x.png": png(1), "b/y.png": png(2)})).status_code == 400
    assert upload(client, b"not a zip").status_code == 400
    assert upload(client, zipped({"a/x.png": png(1)}), name="../up").status_code == 400
    assert not list((tmp_path / "data" / "raw").iterdir())


def test_upload_to_prediction(client):
    files = {f"set/{name}/{i}.png": png(base + i)
             for name, base in (("happy", 200), ("sad", 20)) for i in range(8)}
    assert upload(client, zipped(files)).json()["classes"] == {"happy": 8, "sad": 8}
    assert client.post("/api/datasets/prepare", json={"name": "demo"}).status_code == 200

    body = {"dataset": "demo", "epochs": 1, "batch_size": 4, "image_size": 64, "pretrained": False}
    name = client.post("/api/runs", json=body).json()["name"]
    for _ in range(240):
        run = client.get("/api/runs").json()[0]
        if run["status"] != "running":
            break
        time.sleep(0.5)
    assert run["status"] == "finished", client.get(f"/api/runs/{name}/log").json()

    assert 0 <= client.post(f"/api/runs/{name}/evaluate").json()["accuracy"] <= 1
    result = client.post(f"/api/runs/{name}/predict", files={"file": ("a.png", png(100))}).json()
    assert set(result["faces"][0]["scores"]) == {"happy", "sad"}


def test_inspector(client):
    files = {f"set/{name}/{i}.png": png(base + i)
             for name, base in (("happy", 200), ("sad", 20)) for i in range(8)}
    upload(client, zipped(files))
    client.post("/api/datasets/prepare", json={"name": "demo"})
    body = {"dataset": "demo", "epochs": 1, "batch_size": 4, "image_size": 64, "pretrained": False}
    name = client.post("/api/runs", json=body).json()["name"]
    for _ in range(240):
        if client.get("/api/runs").json()[0]["status"] != "running":
            break
        time.sleep(0.5)

    sent = {"file": ("a.png", png(100))}
    result = client.post(f"/api/runs/{name}/inspect", files=sent, data={"class_name": "sad"}).json()
    assert [layer["name"] for layer in result["layers"]] == [f"conv{i}" for i in range(1, 6)]
    assert all(len(layer["maps"]) == 8 for layer in result["layers"])
    assert result["cam_class"] == "sad" and len(result["distortions"]) == 8
    assert result["cam"].startswith("data:image/png;base64,")
    bad = client.post(f"/api/runs/{name}/inspect", files=sent, data={"class_name": "joy"})
    assert bad.status_code == 400
