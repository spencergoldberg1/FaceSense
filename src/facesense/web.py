"""Web app: manage data, train, evaluate and try models from the browser."""

import io
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from . import data
from .engine import evaluate
from .hardware import detect
from .models import ARCHITECTURES
from .predict import predict_image
from .workspace import Workspace, check_name

STATIC = Path(__file__).parent / "static"
MAX_IMAGE_BYTES = 15 * 1024**2


class PrepareRequest(BaseModel):
    name: str
    classes: list[str] | None = None


class TrainRequest(BaseModel):
    dataset: str
    model: str = "alexnet"
    epochs: int = Field(10, ge=1, le=500)
    batch_size: int = Field(64, ge=2, le=1024)
    image_size: int = Field(224, ge=64, le=448)
    pretrained: bool = True


def create_app(root=None):
    workspace = Workspace(root or os.environ.get("FACESENSE_HOME", "."))
    app = FastAPI(title="FaceSense")

    # The app has no login, so it only answers to local names unless told otherwise.
    hosts = os.environ.get("FACESENSE_ALLOWED_HOSTS", "localhost,127.0.0.1")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts.split(","))

    @app.middleware("http")
    async def same_origin_only(request: Request, call_next):
        # Stops other websites open in the browser from posting to this app.
        origin = request.headers.get("origin")
        if request.method != "GET" and origin:
            if urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "cross-site request refused"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(ValueError)
    async def bad_request(_, error):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.exception_handler(FileNotFoundError)
    async def not_found(_, error):
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/system")
    def system():
        return {**detect(), "models": ARCHITECTURES, "training": workspace.running()}

    @app.get("/api/datasets")
    def datasets():
        return workspace.datasets()

    @app.post("/api/datasets/upload")
    def upload(name: str = Form(), file: UploadFile = File()):
        return {"classes": workspace.add_zip(name, file.file)}

    @app.post("/api/datasets/prepare")
    def prepare(body: PrepareRequest):
        name = check_name(body.name)
        for label in body.classes or []:
            check_name(label)
        out = workspace.processed / name
        return data.prepare(workspace.raw / name, out, body.classes or None)

    @app.get("/api/runs")
    def runs():
        return workspace.list_runs()

    @app.post("/api/runs")
    def start(body: TrainRequest):
        return {"name": workspace.start_run(**body.model_dump())}

    @app.post("/api/runs/{name}/stop")
    def stop(name: str):
        workspace.stop_run(name)
        return {"ok": True}

    @app.get("/api/runs/{name}/log")
    def log(name: str):
        text = (workspace.run_path(name) / "train.log").read_text(errors="replace")
        return {"log": text[-8000:]}

    @app.post("/api/runs/{name}/evaluate")
    def score(name: str):
        checkpoint = workspace.checkpoint(name)
        dataset = workspace.describe_run(name)["dataset"]
        report = evaluate(checkpoint, workspace.processed / check_name(dataset))
        (workspace.run_path(name) / "report.json").write_text(json.dumps(report, indent=2))
        return report

    @app.post("/api/runs/{name}/predict")
    def classify(name: str, file: UploadFile = File(), detect_faces: bool = Form(True)):
        content = file.file.read(MAX_IMAGE_BYTES + 1)
        if len(content) > MAX_IMAGE_BYTES:
            raise ValueError("image is larger than 15 MB")
        try:
            image = Image.open(io.BytesIO(content))
            image.load()
        except (OSError, Image.DecompressionBombError) as error:
            raise ValueError("that file is not a readable image") from error
        return predict_image(workspace.checkpoint(name), image, detect_faces)

    return app
