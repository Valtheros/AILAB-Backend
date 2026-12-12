from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import shutil
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from dataset_utils import (
    DATASET_METADATA_VERSION,
    dataset_workflow_metadata,
    export_cache_metadata,
    find_dataset_yaml,
    format_bytes,
    inspect_dataset,
    inspect_dataset_for_upload,
    normalize_dataset_metadata,
    safe_dataset_name,
    validate_dataset_for_upload,
)
from dataset_storage import dataset_lock_name, owner_dataset_path, owner_dataset_root, registered_storage_path, resolve_run_dir
from dataset_versioning import MANIFEST_NAME, encode_manifest, source_manifest, write_manifest
from inference_service import (
    MAX_INFERENCE_IMAGE_BYTES,
    InferenceError,
    InferenceUnavailable,
    RateLimitExceeded,
    check_rate_limit,
    predict_image,
)
from detection_inference import DETECTION_TASK_TYPE, predict_detection
from segmentation_inference import SEGMENTATION_TASK_TYPE, predict_segmentation
from model_catalog import get_catalog, get_model, validate_model_params
from run_comparison import build_run_comparison, summarise_comparison
from resource_guard import (
    ResourcePlanError,
    enforce_resource_plan,
    get_resource_profile,
    validate_resource_plan,
)
from security_utils import (
    contained_path,
    named_file_lock,
    ReversibleDirectoryRemoval,
    safe_extract_zip,
    save_upload_to_temp,
    staging_directory,
    validate_slug,
)
from services.training_service import TrainingService
from resource_repository import resource_repository
from staged_uploads import StagedUploadStore
from settings import BACKEND_INTERNAL_TOKEN, CORS_ORIGINS, DATASET_DIR, RUNS_DIR, ensure_runtime_dirs
from sse_utils import TERMINAL_STATUSES, heartbeat, sse_event
import compute_repository as compute
from compute_api import router as compute_router, ExecutionSelection
from evaluation_api import router as evaluation_router
from notification_api import router as notification_router
from model_endpoint_api import router as model_endpoint_router
from model_public_api import router as model_public_router
from dataset_version_api import router as dataset_version_router
import model_api_service
from model_app_api import management_router as model_apps_router, router as shared_apps_router
import model_app_service
from api_errors import PublicError, error_info
import storage_service
from storage_reconciliation import request_storage_reconcile
from storage_uploads import StorageUploadMiddleware


app = FastAPI(title="No-Code Computer Vision Training Backend")

from label_studio_api import router as label_studio_router, internal_router as label_studio_internal_router
app.include_router(label_studio_router)
app.include_router(label_studio_internal_router)
from storage_api import router as storage_router
app.include_router(storage_router)
app.include_router(compute_router)
app.include_router(evaluation_router)
app.include_router(notification_router)
app.include_router(model_endpoint_router)
app.include_router(model_public_router)
app.include_router(model_apps_router)
app.include_router(shared_apps_router)
app.include_router(dataset_version_router)


@app.exception_handler(PublicError)
async def public_error(request: Request, exc: PublicError):
    return JSONResponse({'detail': str(exc), **error_info(exc), 'requestId': request.state.request_id}, status_code=exc.status)


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    code = {401: 'UNAUTHORIZED', 403: 'FORBIDDEN', 404: 'NOT_FOUND', 409: 'CONFLICT', 413: 'UPLOAD_TOO_LARGE',
            429: 'RATE_LIMITED', 503: 'SERVICE_UNAVAILABLE'}.get(exc.status_code, 'VALIDATION_ERROR')
    code = getattr(exc, 'code', code)
    detail = exc.detail
    if exc.status_code >= 500:
        logging.getLogger(__name__).error('API HTTP failure %s: %s', request.state.request_id, detail)
        code = 'SERVICE_UNAVAILABLE' if exc.status_code == 503 else 'OPERATION_FAILED'
        detail = 'The service could not complete this request. Please retry.'
    return JSONResponse({'detail': detail, 'code': code, 'details': {},
                         'requestId': request.state.request_id}, status_code=exc.status_code, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def invalid_fields(request: Request, exc: RequestValidationError):
    fields = [{'field': list(e['loc']), 'message': e['msg']} for e in exc.errors()]
    return JSONResponse({'detail': 'Some fields are invalid. Check the supplied values.',
                         'code': 'VALIDATION_ERROR', 'details': {'fields': fields},
                         'requestId': request.state.request_id}, status_code=422)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(StorageUploadMiddleware)


PUBLIC_API_PATHS = {"/api/model-catalog", "/api/resource-profile"}


@app.middleware("http")
async def require_internal_token(request: Request, call_next):
    path = request.url.path
    if path.startswith('/api/v1/'):
        try:
            principal = await asyncio.to_thread(model_api_service.authenticate, request.headers.get('authorization'))
            submitting = request.method == 'POST' and re.fullmatch(r'/api/v1/models/[0-9a-fA-F-]+/predict(?:-batch)?', path) is not None
            await asyncio.to_thread(model_api_service.enforce_rate_limit, principal, submitting)
            request.state.model_api_principal = principal
        except PublicError as exc:
            headers = {'Retry-After': str(exc.details['retryAfter'])} if exc.status == 429 else {}
            return JSONResponse({'detail': str(exc), **error_info(exc), 'requestId': request.state.request_id},
                                status_code=exc.status, headers=headers)
        response = await call_next(request)
        response.headers['Cache-Control'] = 'private, no-store'
        return response
    if path.startswith("/api") and path not in PUBLIC_API_PATHS:
        if not BACKEND_INTERNAL_TOKEN:
            return JSONResponse({'detail': 'The service is not configured. Contact an administrator.', 'code': 'SERVICE_UNAVAILABLE', 'details': {}, 'requestId': request.state.request_id}, status_code=503)
        provided = request.headers.get("x-internal-token")
        if provided != BACKEND_INTERNAL_TOKEN:
            return JSONResponse({'detail': 'Unauthorized backend request', 'code': 'UNAUTHORIZED', 'details': {}, 'requestId': request.state.request_id}, status_code=401)
    if path.startswith('/api/apps/') or path.startswith('/api/model-apps'):
        try:
            if request.method == 'POST' and re.fullmatch(r'/api/apps/[^/]+/[^/]+/predict', path):
                request.state.model_app_context = await asyncio.to_thread(model_app_service.upload_context, request)
            elif path.startswith('/api/apps/'):
                await asyncio.to_thread(model_app_service.read_limit, request)
        except PublicError as exc:
            return JSONResponse({'detail': str(exc), **error_info(exc), 'requestId': request.state.request_id},
                status_code=exc.status, headers={'Retry-After': str(exc.details.get('retryAfter', 60))} if exc.status == 429 else {})
        except HTTPException as exc:
            return JSONResponse({'detail': exc.detail, 'code': 'UNAUTHORIZED' if exc.status_code == 401 else 'ACCOUNT_UNAVAILABLE',
                                 'requestId': request.state.request_id}, status_code=exc.status_code,
                                headers={'Cache-Control': 'private, no-store'})
        response = await call_next(request)
        response.headers['Cache-Control'] = 'private, no-store'
        return response
    return await call_next(request)


@app.middleware('http')
async def request_id(request: Request, call_next):
    request.state.request_id = uuid.uuid4().hex
    try:
        response = await call_next(request)
    except Exception:
        logging.getLogger(__name__).exception('API request failed: %s', request.state.request_id)
        response = JSONResponse({'detail': 'The service could not complete this request. Please retry.',
                                 'code': 'OPERATION_FAILED', 'details': {}, 'requestId': request.state.request_id}, status_code=500)
    response.headers['X-Request-ID'] = request.state.request_id
    return response

ensure_runtime_dirs()
training_service = TrainingService()
staged_uploads = StagedUploadStore(DATASET_DIR)


class TrainRequest(BaseModel):
    execution: ExecutionSelection | None = None
    task_type: str | None = None
    model_type: str = "yolo"
    model_name: str | None = None
    dataset_name: str | None = None
    project_name: str = "train_run"
    epochs: int = Field(default=50, ge=1, le=2000)
    batch_size: int = Field(default=16, ge=1, le=256)
    params: dict[str, Any] = Field(default_factory=dict)

    # Legacy YOLO payload support.
    model_size: str | None = None

    class Config:
        extra = "forbid"


class TaskCreateRequest(BaseModel):
    display_name: str = Field(default="cv_run", min_length=1, max_length=100)


class TaskDraftRequest(BaseModel):
    execution: ExecutionSelection | None = None
    display_name: str = Field(min_length=1, max_length=100)
    task_type: str
    model_type: str
    model_name: str
    dataset_name: str = ""
    epochs: int = Field(ge=1, le=2000)
    batch_size: int = Field(ge=1, le=256)
    params: dict[str, Any] = Field(default_factory=dict)
    device_selection: str = Field(default="auto", pattern="^(auto|manual)$")

    class Config:
        extra = "forbid"


class ResourcePlanPreviewRequest(BaseModel):
    execution: ExecutionSelection | None = None
    model_type: str
    params: dict[str, Any] = Field(default_factory=dict)
    batch_size: int = Field(default=16, ge=1, le=256)

    class Config:
        extra = "forbid"


class StagedImportRequest(BaseModel):
    uploadToken: str | None = Field(default=None, min_length=20, max_length=128)
    importId: uuid.UUID | None = None
    collectionId: uuid.UUID | None = None


class TransferResourcesRequest(BaseModel):
    targetUserId: str = Field(min_length=1, max_length=255)


def _request_user_id(request: Request) -> str | None:
    value = request.headers.get("x-user-id")
    return value.strip() if value and value.strip() else None


def _request_user_email(request: Request) -> str | None:
    value = request.headers.get("x-user-email")
    return value.strip() if value and value.strip() else None


def _require_request_user_id(request: Request, connection=None) -> str:
    user_id = _request_user_id(request)
    if not user_id:
        raise HTTPException(status_code=401, detail="Authenticated user identity is required")
    try:
        resource_repository.assert_active_user(user_id, connection=connection)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return user_id


def _require_admin(request: Request) -> str:
    user_id = _require_request_user_id(request)
    try:
        resource_repository.assert_admin(user_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return user_id


def _read_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _dataset_meta_path(dataset_dir: Path) -> Path:
    return dataset_dir / ".ailab_dataset.json"


def _dataset_owner(dataset_dir: Path) -> str | None:
    owner = _read_json_file(_dataset_meta_path(dataset_dir)).get("created_by")
    return str(owner) if owner else None


def _write_dataset_metadata(dataset_dir: Path, request: Request, workflow: dict[str, Any] | None = None) -> None:
    metadata = _read_json_file(_dataset_meta_path(dataset_dir))
    owner_id = _require_request_user_id(request)
    metadata.update(
        {
            "created_by": owner_id,
            "created_by_email": _request_user_email(request),
            "created_at": metadata.get("created_at") or int(time.time()),
        }
    )
    if workflow:
        metadata.update({"workflow": workflow})
    _dataset_meta_path(dataset_dir).write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _assert_owned_resource_visible(owner_id: str | None, request: Request) -> None:
    request_owner = _require_request_user_id(request)
    if not owner_id or owner_id != request_owner:
        raise HTTPException(status_code=404, detail="Resource not found")


def _run_owner(project_name: str, owner_id: str | None = None) -> str | None:
    if resource_repository.enabled:
        return resource_repository.get_run_owner_by_slug(project_name, owner_id=owner_id)
    config_path = contained_path(resolve_run_dir(RUNS_DIR, project_name, owner_id), "job_config.json")
    owner = _read_json_file(config_path).get("created_by")
    return str(owner) if owner else None


def _assert_run_visible(project_name: str, request: Request) -> None:
    request_owner = _require_request_user_id(request)
    _assert_owned_resource_visible(_run_owner(project_name, owner_id=request_owner), request)


def _resolve_owned_run_dir(project_name: str, owner_id: str, record: dict[str, Any] | None = None) -> Path:
    if record is None and resource_repository.enabled:
        record = resource_repository.get_run(owner_id, project_name)
    return resolve_run_dir(RUNS_DIR, project_name, owner_id, (record or {}).get("storage_path"))


def _assert_job_visible(job_id: str, request: Request) -> None:
    _assert_owned_resource_visible(training_service.get_job_owner(job_id), request)


def _model_name_from_request(request: TrainRequest, model_entry: dict[str, Any] | None) -> str:
    if request.model_type == "yolo":
        model_size = request.params.get("model_size") or request.model_size or "n"
        model_size = str(model_size).removesuffix(".pt")
        if model_size.startswith("yolo11"):
            model_size = model_size.removeprefix("yolo11")
        if model_size not in {"n", "s", "m", "l", "x"}:
            raise HTTPException(status_code=400, detail="YOLO model_size must be one of: n, s, m, l, x")
        model_name = f"yolo11{model_size}"
        if request.model_name and request.model_name.removesuffix(".pt") != model_name:
            raise HTTPException(status_code=400, detail=f"YOLO model_name must match selected model_size: {model_name}")
        return model_name

    if model_entry:
        model_name = str(
            (request.params.get("architecture") or model_entry["model_name"])
            if request.model_type in {"resnet", "efficientnet"}
            else model_entry["model_name"]
        )
        if request.model_name and request.model_name.removesuffix(".pt") != model_name:
            raise HTTPException(status_code=400, detail=f"Unsupported model_name for {request.model_type}")
        return model_name

    if request.model_size:
        return request.model_size.removesuffix(".pt")

    raise HTTPException(status_code=400, detail="model_name is required for this model_type")


def _extra_args_from_request(request: TrainRequest) -> dict[str, Any]:
    extra_args = dict(request.params or {})
    if compute.enabled():
        # Device assignment is not a trainer parameter; API containers need no GPU runtime.
        extra_args.pop('device', None)
    if request.model_type == "yolo" and "model_size" not in extra_args:
        extra_args["model_size"] = request.model_size or "n"
    return validate_model_params(request.model_type, extra_args)


def _task_response(row: dict[str, Any], run: dict[str, Any] | None = None) -> dict[str, Any]:
    params = dict(row.get("params") or {})
    return {
        "id": str(row["id"]),
        "displayName": row.get("display_name") or "cv_run",
        "status": row.get("status") or "draft",
        "taskType": row.get("task_type") or "object_detection",
        "modelType": row.get("model_type") or "yolo",
        "modelName": row.get("model_name") or "yolo11n",
        "datasetName": row.get("dataset_slug") or "",
        "datasetId": str(row["dataset_id"]) if row.get("dataset_id") else None,
        "datasetCollectionName": row.get("dataset_collection_name"),
        "datasetVersion": row.get("dataset_version"),
        "datasetStatus": row.get("dataset_status"),
        "datasetContentSha256": row.get("dataset_content_sha256"),
        "datasetProvenance": row.get("dataset_provenance") or "unverified",
        "epochs": int(params.get("epochs", 50)),
        "batchSize": int(params.get("batch_size", 16)),
        "device": str(params.get("device", "cpu")),
        "workers": int(params.get("workers", 4)),
        "amp": bool(params.get("amp", True)),
        "seed": int(params.get("seed", 0)),
        "deviceSelection": str(params.get("_device_selection", "auto")),
        "execution": row.get('execution') or params.get('_execution') or {'mode': 'auto', 'gpuUuid': None},
        "computeJob": row["compute_job"] if "compute_job" in row else (compute.get_job(row['owner_user_id'], row['compute_job_id']) if row.get('compute_job_id') else None),
        "params": {key: value for key, value in params.items() if not key.startswith("_")},
        "runSlug": row.get("run_slug"),
        "jobId": row.get("rq_job_id"),
        "errorDetail": row.get("error_detail"),
        "createdAt": row.get("created_at"),
        "updatedAt": row.get("updated_at"),
        "finishedAt": row.get("finished_at"),
        "files": (run or {}).get("files", []),
        "latestMetrics": (run or {}).get("latest_metrics"),
    }


def _extract_and_validate_upload(temp_zip_path: Path, staging_dir: Path) -> tuple[Path, dict[str, Any]]:
    with zipfile.ZipFile(temp_zip_path, "r") as zip_ref:
        extract_dir = staging_dir / "extracted"
        safe_extract_zip(zip_ref, extract_dir)
    _flatten_single_root_folder(extract_dir)
    metadata = inspect_dataset_for_upload(extract_dir)
    validate_dataset_for_upload(extract_dir, metadata)
    return extract_dir, metadata


def _flatten_single_root_folder(target_dir: Path) -> None:
    contents = list(target_dir.iterdir())
    if len(contents) != 1 or not contents[0].is_dir():
        return
    single_dir = contents[0]
    structural_names = {"train", "training", "valid", "val", "validation", "test", "images", "labels", "masks", "annotations"}
    if single_dir.name.lower() in structural_names:
        return
    for item in single_dir.iterdir():
        shutil.move(str(item), str(target_dir / item.name))
    single_dir.rmdir()


def _dataset_profile(metadata: dict[str, Any], index_stats: dict[str, Any] | None = None) -> dict[str, Any]:
    metadata = normalize_dataset_metadata(metadata)
    workflow = dataset_workflow_metadata(metadata, get_catalog())
    ready_models = [model for model in workflow.get("compatible_models", []) if model.get("ready")]
    schema = metadata.get("label_schema") or {}
    labels = schema.get("classes") if isinstance(schema, dict) and schema.get("origin") == "label_studio" and schema.get("task") == "image_classification" else None
    display_classes = labels if isinstance(labels, list) and len(labels) == len(metadata["classes"]) and all(isinstance(label, str) and label for label in labels) else metadata["classes"]
    classes_known = True
    mask_class_ids = None
    if "coco_instances" in metadata["formats"] and not {"imagefolder", "yolo_detection"}.intersection(metadata["formats"]):
        display_classes = (metadata.get("coco") or {}).get("classes") or display_classes
    elif "semantic_masks" in metadata["formats"] and not display_classes:
        semantic = metadata.get("semantic_masks") or {}
        if semantic.get("classes_complete"):
            display_classes = [f"class ID {value}" for value in semantic.get("class_ids", [])]
            mask_class_ids = semantic.get("class_ids", [])
        elif isinstance(index_stats, dict):
            display_classes = sorted({name for split in index_stats.values() if isinstance(split, dict)
                                      for name in (split.get("classes") or {}) if name.lower() != "background"})
            if all(re.fullmatch(r"class ID \d+", name) for name in display_classes):
                mask_class_ids = sorted(int(name.removeprefix("class ID ")) for name in display_classes)
        else:
            classes_known = False
    return {
        "tasks": metadata["tasks"],
        "formats": metadata["formats"],
        "classes": display_classes,
        "classes_known": classes_known,
        "mask_class_ids": mask_class_ids,
        "image_count": metadata["image_count"],
        "size_bytes": metadata["size_bytes"],
        "warnings": metadata.get("warnings", []),
        "errors": metadata.get("errors", []),
        "source_format": workflow["source_format"],
        "dataset_task": workflow["dataset_task"],
        "dataset_tasks": workflow["dataset_tasks"],
        "canonical_task": workflow["canonical_task"],
        "canonical_format": workflow["canonical_format"],
        "normalized_formats": workflow["normalized_formats"],
        "annotation_stats": {**workflow["annotation_stats"], "classes": len(display_classes) if classes_known else None},
        "conversion_warnings": workflow.get("conversion_warnings", []),
        "compatible_models": workflow.get("compatible_models", []),
        "ready_models": ready_models,
        "export_cache": workflow.get("export_cache", []),
    }


def _dataset_metadata_is_current(metadata: Any) -> bool:
    required = {"formats", "tasks", "classes", "image_count", "size_bytes", "warnings", "errors"}
    return (
        isinstance(metadata, dict)
        and metadata.get("metadata_version") in {1, DATASET_METADATA_VERSION}
        and required.issubset(metadata)
    )


def _dataset_response(dataset_name: str, metadata: dict[str, Any]) -> dict[str, Any]:
    profile = _dataset_profile(metadata)
    return {
        "status": "success",
        "dataset_name": dataset_name,
        "tasks": profile["tasks"],
        "formats": profile["formats"],
        "classes": profile["classes"],
        "sourceFormat": profile["source_format"],
        "datasetTask": profile["dataset_task"],
        "datasetTasks": profile["dataset_tasks"],
        "canonicalTask": profile["canonical_task"],
        "canonicalFormat": profile["canonical_format"],
        "normalizedFormats": profile["normalized_formats"],
        "annotationStats": profile["annotation_stats"],
        "conversionWarnings": profile["conversion_warnings"],
        "compatibleModels": profile["compatible_models"],
        "readyModels": profile["ready_models"],
        "exportCache": profile["export_cache"],
    }


async def _inspect_uploaded_zip(request: Request, file: UploadFile) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    if not file.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only .zip files are supported")

    dataset_name = safe_dataset_name(file.filename)
    owner_id = _require_request_user_id(request)
    owner_root = owner_dataset_root(DATASET_DIR, owner_id)
    lease = getattr(request.state, 'storage_upload_lease', None)
    if lease:
        from security_utils import MAX_ARCHIVE_ENTRIES, MAX_ARCHIVE_MEMBER_BYTES, MAX_ARCHIVE_UNCOMPRESSED_BYTES
        def reserve_extraction():
            try:
                with zipfile.ZipFile(file.file) as archive:
                    entries = archive.infolist()
                    if any(entry.file_size < 0 or entry.file_size > MAX_ARCHIVE_MEMBER_BYTES for entry in entries):
                        raise HTTPException(413, 'ZIP entry exceeds the supported size.')
                    expanded = sum(entry.file_size for entry in entries)
                    if len(entries) > MAX_ARCHIVE_ENTRIES or expanded > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                        raise HTTPException(413, 'ZIP expands beyond the supported size or file count.')
                    lease.additional('extract', expanded + len(entries) * 8192 + 1024**2,
                                     namespace='dataset', path=owner_root.relative_to(DATASET_DIR))
            except zipfile.BadZipFile:
                raise HTTPException(400, 'Invalid ZIP file')
        await run_in_threadpool(reserve_extraction)
    staging_dir = staging_directory(owner_root)
    temp_zip_path: Path | None = None
    try:
        if lease:
            await file.seek(0)
            source = file.file
        else:
            temp_zip_path = await save_upload_to_temp(file, owner_root)
            source = temp_zip_path
        extract_dir, metadata = await run_in_threadpool(_extract_and_validate_upload, source, staging_dir)
        profile = _dataset_profile(metadata)
        staged = await run_in_threadpool(
            staged_uploads.create,
            owner_id,
            dataset_name,
            extract_dir,
            profile,
        )
        return {
            "dataset_name": dataset_name,
            "profile": profile,
            "uploadToken": staged["token"],
            "expiresAt": staged["expires_at"],
        }
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Invalid ZIP file")
    except PublicError:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        if temp_zip_path and temp_zip_path.exists():
            temp_zip_path.unlink()


async def _import_uploaded_zip(request: Request, file: UploadFile) -> dict[str, Any]:
    inspected = await _inspect_uploaded_zip(request, file)
    return await asyncio.to_thread(import_dataset, StagedImportRequest(uploadToken=inspected['uploadToken']), request)


@app.get("/")
def read_root():
    return {
        "message": "Computer Vision Training Backend is running",
        "catalog_url": "/api/model-catalog",
    }


@app.get("/api/model-catalog")
def model_catalog():
    return get_catalog()


@app.get("/api/resource-profile")
def resource_profile():
    return get_resource_profile()


def _resource_plan_summary(plan: dict[str, Any]) -> dict[str, Any]:
    """Surface the numbers resource_guard already computed, for display only.

    This does not re-derive anything: `estimated_vram_mb` and `safe_vram_mb`
    come straight from the plan. `isWithinLimit` mirrors the same comparison
    resource_guard uses internally (CPU runs have no VRAM budget, so they are
    always within limit).
    """
    estimated = int(plan.get("estimated_vram_mb", 0) or 0)
    safe_limit = int(plan.get("safe_vram_mb", 0) or 0)
    is_cpu = str(plan.get("device", "")).lower().startswith("cpu")
    return {
        "estimatedVramMb": estimated,
        "safeLimitMb": safe_limit,
        "isWithinLimit": True if is_cpu else estimated <= safe_limit,
        "device": plan.get("device"),
        "batchSize": plan.get("batch_size"),
        "warnings": plan.get("warnings", []),
        "errors": plan.get("errors", []),
        "suggestions": plan.get("suggestions", []),
    }


@app.post("/api/resource-plan/preview")
def preview_resource_plan(payload: ResourcePlanPreviewRequest, request: Request):
    """Read-only preview of the memory plan for a draft configuration.

    Uses validate_resource_plan (not enforce_*) so an over-budget config is
    reported instead of rejected. The training path keeps using
    enforce_resource_plan unchanged.
    """
    _require_request_user_id(request)
    if os.getenv('COMPUTE_REQUIRED', 'false').lower() == 'true':
        compute.require_enabled()
    if get_model(payload.model_type) is None:
        raise HTTPException(status_code=400, detail=f"Unsupported model_type: {payload.model_type}")
    params = dict(payload.params or {})
    if compute.enabled():
        params.pop('device', None)
    try:
        validate_model_params(payload.model_type, {**params, 'batch_size': payload.batch_size})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    plan = compute.resource_plan(payload.model_type, params, payload.batch_size,
           payload.execution.model_dump() if payload.execution else None) if compute.enabled() else validate_resource_plan(
        payload.model_type,
        params=params,
        batch_size=payload.batch_size,
    )
    return {"status": "success", "ok": plan["ok"], **_resource_plan_summary(plan)}


@app.post("/api/train")
def start_train(train_request: TrainRequest, request: Request):
    return _start_train_request(train_request, request)


def _start_train_request(train_request: TrainRequest, request: Request, task_id: str | None = None):
    if os.getenv('COMPUTE_REQUIRED', 'false').lower() == 'true':
        compute.require_enabled()
    if compute.enabled():
        train_request.execution = ExecutionSelection(**compute.execution_selection(
            train_request.execution.model_dump() if train_request.execution else None, train_request.params))
    elif train_request.execution:
        if train_request.execution.mode != 'cpu':
            compute.require_enabled()
        train_request.params = {**train_request.params, 'device': 'cpu'}
    model_entry = get_model(train_request.model_type)
    if model_entry is None:
        raise HTTPException(status_code=400, detail=f"Unsupported model_type: {train_request.model_type}")

    task_type = train_request.task_type or model_entry["task_type"]
    if task_type != model_entry["task_type"]:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{train_request.model_type}' belongs to task '{model_entry['task_type']}', not '{task_type}'.",
        )
    try:
        validate_slug(train_request.project_name, "project name")
        if train_request.dataset_name:
            validate_slug(train_request.dataset_name, "dataset name")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    for key, value in {"epochs": train_request.epochs, "batch_size": train_request.batch_size}.items():
        if key in train_request.params and train_request.params[key] != value:
            raise HTTPException(status_code=400, detail=f"Param '{key}' must match top-level '{key}'.")
    model_name = _model_name_from_request(train_request, model_entry)
    try:
        extra_args = _extra_args_from_request(train_request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        resource_plan = compute.resource_plan(train_request.model_type, extra_args, train_request.batch_size,
           train_request.execution.model_dump() if train_request.execution else None) if compute.enabled() else enforce_resource_plan(
            train_request.model_type,
            params=extra_args,
            batch_size=train_request.batch_size,
        )
        if not resource_plan['ok']:
            raise ResourcePlanError(resource_plan['errors'], resource_plan['suggestions'])
        extra_args = resource_plan["normalized_params"]
    except ResourcePlanError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        job_id = training_service.start_training_container(
            task_type=task_type,
            model_type=train_request.model_type,
            model_name=model_name,
            epochs=train_request.epochs,
            batch_size=train_request.batch_size,
            project_name=train_request.project_name,
            dataset_name=train_request.dataset_name,
            extra_args=extra_args,
            resource_plan=resource_plan,
            owner_id=_require_request_user_id(request),
            owner_email=_request_user_email(request),
            task_id=task_id,
            execution=train_request.execution.model_dump() if train_request.execution else None,
        )
        return {
            "status": "success",
            "job_id": job_id,
            "container_id": job_id,
            "resourcePlan": _resource_plan_summary(resource_plan),
        }
    except PublicError:
        raise
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/status/{job_id}")
def get_status(job_id: str, request: Request):
    _assert_job_visible(job_id, request)
    status = training_service.get_container_status(job_id)
    return {"job_id": job_id, "container_id": job_id, "status": status}


@app.get("/api/logs/{job_id}")
def get_logs(job_id: str, request: Request):
    _assert_job_visible(job_id, request)
    logs = training_service.get_container_logs(job_id)
    return {"job_id": job_id, "container_id": job_id, "logs": logs}


@app.get("/api/metrics/{project_name}")
def get_metrics(project_name: str, request: Request):
    try:
        validate_slug(project_name, "project name")
        owner_id = _require_request_user_id(request)
        _assert_run_visible(project_name, request)
        run_dir = _resolve_owned_run_dir(project_name, owner_id)
        metrics = training_service.get_training_metrics(project_name, owner_id=owner_id, storage_path=run_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not metrics:
        return {"status": "no_data", "metrics": []}
    return {"status": "success", "metrics": metrics, "insights": []}


@app.post("/api/stop/{job_id}")
def stop_train(job_id: str, request: Request):
    _assert_job_visible(job_id, request)
    try:
        status = training_service.stop_training_container(job_id)
        return {"status": status}
    except Exception as exc:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str, request: Request):
    _assert_job_visible(job_id, request)
    snapshot = await asyncio.to_thread(training_service.get_job_snapshot, job_id)
    if snapshot["status"] == "not_found":
        raise HTTPException(status_code=404, detail="Job not found")

    async def stream():
        initial_log, log_offset, _ = await asyncio.to_thread(training_service.read_job_log_chunk, job_id, -1)
        snapshot["logs"] = initial_log
        snapshot["log_offset"] = log_offset
        previous_metrics = json.dumps(snapshot["metrics"], sort_keys=True)
        has_non_empty_metrics = bool(snapshot["metrics"])
        previous_status = snapshot["status"]
        yield sse_event("snapshot", snapshot)
        if previous_status in TERMINAL_STATUSES:
            yield sse_event("end", {"status": previous_status})
            return

        heartbeat_ticks = 0
        while True:
            await asyncio.sleep(1)
            current = await asyncio.to_thread(training_service.get_job_snapshot, job_id)
            current_status = current["status"]
            current_metrics_rows = current["metrics"]
            current_metrics = json.dumps(current_metrics_rows, sort_keys=True)
            sent_event = False

            chunk, log_offset, replace = await asyncio.to_thread(training_service.read_job_log_chunk, job_id, log_offset)
            if chunk:
                yield sse_event("log", {"text": chunk, "replace": replace})
                sent_event = True
            if current_metrics != previous_metrics and (current_metrics_rows or not has_non_empty_metrics):
                yield sse_event("metrics", {"metrics": current_metrics_rows})
                previous_metrics = current_metrics
                if current_metrics_rows:
                    has_non_empty_metrics = True
                sent_event = True
            if current_status != previous_status:
                yield sse_event("status", {"status": current_status})
                previous_status = current_status
                sent_event = True
            if current_status in TERMINAL_STATUSES or current_status == "not_found":
                yield sse_event("end", {"status": current_status})
                return

            heartbeat_ticks = 0 if sent_event else heartbeat_ticks + 1
            if heartbeat_ticks >= 15:
                yield heartbeat()
                heartbeat_ticks = 0

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/datasets")
def list_datasets(request: Request, includePending: bool = False):
    request_owner = _require_request_user_id(request)
    datasets = []
    if not DATASET_DIR.exists():
        return {"datasets": []}

    records = resource_repository.list_datasets(request_owner) if resource_repository.enabled else []
    items = [(registered_storage_path(DATASET_DIR, row["storage_path"]), row) for row in records]
    if not resource_repository.enabled:
        items = [(item, None) for item in DATASET_DIR.iterdir() if item.is_dir() and not item.name.startswith(".")]
    for item, record in sorted(items, key=lambda pair: pair[0].name.lower()):
        if not item.is_dir() or item.name.startswith("."):
            continue
        owner_id = record.get("owner_user_id") if record else _dataset_owner(item)
        if owner_id != request_owner:
            continue

        stored_metadata = record.get("metadata") if record else None
        if isinstance(stored_metadata, str):
            try:
                stored_metadata = json.loads(stored_metadata)
            except json.JSONDecodeError:
                stored_metadata = None
        metadata_is_usable = _dataset_metadata_is_current(stored_metadata)
        metadata = normalize_dataset_metadata(stored_metadata) if metadata_is_usable else inspect_dataset(item)
        if record and metadata != stored_metadata:
            resource_repository.update_dataset_metadata(record["id"], metadata)
        metadata["export_cache"] = export_cache_metadata(item)
        profile = _dataset_profile(metadata, record.get("index_stats") if record else None)
        label_schema = metadata.get("label_schema") or {}
        label_schema = label_schema if isinstance(label_schema, dict) and label_schema.get("origin") == "label_studio" else None
        polygon_ids = (metadata.get("coco") or {}).get("polygon_category_ids")
        if not label_schema and polygon_ids and "semantic_masks" not in metadata["formats"]:
            label_schema = {"origin": "coco", "num_classes": len(polygon_ids) + 1}
        created = record["created_at"].isoformat() if record and record.get("created_at") else datetime.fromtimestamp(item.stat().st_ctime, timezone.utc).isoformat()
        datasets.append(
            {
                "id": str(record.get("id")) if record else item.name,
                "name": item.name,
                "collectionId": str(record["collection_id"]) if record and record.get("collection_id") else None,
                "collectionName": record.get("collection_name") if record else None,
                "version": record.get("version") if record else None,
                "contentSha256": record.get("content_sha256") if record else None,
                "images": metadata["image_count"],
                "classes": profile["classes"],
                "classesKnown": profile["classes_known"],
                "maskClassIds": profile["mask_class_ids"],
                "labelSchema": {"origin": label_schema["origin"], "numClasses": label_schema.get("num_classes")} if label_schema else None,
                "createdAt": created,
                "size": format_bytes(metadata["size_bytes"]),
                "tasks": metadata["tasks"],
                "formats": metadata["formats"],
                "warnings": metadata["warnings"],
                "errors": metadata.get("errors", []),
                "yamlPath": metadata["yaml_path"],
                "sourceFormat": profile["source_format"],
                "datasetTask": profile["dataset_task"],
                "datasetTasks": profile["dataset_tasks"],
                "canonicalTask": profile["canonical_task"],
                "canonicalFormat": profile["canonical_format"],
                "normalizedFormats": profile["normalized_formats"],
                "annotationStats": profile["annotation_stats"],
                "conversionWarnings": profile["conversion_warnings"],
                "compatibleModels": profile["compatible_models"],
                "readyModels": profile["ready_models"],
                "exportCache": profile["export_cache"],
                "createdBy": owner_id,
            }
        )

    result = {"datasets": datasets}
    if includePending and resource_repository.enabled:
        with resource_repository._connect() as connection:
            pending = connection.execute(
                """select id,slug from dataset_import_intents
                   where owner_user_id=%s and status='pending' order by created_at""", (request_owner,)
            ).fetchall()
        result["pendingImports"] = [
            {"id": str(row["id"]), "name": row["slug"],
             "canCancel": not owner_dataset_path(DATASET_DIR, request_owner, row["slug"]).exists()}
            for row in pending
        ]
    return result


@app.post("/api/datasets/inspect-upload")
async def inspect_dataset_upload(request: Request, file: UploadFile = File(...)):
    _require_request_user_id(request)
    result = await _inspect_uploaded_zip(request, file)
    return {"status": "success", **result}


@app.delete("/api/datasets/staged-uploads/{token}")
def discard_staged_upload(token: str, request: Request):
    owner_id = _require_request_user_id(request)
    try:
        staged_uploads._validate_token(token)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid upload token") from exc
    token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
    with named_file_lock(DATASET_DIR, dataset_lock_name(owner_id, token_hash), "dataset import"):
        if resource_repository.enabled:
            with resource_repository._connect() as connection:
                intent = connection.execute(
                    "select id from dataset_import_intents where owner_user_id=%s and token_sha256=%s",
                    (owner_id, token_hash),
                ).fetchone()
            if intent:
                raise HTTPException(status_code=409, detail="Dataset import already exists for this upload.")
        try:
            discarded = staged_uploads.discard(token, owner_id)
        except OSError as exc:
            logging.getLogger(__name__).exception("Failed to clear staged upload for %s", owner_id)
            raise HTTPException(status_code=503, detail="Could not clear the staged upload. Please retry.") from exc
    if discarded:
        request_storage_reconcile(owner_id)
        try:
            storage_service.trim_idle(owner_id)
        except Exception:
            logging.getLogger(__name__).warning("Failed to trim storage after discarding staged upload for %s", owner_id, exc_info=True)
    return {"ok": True, "discarded": discarded}


def _import_by_id(owner_id: str, import_id: uuid.UUID):
    if not resource_repository.enabled:
        raise HTTPException(status_code=503, detail="Dataset registry is unavailable")
    with resource_repository._connect() as connection:
        row = connection.execute(
            "select token_sha256,slug from dataset_import_intents where owner_user_id=%s and id=%s",
            (owner_id, import_id),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Import not found.")
    return row


@app.delete("/api/datasets/imports/{import_id}")
def cancel_dataset_import(import_id: uuid.UUID, request: Request):
    owner_id = _require_request_user_id(request)
    row = _import_by_id(owner_id, import_id)
    digest, slug = row["token_sha256"], row["slug"]
    try:
        with named_file_lock(DATASET_DIR, dataset_lock_name(owner_id, digest), "dataset import"), \
                resource_repository.dataset_guard(owner_id, slug) as connection:
            # Never remove the destination. A database failure after rename is recoverable.
            if owner_dataset_path(DATASET_DIR, owner_id, slug).exists():
                raise HTTPException(status_code=409, detail="Files already moved. Resume the import instead.")
            removed = connection.execute(
                """delete from dataset_import_intents where owner_user_id=%s and id=%s
                   and status='pending' and dataset_id is null returning id""", (owner_id, import_id)
            ).fetchone()
            if not removed:
                raise HTTPException(status_code=409, detail="Import is no longer pending.")
            token = staged_uploads.find_token(owner_id, digest)
            if token:
                stage = staged_uploads.consuming_path(token, owner_id)
                if not stage.exists():
                    stage = stage.with_name(token)
                shutil.rmtree(stage)
    except (FileExistsError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if token:
        request_storage_reconcile(owner_id)
    return {"status": "cancelled"}


@app.post("/api/datasets/import")
def import_dataset(payload: StagedImportRequest, request: Request):
    from storage_service import write_lease
    with write_lease(_require_request_user_id(request), 32 * 1024**2):
        return _import_dataset(payload, request)


def _import_dataset(payload: StagedImportRequest, request: Request):
    owner_id = _require_request_user_id(request)
    token = payload.uploadToken
    if not resource_repository.enabled:
        raise HTTPException(status_code=503, detail='Dataset registry is unavailable')
    if payload.importId and not token:
        token_hash = _import_by_id(owner_id, payload.importId)["token_sha256"]
    elif token and not payload.importId and re.fullmatch(r'[a-zA-Z0-9_-]+', token):
        token_hash = hashlib.sha256(token.encode('ascii')).hexdigest()
    else:
        raise HTTPException(status_code=400, detail='Provide one upload token or import ID.')
    try:
        with named_file_lock(DATASET_DIR, dataset_lock_name(owner_id, token_hash), 'dataset import'):
            with resource_repository._connect() as connection:
                intent = connection.execute(
                    'select * from dataset_import_intents where owner_user_id=%s and token_sha256=%s',
                    (owner_id, token_hash),
                ).fetchone()
            if payload.importId:
                if not intent or intent["id"] != payload.importId:
                    raise HTTPException(status_code=404, detail="Import not found.")
                token = staged_uploads.find_token(owner_id, token_hash)
            if not intent:
                staged, extracted_dir, stage_dir = staged_uploads.peek(token, owner_id)
                original_name = validate_slug(str(staged['dataset_name']), 'dataset name')
                metadata = inspect_dataset_for_upload(extracted_dir)
                validate_dataset_for_upload(extracted_dir, metadata)
                content_hash = write_manifest(stage_dir, source_manifest(extracted_dir, metadata))
                with resource_repository.dataset_guard(owner_id, original_name) as connection:
                    if not connection.execute('select 1 from "user" where id=%s and not coalesce(banned,false) for share', (owner_id,)).fetchone():
                        raise HTTPException(status_code=403, detail='This account is disabled.')
                    intent = connection.execute(
                        'select * from dataset_import_intents where owner_user_id=%s and token_sha256=%s',
                        (owner_id, token_hash),
                    ).fetchone()
                    if not intent:
                        collection = resource_repository.reserve_dataset_version(owner_id, original_name, payload.collectionId, connection)
                        suffix = f"-{str(collection['id'])[:8]}-v{collection['reserved_version']}"
                        slug = original_name[:128 - len(suffix)].rstrip('.') + suffix
                        intent = connection.execute(
                            '''insert into dataset_import_intents(owner_user_id,token_sha256,collection_id,version,slug,metadata,content_sha256)
                               values(%s,%s,%s,%s,%s,%s::jsonb,%s) returning *''',
                            (owner_id, token_hash, collection['id'], collection['reserved_version'], slug,
                             json.dumps(metadata), content_hash),
                        ).fetchone()
            if payload.collectionId and str(payload.collectionId) != str(intent['collection_id']):
                raise HTTPException(status_code=409, detail='This upload is already associated with another dataset collection.')
            dataset_name = str(intent['slug'])
            target_dir = owner_dataset_path(DATASET_DIR, owner_id, dataset_name)
            stage_dir = staged_uploads.consuming_path(token, owner_id) if token else None
            with resource_repository.dataset_guard(owner_id, dataset_name) as connection:
                if not connection.execute('select 1 from "user" where id=%s and not coalesce(banned,false) for share', (owner_id,)).fetchone():
                    raise HTTPException(status_code=403, detail='This account is disabled.')
                intent = connection.execute(
                    'select * from dataset_import_intents where owner_user_id=%s and token_sha256=%s for update',
                    (owner_id, token_hash),
                ).fetchone()
                if intent['status'] == 'completed':
                    record = resource_repository.get_dataset(owner_id, dataset_name, connection)
                    if not record:
                        raise HTTPException(status_code=410, detail='This imported dataset was deleted.')
                    metadata = record['metadata']
                else:
                    metadata = dict(intent['metadata'])
                    if not target_dir.exists():
                        if not stage_dir:
                            raise HTTPException(status_code=410, detail="Upload expired. Cancel the import and upload the ZIP again.")
                        if stage_dir.is_dir():
                            staged = StagedUploadStore._read_manifest(stage_dir)
                            if staged.get('owner_id') != owner_id or staged.get('token') != token:
                                raise HTTPException(status_code=404, detail='Pending upload was not found')
                            extracted_dir = contained_path(stage_dir, 'dataset')
                        else:
                            _staged, extracted_dir, stage_dir = staged_uploads.consume(token, owner_id, reserved=True)
                        if not extracted_dir.is_dir() or not (stage_dir / MANIFEST_NAME).is_file():
                            raise HTTPException(status_code=410, detail='Pending upload expired. Upload the ZIP again.')
                        source = json.loads((stage_dir / MANIFEST_NAME).read_bytes())
                        if encode_manifest(source)[1] != intent['content_sha256'] or encode_manifest(source_manifest(extracted_dir, metadata))[1] != intent['content_sha256']:
                            raise HTTPException(status_code=409, detail='Pending upload changed after inspection. Upload the ZIP again.')
                        metadata['yaml_path'] = str(find_dataset_yaml(target_dir) or '')
                        workflow = dataset_workflow_metadata(metadata, get_catalog())
                        _write_dataset_metadata(extracted_dir, request, workflow)
                        write_manifest(extracted_dir, source)
                        target_dir.parent.mkdir(parents=True, exist_ok=True)
                        extracted_dir.replace(target_dir)
                    source_path = target_dir / MANIFEST_NAME
                    if not source_path.is_file() or hashlib.sha256(source_path.read_bytes()).hexdigest() != intent['content_sha256']:
                        raise HTTPException(status_code=409, detail='Dataset storage does not match the reserved import.')
                    metadata['yaml_path'] = str(find_dataset_yaml(target_dir) or '')
                    record = resource_repository.get_dataset(owner_id, dataset_name, connection)
                    if record:
                        if str(record.get('collection_id')) != str(intent['collection_id']) or record.get('content_sha256') != intent['content_sha256']:
                            raise HTTPException(status_code=409, detail='Dataset destination is already in use.')
                    else:
                        collection = {'id': intent['collection_id'], 'reserved_version': intent['version']}
                        record = resource_repository.insert_dataset_version(owner_id, _request_user_email(request), dataset_name,
                                      target_dir, metadata, collection, intent['content_sha256'], connection)
                    connection.execute("update dataset_import_intents set status='completed',dataset_id=%s,updated_at=now() where id=%s",
                                       (record['id'], intent['id']))
                    from notification_service import emit
                    emit(connection, owner_id, f"dataset-import:{intent['id']}", 'import', 'completed', '/dataset')
            if stage_dir and stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            return {**_dataset_response(dataset_name, metadata), 'id': str(record['id']),
                    'collectionId': str(intent['collection_id']), 'version': intent['version'], 'contentSha256': intent['content_sha256']}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/upload-dataset")
async def upload_dataset(request: Request, file: UploadFile = File(...)):
    return await _import_uploaded_zip(request, file)


@app.delete("/api/datasets/{dataset_name}")
def delete_dataset(dataset_name: str, request: Request):
    owner_id = _require_request_user_id(request)
    try:
        validate_slug(dataset_name, "dataset name")
        record = resource_repository.get_dataset(owner_id, dataset_name) if resource_repository.enabled else None
        target_dir = registered_storage_path(DATASET_DIR, record["storage_path"]) if record else owner_dataset_path(DATASET_DIR, owner_id, dataset_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not target_dir.exists():
        raise HTTPException(status_code=404, detail="Dataset not found")
    removal: ReversibleDirectoryRemoval | None = None
    try:
        with resource_repository.dataset_guard(owner_id, dataset_name) as connection:
            record = resource_repository.get_dataset(owner_id, dataset_name, connection)
            if resource_repository.enabled and not record:
                raise HTTPException(status_code=404, detail="Dataset not found")
            if not resource_repository.enabled:
                _assert_owned_resource_visible(_dataset_owner(target_dir), request)
            active = resource_repository.active_runs_for_dataset(record.get("id") if record else None, connection)
            if active:
                names = ", ".join(str(run["run_slug"]) for run in active)
                raise HTTPException(status_code=409, detail=f"Dataset is in use by active training run(s): {names}")
            removal = ReversibleDirectoryRemoval(target_dir).apply()
            if record:
                resource_repository.mark_dataset_deleted(record["id"], connection)
        removal.commit()
        request_storage_reconcile(owner_id)
        return {"status": "success"}
    except HTTPException:
        if removal is not None:
            removal.rollback()
        raise
    except Exception as exc:
        if removal is not None:
            removal.rollback()
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/datasets/{dataset_name}/impact")
def dataset_delete_impact(dataset_name: str, request: Request):
    owner_id = _require_request_user_id(request)
    try:
        validate_slug(dataset_name, 'dataset name')
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    record = resource_repository.get_dataset(owner_id, dataset_name)
    if not record:
        raise HTTPException(status_code=404, detail='Dataset not found')
    return resource_repository.dataset_usage(owner_id, record['id'], dataset_name)


@app.get("/api/tasks")
def list_tasks(request: Request):
    with resource_repository.session() as connection:
        owner_id = _require_request_user_id(request, connection=connection)
        rows = resource_repository.list_tasks(owner_id, connection=connection)
    return {"tasks": [_task_response(row) for row in rows]}


@app.post("/api/tasks", status_code=201)
def create_task(payload: TaskCreateRequest, request: Request):
    display_name = payload.display_name.strip()
    if not display_name:
        raise HTTPException(status_code=400, detail="Project name is required")
    row = resource_repository.create_task(
        _require_request_user_id(request), _request_user_email(request), display_name
    )
    return _task_response(row)


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str, request: Request):
    with resource_repository.session() as connection:
        owner_id = _require_request_user_id(request, connection=connection)
        row = resource_repository.get_task(owner_id, task_id, connection=connection)
    if not row:
        raise HTTPException(status_code=404, detail="Training task not found")
    run = training_service.get_run_artifacts(row)
    return _task_response(row, run)


@app.patch("/api/tasks/{task_id}")
def update_task(task_id: str, payload: TaskDraftRequest, request: Request):
    owner_id = _require_request_user_id(request)
    current = resource_repository.get_task(owner_id, task_id)
    if not current:
        raise HTTPException(status_code=404, detail="Training task not found")
    if current["status"] != "draft":
        raise HTTPException(status_code=409, detail="Only draft tasks can be edited")
    model = get_model(payload.model_type)
    if not model or model["task_type"] != payload.task_type:
        raise HTTPException(status_code=400, detail="The selected model does not belong to this task")
    if payload.dataset_name:
        try:
            validate_slug(payload.dataset_name, "dataset name")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    params = dict(payload.params)
    legacy = {**params, '_device_selection': payload.device_selection}
    if payload.execution:
        execution = compute.execution_selection(payload.execution.model_dump())
    elif compute.enabled():
        execution = compute.execution_selection(params=legacy)
    else:
        device = str(params.get('device', 'auto'))
        execution = ({'mode': 'auto', 'gpuUuid': None} if payload.device_selection == 'auto' or device == 'auto'
                     else {'mode': 'cpu', 'gpuUuid': None} if device == 'cpu'
                     else {'mode': 'gpu', 'gpuUuid': None, 'needsSelection': True})
    params.update({
        "epochs": payload.epochs,
        "batch_size": payload.batch_size,
        "_device_selection": payload.device_selection,
        "_execution": execution,
    })
    row = resource_repository.update_task_draft(owner_id, task_id, {
        "display_name": payload.display_name.strip() or "cv_run",
        "task_type": payload.task_type,
        "model_type": payload.model_type,
        "model_name": payload.model_name,
        "dataset_slug": payload.dataset_name,
        "params": params,
    })
    if not row:
        raise HTTPException(status_code=409, detail="Task changed while it was being saved")
    return _task_response(row)


@app.post("/api/tasks/{task_id}/start")
def start_task(task_id: str, request: Request):
    owner_id = _require_request_user_id(request)
    row = resource_repository.get_task(owner_id, task_id)
    if not row:
        raise HTTPException(status_code=404, detail="Training task not found")
    if row["status"] != "draft":
        raise HTTPException(status_code=409, detail="Training task has already been started")
    if not row.get("dataset_slug"):
        raise HTTPException(status_code=400, detail="Select a compatible dataset before training")
    params = dict(row.get("params") or {})
    stored_execution = row.get('execution') or params.get('_execution')
    if stored_execution:
        stored_execution = compute.execution_selection(stored_execution)
    elif compute.enabled():
        stored_execution = compute.execution_selection(params=params)
    run_slug = f"{safe_dataset_name(str(row.get('display_name') or 'cv_run'))}_{str(row['id']).replace('-', '')[:8]}"
    train_request = TrainRequest(
        task_type=row["task_type"], model_type=row["model_type"], model_name=row.get("model_name"),
        dataset_name=row["dataset_slug"], project_name=run_slug,
        epochs=int(params.get("epochs", 50)), batch_size=int(params.get("batch_size", 16)),
        params={key: value for key, value in params.items() if not key.startswith("_")},
        execution=stored_execution,
    )
    result = _start_train_request(train_request, request, task_id=task_id)
    return {**result, "task_id": task_id}


@app.post('/api/tasks/{task_id}/clone', status_code=201)
def clone_task(task_id: str, request: Request):
    owner_id = _require_request_user_id(request)
    row = resource_repository.get_task(owner_id, task_id)
    if not row:
        raise PublicError('NOT_FOUND', 'Training task not found.', status=404)
    if row['status'] in {'queued','running','started','stopping','recovery_pending'}:
        raise PublicError('RUN_IN_USE', 'Stop this run before creating another draft.', status=409)
    draft = resource_repository.create_task(owner_id, _request_user_email(request), row['display_name'])
    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    suffix = f" (copy {timestamp} - {str(draft['id']).replace('-', '')[:8]})"
    values = {**row, 'display_name': str(row['display_name'] or 'cv_run')[:100 - len(suffix)] + suffix,
              'params': {**row.get('params', {}), '_execution': row.get('execution') or {'mode': 'auto', 'gpuUuid': None}}}
    copied = resource_repository.update_task_draft(owner_id, draft['id'], values)
    return _task_response(copied)


@app.post("/api/tasks/{task_id}/stop")
def stop_task(task_id: str, request: Request):
    row = resource_repository.get_task(_require_request_user_id(request), task_id)
    if not row:
        raise HTTPException(status_code=404, detail="Training task not found")
    if not row.get("rq_job_id") or row["status"] not in {"queued", "running", "started", "stopping", "recovery_pending"}:
        raise HTTPException(status_code=409, detail="Training task is not active")
    try:
        return {"status": training_service.stop_training_container(row["rq_job_id"])}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/tasks/{task_id}/logs")
def task_logs(task_id: str, request: Request):
    row = resource_repository.get_task(_require_request_user_id(request), task_id)
    if not row:
        raise HTTPException(status_code=404, detail="Training task not found")
    if row.get("storage_path"):
        run_dir = registered_storage_path(RUNS_DIR, row["storage_path"])
        log_path = contained_path(run_dir, "train.log")
        if log_path.is_file():
            limit = 1024 * 1024
            size = log_path.stat().st_size
            with open(log_path, "rb") as file:
                file.seek(max(0, size - limit))
                content = file.read(limit).decode("utf-8", errors="replace")
            prefix = "[Earlier log output omitted]\n" if size > limit else ""
            return {"logs": prefix + content}
    if row.get("rq_job_id"):
        return {"logs": training_service.get_container_logs(str(row["rq_job_id"]))}
    return {"logs": ""}


@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: str, request: Request):
    owner_id = _require_request_user_id(request)
    row = resource_repository.get_task(owner_id, task_id)
    if not row:
        raise HTTPException(status_code=404, detail="Training task not found")
    if row["status"] in {"queued", "running", "started", "stopping", "recovery_pending"}:
        raise HTTPException(status_code=409, detail="Stop the active training task before deleting it")
    removal: ReversibleDirectoryRemoval | None = None
    try:
        if compute.enabled():
            with compute.run_guard(owner_id, task_id) as c:
                if row.get('storage_path'):
                    path = registered_storage_path(RUNS_DIR, row['storage_path'])
                    if path.is_dir():
                        removal = ReversibleDirectoryRemoval(path).apply()
                deleted = c.execute('delete from training_tasks where id=%s returning id', (task_id,)).fetchone()
        else:
            if row.get("storage_path"):
                path = registered_storage_path(RUNS_DIR, row["storage_path"])
                if path.is_dir():
                    removal = ReversibleDirectoryRemoval(path).apply()
            deleted = resource_repository.delete_task(owner_id, task_id)
        if not deleted:
            raise HTTPException(status_code=409, detail="Training task could not be deleted")
        if removal:
            removal.commit()
            request_storage_reconcile(owner_id)
        return {"status": "success"}
    except (HTTPException, PublicError):
        if removal:
            removal.rollback()
        raise
    except Exception as exc:
        if removal:
            removal.rollback()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/runs")
def list_runs(request: Request):
    return {"runs": training_service.list_runs(owner_id=_require_request_user_id(request))}


@app.delete("/api/runs/{project_name}")
def delete_run(project_name: str, request: Request):
    owner_id = _require_request_user_id(request)
    record = resource_repository.get_run(owner_id, project_name)
    if record and record.get("status") in {"queued", "running", "started", "stopping"}:
        raise HTTPException(status_code=409, detail="Stop the active training run before deleting it")
    try:
        validate_slug(project_name, "project name")
        _assert_run_visible(project_name, request)
        project_dir = _resolve_owned_run_dir(project_name, owner_id, record)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not project_dir.exists() or not project_dir.is_dir():
        raise HTTPException(status_code=404, detail="Run not found")
    removal: ReversibleDirectoryRemoval | None = None
    try:
        if compute.enabled() and record:
            with compute.run_guard(owner_id, record['id']) as c:
                removal = ReversibleDirectoryRemoval(project_dir).apply()
                c.execute('delete from training_tasks where id=%s', (record['id'],))
        else:
            removal = ReversibleDirectoryRemoval(project_dir).apply()
            resource_repository.delete_run_by_slug(owner_id, project_name)
        removal.commit()
        request_storage_reconcile(owner_id)
        return {"status": "success"}
    except PublicError:
        if removal is not None:
            removal.rollback()
        raise
    except Exception as exc:
        if removal is not None:
            removal.rollback()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _run_record_for_predict(project_name: str, request: Request) -> dict[str, Any] | None:
    """Resolve a run the caller owns, or raise the appropriate HTTP error."""
    validate_slug(project_name, "project name")
    _assert_run_visible(project_name, request)
    if not resource_repository.enabled:
        return None
    record = resource_repository.get_run(_require_request_user_id(request), project_name)
    if not record:
        raise HTTPException(status_code=404, detail="Run not found")
    return record


@app.post("/api/runs/{project_name}/predict")
async def predict_run(
    project_name: str,
    request: Request,
    file: UploadFile = File(...),
    threshold: float | None = Form(None),
    execution: str | None = Form(None),
):
    """Run one uploaded image through a completed run's trained model.

    Supports image classification (top-k labels), object detection (bounding
    boxes), and segmentation (semantic or instance mask overlay).
    """
    owner_id = _require_request_user_id(request)
    if threshold is not None and (not math.isfinite(threshold) or not 0 <= threshold <= 1):
        raise PublicError('INVALID_THRESHOLD', 'Confidence threshold must be a finite number between 0 and 1.')
    try:
        record = _run_record_for_predict(project_name, request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    run_dir = _resolve_owned_run_dir(project_name, owner_id, record)
    config = _read_json_file(contained_path(run_dir, "job_config.json"))
    task_type = str((record or {}).get("task_type") or config.get("task_type") or "")
    model_type = str((record or {}).get("model_type") or config.get("model_type") or "")
    status = str((record or {}).get("status") or "")

    if task_type not in ("image_classification", DETECTION_TASK_TYPE, SEGMENTATION_TASK_TYPE):
        raise HTTPException(
            status_code=400,
            detail="Model testing supports image classification, object detection, and segmentation runs only.",
        )
    if record is not None and status != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"This run is '{status or 'unknown'}'. Only completed runs can be tested.",
        )

    try:
        check_rate_limit(owner_id)
    except RateLimitExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc

    # Read with a hard cap so an oversized upload cannot be buffered in full.
    payload = await file.read(MAX_INFERENCE_IMAGE_BYTES + 1)
    if len(payload) > MAX_INFERENCE_IMAGE_BYTES:
        limit_mb = MAX_INFERENCE_IMAGE_BYTES / 1024 / 1024
        raise HTTPException(status_code=400, detail=f"The image is larger than the {limit_mb:.0f} MB limit.")

    if not run_dir.is_dir():
        raise HTTPException(status_code=404, detail="Run not found")

    if compute.enabled():
        from prediction_submission import submit_single
        try:
            selection = compute.execution_selection(json.loads(execution) if execution else {'mode': 'auto'})
        except (ValueError, TypeError, AttributeError) as exc:
            raise PublicError('INVALID_EXECUTION', 'Choose Auto GPU, a GPU, or CPU.') from exc
        row = await submit_single(owner_id, record, config, payload, file.filename or 'image', selection,
                                  threshold, request.headers.get('idempotency-key', ''))
        return JSONResponse(json.loads(json.dumps(compute.public_job(row), default=str)), status_code=202)

    try:
        # Runs off the event loop: loading a checkpoint and the forward pass are
        # both blocking CPU work.
        if task_type == DETECTION_TASK_TYPE:
            result = await asyncio.to_thread(
                predict_detection, run_dir, payload, model_type, threshold
            )
        elif task_type == SEGMENTATION_TASK_TYPE:
            result = await asyncio.to_thread(
                predict_segmentation, run_dir, payload, model_type, threshold
            )
        else:
            result = await asyncio.to_thread(predict_image, run_dir, payload)
    except InferenceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except InferenceUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return {"status": "success", "runSlug": project_name, "taskType": task_type, **result}


@app.post('/api/runs/{project_name}/predict-batch', status_code=202)
async def predict_batch(project_name: str, request: Request, files: list[UploadFile] = File(...),
                        threshold: float | None = Form(None), execution: str | None = Form(None)):
    from batch_upload import submit_batch
    owner_id = _require_request_user_id(request)
    try:
        record = _run_record_for_predict(project_name, request)
        if not record:
            raise PublicError('COMPUTE_DISABLED', 'Compute workers are not enabled.', status=503)
        check_rate_limit(owner_id)
        try:
            selection = json.loads(execution) if execution else {'mode': 'auto'}
            if not isinstance(selection, dict):
                raise ValueError('Invalid execution selection')
        except (TypeError, ValueError) as exc:
            raise PublicError('INVALID_EXECUTION', 'Choose Auto GPU, a GPU, or CPU.') from exc
        row = await submit_batch(owner_id, record, files, selection, threshold, request.headers.get('idempotency-key', ''))
        return JSONResponse(json.loads(json.dumps(compute.public_job(row), default=str)), status_code=202)
    except RateLimitExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except PublicError:
        raise
    except (ValueError, zipfile.BadZipFile) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/runs/{project_name}/files")
def download_run_file_query(project_name: str, request: Request, path: str):
    return download_run_file(project_name, path, request)


@app.get("/api/runs/{project_name}/files/{file_path:path}")
def download_run_file(project_name: str, file_path: str, request: Request):
    try:
        validate_slug(project_name, "project name")
        owner_id = _require_request_user_id(request)
        _assert_run_visible(project_name, request)
        project_dir = _resolve_owned_run_dir(project_name, owner_id)
        target = contained_path(project_dir, file_path)
    except ValueError:
        raise HTTPException(status_code=404, detail="File not found")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(target, filename=target.name)


@app.get("/api/admin/users/{user_id}/resource-impact")
def admin_user_resource_impact(user_id: str, request: Request):
    _require_admin(request)
    return resource_repository.user_impact(user_id)


def _assert_legacy_user_cleanup_supported(user_id: str):
    with resource_repository._connect() as c:
        for table in ('annotation_projects', 'annotation_operations'):
            if c.execute('select to_regclass(%s) as name', (table,)).fetchone()['name'] and c.execute(
                f'select 1 from {table} where owner_user_id=%s limit 1', (user_id,)
            ).fetchone():
                raise HTTPException(status_code=409, detail='This account has data from the previous Annotation system. Preserve or remove that data separately before changing its resources.')


@app.post("/api/admin/users/{user_id}/transfer-resources")
def admin_transfer_user_resources(user_id: str, payload: TransferResourcesRequest, request: Request):
    _require_admin(request)
    _assert_legacy_user_cleanup_supported(user_id)
    _assert_legacy_user_cleanup_supported(payload.targetUserId)
    impact = resource_repository.user_impact(user_id)
    if impact["activeJobs"]:
        raise HTTPException(status_code=409, detail="Stop active training jobs before transferring ownership")
    try:
        return {"status": "success", **resource_repository.transfer_user_resources(user_id, payload.targetUserId)}
    except PublicError:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.delete("/api/admin/users/{user_id}/resources")
def admin_delete_user_resources(user_id: str, request: Request):
    _require_admin(request)
    _assert_legacy_user_cleanup_supported(user_id)
    try:
        datasets, runs = resource_repository.delete_user_resource_records(user_id)
    except ValueError as exc:
        if isinstance(exc, PublicError):
            raise
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    errors: list[str] = []
    for run in runs:
        job_id = run.get("rq_job_id")
        if job_id and run.get("status") in {"queued", "running", "started", "stopping"}:
            try:
                training_service.stop_training_container(str(job_id))
            except Exception as exc:
                errors.append(f"Could not stop {run.get('run_slug')}: {exc}")
    if errors:
        raise HTTPException(status_code=409, detail=" ".join(errors))
    deadline = time.monotonic() + 15
    for run in runs:
        job_id = run.get("rq_job_id")
        if not job_id:
            continue
        while time.monotonic() < deadline:
            if training_service.get_container_status(str(job_id)) in TERMINAL_STATUSES | {"not_found"}:
                break
            time.sleep(0.25)
        else:
            errors.append(f"Training run {run.get('run_slug')} is still stopping; retry cleanup shortly")
    if errors:
        raise HTTPException(status_code=409, detail=" ".join(errors))
    from label_studio_client import BridgeError
    from label_studio_jobs import delete_account_data
    try:
        delete_account_data(user_id)
    except BridgeError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    compute_job_ids = resource_repository.list_user_compute_job_ids(user_id)
    for run in runs:
        if not run.get("storage_path"):
            continue
        try:
            shutil.rmtree(contained_path(RUNS_DIR, Path(str(run["storage_path"]))))
        except FileNotFoundError:
            pass
        except Exception as exc:
            errors.append(f"Could not delete run {run.get('run_slug')}: {exc}")
    for dataset in datasets:
        try:
            shutil.rmtree(contained_path(DATASET_DIR, Path(str(dataset["storage_path"]))))
        except FileNotFoundError:
            pass
        except Exception as exc:
            errors.append(f"Could not delete dataset {dataset.get('slug')}: {exc}")
    for compute_job_id in compute_job_ids:
        try:
            shutil.rmtree(contained_path(RUNS_DIR, ".compute", str(uuid.UUID(str(compute_job_id)))))
        except FileNotFoundError:
            pass
        except Exception as exc:
            errors.append(f"Could not delete compute job {compute_job_id}: {exc}")
    if errors:
        raise HTTPException(status_code=500, detail=" ".join(errors))
    resource_repository.finalize_user_resource_delete(user_id)
    return {"status": "success", "datasets": len(datasets), "runs": len(runs)}


MIN_COMPARE_RUNS = 2
MAX_COMPARE_RUNS = 4


@app.get("/api/datasets/{dataset_slug}/runs/compare")
def compare_dataset_runs(dataset_slug: str, run_ids: str, request: Request):
    """Overlay metric series for 2-4 runs trained on the same dataset.

    Runs are addressed by training_tasks id. Ownership is enforced by scoping
    every lookup to the caller, so a run belonging to someone else is reported
    as not found rather than acknowledged.
    """
    owner_id = _require_request_user_id(request)
    try:
        validate_slug(dataset_slug, "dataset name")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    requested = [value.strip() for value in run_ids.split(",") if value.strip()]
    # Preserve the caller's order while dropping duplicates.
    unique_ids = list(dict.fromkeys(requested))
    if len(unique_ids) < MIN_COMPARE_RUNS or len(unique_ids) > MAX_COMPARE_RUNS:
        raise HTTPException(
            status_code=400,
            detail=f"Select between {MIN_COMPARE_RUNS} and {MAX_COMPARE_RUNS} runs to compare.",
        )
    if not resource_repository.enabled:
        raise HTTPException(status_code=503, detail="Run comparison requires the resource database.")

    runs: list[dict[str, Any]] = []
    for run_id in unique_ids:
        # training_tasks.id is a uuid column, so a malformed id would otherwise
        # surface as a database error rather than a client error.
        try:
            uuid.UUID(run_id)
        except (ValueError, AttributeError, TypeError):
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' was not found.")
        row = resource_repository.get_task(owner_id, run_id)
        if not row:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' was not found.")
        if not row.get("run_slug"):
            raise HTTPException(status_code=400, detail="A selected task has not been trained yet.")
        if str(row.get("dataset_slug") or "") != dataset_slug:
            raise HTTPException(
                status_code=400,
                detail="All selected runs must come from the same dataset.",
            )

        run_slug = str(row["run_slug"])
        try:
            run_dir = _resolve_owned_run_dir(run_slug, owner_id, row)
            metric_rows = training_service.get_training_metrics(run_slug, owner_id=owner_id, storage_path=run_dir)
            config = _read_json_file(contained_path(run_dir, "job_config.json"))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        runs.append(build_run_comparison(task_row=row, metric_rows=metric_rows, config=config))

    return {
        "status": "success",
        "datasetSlug": dataset_slug,
        "runs": runs,
        "insights": [],
        **summarise_comparison(runs),
    }


@app.get("/api/datasets/{dataset_name}/metadata")
def dataset_metadata(dataset_name: str, request: Request):
    owner_id = _require_request_user_id(request)
    try:
        validate_slug(dataset_name, "dataset name")
        record = resource_repository.get_dataset(owner_id, dataset_name) if resource_repository.enabled else None
        target_dir = registered_storage_path(DATASET_DIR, record["storage_path"]) if record else owner_dataset_path(DATASET_DIR, owner_id, dataset_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not target_dir.exists():
        raise HTTPException(status_code=404, detail="Dataset not found")
    if resource_repository.enabled:
        if not resource_repository.get_dataset(owner_id, dataset_name):
            raise HTTPException(status_code=404, detail="Dataset not found")
    else:
        _assert_owned_resource_visible(_dataset_owner(target_dir), request)
    metadata = inspect_dataset(target_dir)
    metadata["export_cache"] = export_cache_metadata(target_dir)
    metadata["yaml_path"] = str(find_dataset_yaml(target_dir) or "")
    metadata.update(_dataset_profile(metadata))
    return metadata


@app.get("/api/datasets/{dataset_name}/compatibility")
def dataset_compatibility(dataset_name: str, request: Request):
    owner_id = _require_request_user_id(request)
    try:
        validate_slug(dataset_name, "dataset name")
        record = resource_repository.get_dataset(owner_id, dataset_name) if resource_repository.enabled else None
        target_dir = registered_storage_path(DATASET_DIR, record["storage_path"]) if record else owner_dataset_path(DATASET_DIR, owner_id, dataset_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not target_dir.exists():
        raise HTTPException(status_code=404, detail="Dataset not found")
    if resource_repository.enabled:
        if not resource_repository.get_dataset(owner_id, dataset_name):
            raise HTTPException(status_code=404, detail="Dataset not found")
    else:
        _assert_owned_resource_visible(_dataset_owner(target_dir), request)
    metadata = inspect_dataset(target_dir)
    metadata["export_cache"] = export_cache_metadata(target_dir)
    return {"dataset_name": dataset_name, **_dataset_profile(metadata)}
