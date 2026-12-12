from __future__ import annotations

import json
import uuid
import logging
import os
import shutil
import tempfile
import hmac
import anyio
import fcntl
import stat
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Body, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, StrictInt

from label_studio_client import BridgeError, bridge, public_url
import label_studio_jobs as jobs
from resource_repository import resource_repository as registry
from security_utils import MAX_UPLOAD_BYTES, contained_path
from settings import DATASET_DIR
from api_errors import PublicError, error_info
from storage_service import RequestLease, check_storage_error, enabled, owner_key, prepare, ledger


class Route(APIRoute):
    def get_route_handler(self):
        original = super().get_route_handler()
        async def handle(request):
            try:
                return await original(request)
            except PublicError as exc:
                return JSONResponse({'detail': str(exc), **error_info(exc), 'requestId': request.state.request_id}, status_code=exc.status)
            except BridgeError as exc:
                return JSONResponse({'detail': str(exc), **error_info(exc), 'requestId': request.state.request_id}, status_code=exc.status)
            except FileNotFoundError as exc:
                return JSONResponse({'detail': str(exc), **error_info(exc), 'requestId': request.state.request_id}, status_code=404)
            except FileExistsError as exc:
                return JSONResponse({'detail': str(exc), **error_info(exc), 'requestId': request.state.request_id}, status_code=409)
            except ValueError as exc:
                return JSONResponse({'detail': str(exc), **error_info(exc), 'requestId': request.state.request_id}, status_code=400)
        return handle


router = APIRouter(prefix='/api/label-studio', route_class=Route)
internal_router = APIRouter(prefix='/internal/label-studio', route_class=Route)


class LabelStorageInput(BaseModel):
    requiredBytes: StrictInt = Field(default=1, ge=1, le=5 * 1024**3)
    project: StrictInt | None = Field(default=None, ge=1)
    externalId: uuid.UUID | None = None
    name: str = Field(default='', max_length=1000)
    kind: Literal['image_classification', 'object_detection', 'semantic_segmentation', 'instance_segmentation'] = 'object_detection'


@internal_router.post('/storage/{request_id}/{action}')
def label_storage(request_id: uuid.UUID, action: Literal['reserve', 'release'], payload: LabelStorageInput, request: Request):
    user = bridge_owner(request)
    if not enabled():
        raise PublicError('STORAGE_UNAVAILABLE', 'Storage enforcement is not enabled.', status=503)
    # Label Studio holds this lock until every upload/output handle is closed.
    lease_path = Path(os.environ.get('STORAGE_LEASE_DIR', '/storage-leases')) / f'label-{request_id.hex}'
    try:
        fd = os.open(lease_path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    except OSError as exc:
        raise PublicError('STORAGE_UNAVAILABLE', 'A live upload lease is required.', status=503) from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise PublicError('STORAGE_UNAVAILABLE', 'Invalid upload lease.', status=503)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise PublicError('STORAGE_UNAVAILABLE', 'The upload process is no longer running.', status=503)
        key = f'http:label:{request_id.hex}'
        if action == 'release':
            from storage_service import release
            release(user['id'], key)
            return {'released': True}
        if payload.project is None or payload.externalId is None:
            raise HTTPException(400, 'An owned Label Studio project is required.')
        with registry._connect() as c:
            c.execute('''insert into label_studio_projects(id,owner_user_id,ls_project_id,name,kind)
                values(%s,%s,%s,%s,%s) on conflict do nothing''',
                (payload.externalId, user['id'], payload.project, payload.name, payload.kind))
            owned = c.execute('''select 1 from label_studio_projects where id=%s and owner_user_id=%s
                and ls_project_id=%s and deleted_at is null''', (payload.externalId, user['id'], payload.project)).fetchone()
            if not owned:
                raise HTTPException(404, 'Project not found.')
        ledger.reserve(user['id'], key, 'label_upload', payload.requiredBytes)
        relative = Path('.uploads') / owner_key(user['id']) / request_id.hex
        prepare(user['id'], key, 'label-studio', relative.parent)
        prepare(user['id'], key, 'label-studio', relative)
        prepare(user['id'], key, 'label-studio', f'media/upload/{payload.project}')
        return {'directory': relative.as_posix()}
    finally:
        os.close(fd)


def sync_project(subject, remote_id):
    item = bridge(subject, 'project', {'project': remote_id})
    with registry._connect() as c:
        c.execute('insert into label_studio_projects(id,owner_user_id,ls_project_id,name,kind) values(%s,%s,%s,%s,%s) on conflict(id) do update set name=excluded.name,kind=excluded.kind',
                  (uuid.UUID(item['external_id']), subject, item['id'], item['name'], item['kind']))
    return uuid.UUID(item['external_id'])


def bridge_owner(request):
    secret = os.environ.get('LABEL_STUDIO_BRIDGE_SECRET', '')
    if not secret or not hmac.compare_digest(request.headers.get('authorization', ''), 'Bearer ' + secret):
        raise HTTPException(401, 'Unauthorized bridge request.')
    return owner(request)


@internal_router.post('/projects/{remote_id}/imports', status_code=202)
async def studio_upload(remote_id: int, request: Request):
    user = await run_in_threadpool(bridge_owner, request)
    item = json.loads(request.headers.get('x-label-project', '{}'))
    if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in ('external_id', 'name', 'kind')):
        raise HTTPException(400, 'Invalid project metadata.')
    project_id = uuid.UUID(item['external_id'])
    if item.get('id') != remote_id:
        raise HTTPException(400, 'Project mismatch.')
    def register():
        with registry._connect() as c:
            c.execute('insert into label_studio_projects(id,owner_user_id,ls_project_id,name,kind) values(%s,%s,%s,%s,%s) on conflict do nothing', (project_id, user['id'], remote_id, item['name'], item['kind']))
    await run_in_threadpool(register)
    return await upload(project_id, request)


@internal_router.get('/projects/{remote_id}/operations')
def studio_operations(remote_id: int, request: Request):
    user = bridge_owner(request)
    with registry._connect() as c:
        project = c.execute('select id from label_studio_projects where ls_project_id=%s and owner_user_id=%s and deleted_at is null', (remote_id, user['id'])).fetchone()
        if not project:
            return {'operations': []}
        project_id = project['id']
        rows = c.execute('select * from label_studio_operations where project_id=%s and owner_user_id=%s order by created_at desc limit 5', (project_id, user['id'])).fetchall()
    return {'operations': [jobs.public_operation(r) for r in rows]}


class ProjectDeletedInput(BaseModel):
    owner_user_id: str | None = None
    ls_project_id: StrictInt | None = None
    external_id: uuid.UUID | None = None
    permanent: bool = True


@internal_router.post('/projects/{remote_id}/deleted')
def studio_project_deleted(remote_id: int, request: Request, body: ProjectDeletedInput | None = Body(default=None)):
    user = bridge_owner(request)
    raw_header = request.headers.get('x-label-project')
    if raw_header:
        try:
            header_item = json.loads(raw_header)
        except ValueError as exc:
            raise HTTPException(400, 'Invalid project metadata.') from exc
        if not isinstance(header_item, dict):
            raise HTTPException(400, 'Invalid project metadata.')
        if header_item.get('id') is not None and header_item.get('id') != remote_id:
            raise HTTPException(400, 'Project mismatch.')
    if body and body.owner_user_id is not None and body.owner_user_id != user['id']:
        raise HTTPException(403, 'Project owner mismatch.')
    if body and body.ls_project_id is not None and body.ls_project_id != remote_id:
        raise HTTPException(400, 'Project mismatch.')

    ops = []
    with registry._connect() as c:
        c.execute('select pg_advisory_xact_lock(%s)', (registry._lock_key('user-resources:' + user['id']),))
        projects = c.execute(
            'select id from label_studio_projects where owner_user_id=%s and ls_project_id=%s for update',
            (user['id'], remote_id),
        ).fetchall()
        if not projects and body and body.external_id:
            projects = c.execute(
                'select id from label_studio_projects where owner_user_id=%s and id=%s for update',
                (user['id'], body.external_id),
            ).fetchall()
        if projects:
            project_ids = [row['id'] for row in projects]
            if c.execute(
                "select 1 from label_studio_operations where owner_user_id=%s and project_id=any(%s) and status in ('queued','running') limit 1",
                (user['id'], project_ids),
            ).fetchone():
                raise HTTPException(409, 'Cancel or finish active Label Studio operations before deleting this project.')
            c.execute(
                'update label_studio_projects set deleted_at=coalesce(deleted_at,now()) where owner_user_id=%s and id=any(%s)',
                (user['id'], project_ids),
            )
            ops = c.execute(
                "select id,preview_only,upload_path,result from label_studio_operations where owner_user_id=%s and project_id=any(%s) and status not in ('queued','running')",
                (user['id'], project_ids),
            ).fetchall()
            c.execute(
                "update label_studio_operations set snapshot_id=null,upload_path=null where owner_user_id=%s and project_id=any(%s) and status not in ('queued','running')",
                (user['id'], project_ids),
            )

    uploads_root = contained_path(DATASET_DIR, '.label-studio-uploads')
    previews_root = contained_path(DATASET_DIR, '.label-studio-previews')
    for op in ops:
        if op.get('upload_path'):
            try:
                contained_path(uploads_root, Path(op['upload_path'])).unlink(missing_ok=True)
            except (OSError, ValueError):
                logging.getLogger(__name__).warning('Failed cleaning Label Studio upload %s', op['upload_path'], exc_info=True)
        op_id = str(op['id'])
        work_path = contained_path(jobs.WORK_DIR, op_id)
        if work_path.exists():
            shutil.rmtree(work_path, ignore_errors=True)
        result = op.get('result') if isinstance(op.get('result'), dict) else {}
        if op.get('preview_only') and not result.get('accepted'):
            preview_path = contained_path(previews_root, op_id)
            if preview_path.exists():
                shutil.rmtree(preview_path, ignore_errors=True)

    if enabled():
        ledger.trim_idle(user['id'])
        jobs.request_storage_reconcile(user['id'])

    return {'deleted': True, 'cleanedOperations': len(ops)}


@internal_router.post('/projects/{remote_id}/operations/{operation_id}/{action}')
def studio_operation_action(remote_id: int, operation_id: uuid.UUID, action: Literal['retry', 'cancel'], request: Request):
    user = bridge_owner(request)
    with registry._connect() as c:
        row = c.execute('select o.id from label_studio_operations o join label_studio_projects p on p.id=o.project_id where o.id=%s and o.owner_user_id=%s and p.ls_project_id=%s and p.deleted_at is null', (operation_id, user['id'], remote_id)).fetchone()
    if not row:
        raise FileNotFoundError('Operation not found.')
    return {'operation': getattr(jobs, action)(user['id'], operation_id)}


class TransferInput(BaseModel):
    transfer: uuid.UUID


@router.post('/transfers/{remote_id}', status_code=202)
def prepare_transfer(remote_id: int, payload: TransferInput, request: Request):
    user = owner(request)
    project_id = sync_project(user['id'], remote_id)
    return {'operation': jobs.create(user['id'], project_id, 'publish', preview_only=True, operation_id=payload.transfer)}


@router.post('/operations/{operation_id}/accept')
def accept_transfer(operation_id: uuid.UUID, request: Request):
    return jobs.accept_preview(owner(request)['id'], operation_id)


@router.post('/operations/{operation_id}/discard')
def discard_transfer(operation_id: uuid.UUID, request: Request):
    return jobs.accept_preview(owner(request)['id'], operation_id, discard=True)


def owner(request):
    subject = request.headers.get('x-user-id')
    if not subject:
        raise HTTPException(401, 'Authentication required.')
    with registry._connect() as c:
        user = c.execute('select id,email,"emailVerified",banned from "user" where id=%s', (subject,)).fetchone()
    if not user or not user['emailVerified'] or user.get('banned'):
        raise HTTPException(403, 'An active verified AILAB account is required.')
    return user


def project_for(subject, project_id):
    with registry._connect() as c:
        row = c.execute('select * from label_studio_projects where owner_user_id=%s and id=%s and deleted_at is null', (subject, project_id)).fetchone()
    if not row:
        raise FileNotFoundError('Project not found.')
    return dict(row)


@router.get('/account')
def account(request: Request):
    user = owner(request)
    with registry._connect() as c:
        row = c.execute('select * from label_studio_accounts where owner_user_id=%s', (user['id'],)).fetchone()
    if not row:
        return {'connected': False, 'activated': False}
    return {'connected': True, **bridge(user['id'], 'account', {'email': user['email']}), 'url': public_url() + '/projects/'}


@router.post('/account')
def create_account(request: Request):
    user = owner(request)
    result = bridge(user['id'], 'activate-link', {'email': user['email']})
    with registry._connect() as c:
        c.execute('insert into label_studio_accounts(owner_user_id,ls_user_id) values(%s,%s) on conflict(owner_user_id) do nothing', (user['id'], result['user_id']))
    return {'connected': True, **result}


async def upload(project_id: uuid.UUID, request: Request):
    user = await run_in_threadpool(owner, request)
    await run_in_threadpool(project_for, user['id'], project_id)
    if request.headers.get('content-type', '').split(';')[0] not in {'application/zip', 'application/octet-stream'}:
        raise HTTPException(415, 'Send the ZIP as the request body.')
    length = request.headers.get('content-length', '')
    if length and (not length.isascii() or not length.isdigit() or len(length) > 12):
        raise HTTPException(400, 'Invalid upload length.')
    if length and int(length) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, 'ZIP upload exceeds 2 GB.')
    root = contained_path(DATASET_DIR, '.label-studio-uploads')
    lease, path = None, None
    try:
        if enabled():
            with anyio.CancelScope(shield=True):
                lease = await run_in_threadpool(RequestLease(user['id'], (int(length) if length else MAX_UPLOAD_BYTES) + 1024**2).open)
            root = root / owner_key(user['id'])
            await run_in_threadpool(prepare, user['id'], lease.key, 'dataset', root.relative_to(DATASET_DIR))
        root.mkdir(parents=True, exist_ok=True)
        jobs.enough_disk(root, 0)
        descriptor, filename = tempfile.mkstemp(prefix='.upload-', suffix='.zip', dir=root)
        path = Path(filename)
        total = 0
        with os.fdopen(descriptor, 'wb') as output:
            async for chunk in request.stream():
                total += len(chunk)
                if total > (int(length) if length else MAX_UPLOAD_BYTES):
                    raise HTTPException(413, 'ZIP upload exceeds 2 GB.')
                jobs.enough_disk(root, len(chunk))
                await run_in_threadpool(output.write, chunk)
        if not total:
            raise ValueError('The ZIP is empty.')
        return {'operation': await run_in_threadpool(jobs.create, user['id'], project_id, 'import', path)}
    except BaseException as exc:
        if path:
            path.unlink(missing_ok=True)
        check_storage_error(exc)
        raise
    finally:
        if lease:
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(lease.close)


@router.get('/operations/{operation_id}')
def get_operation(operation_id: uuid.UUID, request: Request):
    return {'operation': jobs.operation(owner(request)['id'], operation_id)}


@router.post('/operations/{operation_id}/retry', status_code=202)
def retry(operation_id: uuid.UUID, request: Request):
    return {'operation': jobs.retry(owner(request)['id'], operation_id)}


@router.post('/operations/{operation_id}/cancel')
def cancel(operation_id: uuid.UUID, request: Request):
    return {'operation': jobs.cancel(owner(request)['id'], operation_id)}
