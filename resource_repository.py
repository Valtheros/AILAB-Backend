from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Iterator

from settings import DATABASE_URL, DATASET_DIR, RUNS_DIR
from dataset_storage import owner_dataset_path, owner_run_path, registered_storage_path

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:  # Local unit tests may run without production dependencies.
    psycopg = None
    dict_row = None


ACTIVE_RUN_STATUSES = ("queued", "running", "started", "stopping", "recovery_pending")
TERMINAL_TASK_STATUSES = ("completed", "exited", "failed", "stopped", "cancelled")


class ResourceRepository:
    def __init__(self, database_url: str = DATABASE_URL):
        self.database_url = database_url

    @property
    def enabled(self) -> bool:
        return bool(self.database_url and psycopg is not None)

    def _connect(self):
        if not self.enabled:
            raise RuntimeError("DATABASE_URL and psycopg are required for the resource registry")
        return psycopg.connect(self.database_url, row_factory=dict_row, connect_timeout=3)

    @contextmanager
    def session(self) -> Iterator[Any | None]:
        if not self.enabled:
            yield None
            return
        with self._connect() as connection:
            yield connection

    @staticmethod
    def _lock_key(value: str) -> int:
        return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big", signed=True)

    @contextmanager
    def dataset_guard(self, owner_id: str, slug: str) -> Iterator[Any | None]:
        if not self.enabled:
            yield None
            return
        with self._connect() as connection:
            with connection.transaction():
                connection.execute("select pg_advisory_xact_lock(%s)", (self._lock_key(f"user-resources:{owner_id}"),))
                connection.execute("select pg_advisory_xact_lock(%s)", (self._lock_key(f"dataset:{owner_id}:{slug}"),))
                yield connection

    def get_dataset(self, owner_id: str, slug: str, connection=None) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        owned = connection is None
        connection = connection or self._connect()
        try:
            row = connection.execute(
                "select * from datasets where owner_user_id = %s and slug = %s and status = 'active' limit 1",
                (owner_id, slug),
            ).fetchone()
            return dict(row) if row else None
        finally:
            if owned:
                connection.close()

    def list_datasets(self, owner_id: str) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                """select d.*, c.name as collection_name,
                          case when i.active_generation is not null and i.skipped = 0 then i.stats end as index_stats from datasets d
                   left join dataset_collections c on c.id = d.collection_id and c.owner_user_id=d.owner_user_id
                   left join dataset_indexes i on i.dataset_version_id=d.id and i.owner_user_id=d.owner_user_id
                   where d.owner_user_id = %s and d.status = 'active' order by d.created_at desc""",
                (owner_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def reserve_dataset_version(self, owner_id: str, name: str, collection_id: Any | None, connection) -> dict[str, Any]:
        if collection_id:
            collection = connection.execute(
                'select * from dataset_collections where id=%s and owner_user_id=%s for update',
                (collection_id, owner_id),
            ).fetchone()
            if not collection:
                raise FileNotFoundError('Dataset collection was not found.')
        else:
            collection = connection.execute(
                'insert into dataset_collections(owner_user_id,name) values(%s,%s) returning *',
                (owner_id, name),
            ).fetchone()
        if collection.get('label_studio_project_id'):
            version = connection.execute(
                '''update label_studio_projects set reserved_version=greatest(reserved_version,%s)+1
                   where id=%s and owner_user_id=%s returning reserved_version''',
                (collection['reserved_version'], collection['label_studio_project_id'], owner_id),
            ).fetchone()
            if not version:
                raise FileNotFoundError('Label Studio project was not found.')
            return dict(connection.execute(
                'update dataset_collections set reserved_version=%s where id=%s returning *',
                (version['reserved_version'], collection['id']),
            ).fetchone())
        return dict(connection.execute(
            'update dataset_collections set reserved_version=reserved_version+1 where id=%s returning *',
            (collection['id'],),
        ).fetchone())

    def attach_label_studio_version(self, owner_id: str, project_id: Any, name: str, version: int,
                                    dataset_id: Any, path: Path, content_sha256: str, connection) -> dict[str, Any]:
        project = connection.execute(
            'select reserved_version from label_studio_projects where id=%s and owner_user_id=%s',
            (project_id, owner_id),
        ).fetchone()
        if not project:
            raise FileNotFoundError('Label Studio project was not found.')
        collection = connection.execute(
            '''insert into dataset_collections(owner_user_id,name,label_studio_project_id,reserved_version)
               values(%s,%s,%s,%s) on conflict(label_studio_project_id) where label_studio_project_id is not null
               do update set reserved_version=greatest(dataset_collections.reserved_version,excluded.reserved_version)
               where dataset_collections.owner_user_id=excluded.owner_user_id returning *''',
            (owner_id, name, project_id, max(version, project['reserved_version'])),
        ).fetchone()
        if not collection:
            raise FileNotFoundError('Dataset collection was not found.')
        row = connection.execute(
            '''update datasets set collection_id=%s,version=%s,content_sha256=%s,source_manifest_path=%s
               where id=%s and owner_user_id=%s and (collection_id is null or (collection_id=%s and version=%s))
               returning *''',
             (collection['id'], version, content_sha256, str(path / '.ailab_source_manifest.json') if content_sha256 else None,
             dataset_id, owner_id, collection['id'], version),
        ).fetchone()
        if not row:
            raise ValueError('Dataset version is already associated with another collection.')
        return dict(row)

    def insert_dataset_version(self, owner_id: str, owner_email: str | None, slug: str, path: Path,
                               metadata: dict[str, Any], collection: dict[str, Any], content_sha256: str,
                               connection) -> dict[str, Any]:
        row = connection.execute(
            '''insert into datasets(name,slug,storage_path,formats,tasks,classes,created_by,owner_user_id,
                 status,metadata,collection_id,version,content_sha256,source_manifest_path)
               values(%s,%s,%s,%s::jsonb,%s::jsonb,%s::jsonb,%s,%s,'active',%s::jsonb,%s,%s,%s,%s)
               returning *''',
            (slug, slug, str(path), json.dumps(metadata.get('formats', [])), json.dumps(metadata.get('tasks', [])),
             json.dumps(metadata.get('classes', [])), owner_email or owner_id, owner_id, json.dumps(metadata),
             collection['id'], collection['reserved_version'], content_sha256, str(path / '.ailab_source_manifest.json')),
        ).fetchone()
        return dict(row)

    def active_runs_for_dataset(self, dataset_id: Any, connection=None) -> list[dict[str, Any]]:
        if not self.enabled or dataset_id is None:
            return []
        owned = connection is None
        connection = connection or self._connect()
        try:
            rows = connection.execute(
                """select id,run_slug,rq_job_id,status from training_tasks where dataset_id=%s and status=any(%s)
                   union all
                   select t.id,t.run_slug,j.rq_job_id,j.status from compute_jobs j
                   join training_tasks t on t.id=j.run_id where j.dataset_version_id=%s and j.status=any(%s)
                   union all
                   select t.id,t.run_slug,null as rq_job_id,e.status from evaluations e
                   join training_tasks t on t.id=e.run_id where e.dataset_version_id=%s and e.status='awaiting_queue'
                   union all
                   select i.dataset_version_id as id,'dataset-index' as run_slug,i.rq_job_id,i.status from dataset_indexes i
                   where i.dataset_version_id=%s and i.status in ('queued','running')""",
                (dataset_id, list(ACTIVE_RUN_STATUSES), dataset_id,
                 ['queued', 'dispatching', 'running', 'stopping', 'recovery_pending'], dataset_id, dataset_id),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            if owned:
                connection.close()

    def dataset_usage(self, owner_id: str, dataset_id: Any, slug: str) -> dict[str, Any]:
        with self._connect() as connection:
            rows = connection.execute(
                '''select status,count(*) as count from training_tasks where owner_user_id=%s
                   and (dataset_id=%s or (dataset_id is null and dataset_slug=%s)) group by status''',
                (owner_id, dataset_id, slug),
            ).fetchall()
        return {'runCount': sum(row['count'] for row in rows),
                'activeCount': len(self.active_runs_for_dataset(dataset_id))}

    def upsert_dataset(self, owner_id: str, owner_email: str | None, slug: str, path: Path, metadata: dict[str, Any], connection=None) -> dict[str, Any]:
        if not self.enabled:
            return {"id": slug, "slug": slug, "owner_user_id": owner_id, "storage_path": str(path)}
        owned = connection is None
        connection = connection or self._connect()
        try:
            row = connection.execute(
                """
                insert into datasets (name, slug, storage_path, formats, tasks, classes, created_by, owner_user_id, status, metadata)
                values (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, 'active', %s::jsonb)
                on conflict (owner_user_id, slug) where owner_user_id is not null do update set
                  name = excluded.name, storage_path = excluded.storage_path, formats = excluded.formats,
                  tasks = excluded.tasks, classes = excluded.classes, status = 'active', metadata = excluded.metadata,
                  updated_at = now()
                returning *
                """,
                (slug, slug, str(path), json.dumps(metadata.get("formats", [])), json.dumps(metadata.get("tasks", [])),
                 json.dumps(metadata.get("classes", [])), owner_email or owner_id, owner_id, json.dumps(metadata)),
            ).fetchone()
            if owned:
                connection.commit()
            return dict(row)
        finally:
            if owned:
                connection.close()

    def update_dataset_metadata(self, dataset_id: Any, metadata: dict[str, Any]) -> None:
        if not self.enabled:
            return
        with self._connect() as connection:
            connection.execute(
                """
                update datasets set formats = %s::jsonb, tasks = %s::jsonb, classes = %s::jsonb,
                  metadata = %s::jsonb, updated_at = now() where id = %s
                """,
                (
                    json.dumps(metadata.get("formats", [])),
                    json.dumps(metadata.get("tasks", [])),
                    json.dumps(metadata.get("classes", [])),
                    json.dumps(metadata),
                    dataset_id,
                ),
            )

    def mark_dataset_deleted(self, dataset_id: Any, connection=None) -> None:
        if not self.enabled:
            return
        owned = connection is None
        connection = connection or self._connect()
        try:
            connection.execute("update datasets set status = 'deleted', updated_at = now() where id = %s", (dataset_id,))
            if owned:
                connection.commit()
        finally:
            if owned:
                connection.close()

    def create_run(self, *, owner_id: str, owner_email: str | None, dataset: dict[str, Any], project_name: str,
                   task_type: str, model_type: str, model_name: str, params: dict[str, Any], storage_path: Path,
                   job_id: str | None = None, connection=None) -> dict[str, Any]:
        if not self.enabled:
            return {"id": project_name, "run_slug": project_name}
        owned = connection is None
        connection = connection or self._connect()
        try:
            row = connection.execute(
                """
                insert into training_tasks
                  (dataset_id, dataset_slug, dataset_content_sha256, dataset_provenance, rq_job_id, run_slug, display_name, task_type, model_type, model_name, params, status,
                   storage_path, created_by, owner_user_id)
                values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, 'queued', %s, %s, %s)
                returning *
                """,
                (dataset.get("id"), dataset.get("slug"), dataset.get("content_sha256"),
                 'unverified', job_id, project_name, project_name, task_type, model_type, model_name,
                 json.dumps(params), str(storage_path), owner_email or owner_id, owner_id),
            ).fetchone()
            if owned:
                connection.commit()
            return dict(row)
        finally:
            if owned:
                connection.close()

    def create_task(self, owner_id: str, owner_email: str | None, display_name: str = "cv_run") -> dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("Resource database is unavailable")
        params = {
            "epochs": 50,
            "batch_size": 16,
            "device": "cpu",
            "workers": 4,
            "amp": True,
            "seed": 0,
        }
        with self._connect() as connection:
            row = connection.execute(
                """
                insert into training_tasks
                  (display_name, task_type, model_type, model_name, params, status, created_by, owner_user_id)
                values (%s, 'object_detection', 'yolo', 'yolo11n', %s::jsonb, 'draft', %s, %s)
                returning *
                """,
                (display_name, json.dumps(params), owner_email or owner_id, owner_id),
            ).fetchone()
            return dict(row)

    @staticmethod
    def _hydrate_task_row(row: Any) -> dict[str, Any]:
        item = dict(row)
        cj_id = item.pop("cj_id", None)
        cj_fields = {
            "kind": item.pop("cj_kind", None),
            "status": item.pop("cj_status", None),
            "mode": item.pop("cj_mode", None),
            "requested_gpu_uuid": item.pop("cj_requested_gpu_uuid", None),
            "assigned_gpu_uuid": item.pop("cj_assigned_gpu_uuid", None),
            "gpu_name": item.pop("cj_gpu_name", None),
            "queue_reason": item.pop("cj_queue_reason", None),
            "error_code": item.pop("cj_error_code", None),
            "error_message": item.pop("cj_error_message", None),
            "progress_current": item.pop("cj_progress_current", 0),
            "progress_total": item.pop("cj_progress_total", 0),
            "created_at": item.pop("cj_created_at", None),
            "started_at": item.pop("cj_started_at", None),
            "finished_at": item.pop("cj_finished_at", None),
        }
        input_name = item.pop("cj_input_name", None)
        input_bytes = item.pop("cj_input_bytes", None)
        if cj_id is not None:
            from compute_repository import public_job

            cj_fields["id"] = cj_id
            cj_fields["payload"] = {"input_name": input_name, "input_bytes": input_bytes}
            item["compute_job"] = public_job(cj_fields)
        else:
            item["compute_job"] = None
        return item

    _TASK_SELECT = """select t.*,d.version as dataset_version,d.status as dataset_status,c.name as dataset_collection_name,
        j.id as cj_id,j.kind as cj_kind,j.status as cj_status,j.mode as cj_mode,
        j.requested_gpu_uuid as cj_requested_gpu_uuid,j.assigned_gpu_uuid as cj_assigned_gpu_uuid,
        g.name as cj_gpu_name,j.queue_reason as cj_queue_reason,j.error_code as cj_error_code,
        j.error_message as cj_error_message,j.progress_current as cj_progress_current,
        j.progress_total as cj_progress_total,j.payload->>'input_name' as cj_input_name,
        j.payload->'input_bytes' as cj_input_bytes,j.created_at as cj_created_at,
        j.started_at as cj_started_at,j.finished_at as cj_finished_at
        from training_tasks t
        left join datasets d on d.id=t.dataset_id and d.owner_user_id=t.owner_user_id
        left join dataset_collections c on c.id=d.collection_id and c.owner_user_id=t.owner_user_id
        left join compute_jobs j on j.id=t.compute_job_id and j.owner_user_id=t.owner_user_id and not j.is_model_app
        left join gpu_devices g on g.uuid=j.assigned_gpu_uuid"""

    def list_tasks(self, owner_id: str, connection=None) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        with (self._connect() if connection is None else nullcontext(connection)) as active_connection:
            rows = active_connection.execute(
                f"{self._TASK_SELECT} where t.owner_user_id=%s order by t.updated_at desc",
                (owner_id,),
            ).fetchall()
            return [self._hydrate_task_row(row) for row in rows]

    def get_task(self, owner_id: str, task_id: Any, connection=None, *, for_update: bool = False) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        owned = connection is None
        connection = connection or self._connect()
        try:
            suffix = " for update of t" if for_update else ""
            row = connection.execute(
                f"{self._TASK_SELECT} where t.owner_user_id=%s and t.id=%s{suffix}",
                (owner_id, task_id),
            ).fetchone()
            return self._hydrate_task_row(row) if row else None
        finally:
            if owned:
                connection.close()

    def update_task_draft(self, owner_id: str, task_id: Any, values: dict[str, Any]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        with self._connect() as connection:
            row = connection.execute(
                """
                update training_tasks set
                  display_name = %s, task_type = %s, model_type = %s, model_name = %s,
                  dataset_slug = nullif(%s, ''),
                  dataset_id = (select id from datasets where owner_user_id=%s and slug=nullif(%s,'') and status='active'),
                  params = %s::jsonb, execution=%s::jsonb, updated_at = now()
                where owner_user_id = %s and id = %s and status = 'draft'
                returning *
                """,
                (
                    values["display_name"], values["task_type"], values["model_type"], values["model_name"],
                    values.get("dataset_slug", ""), owner_id, values.get("dataset_slug", ""),
                    json.dumps(values["params"]), json.dumps(values['params'].get('_execution')), owner_id, task_id,
                ),
            ).fetchone()
            return dict(row) if row else None

    def activate_task(self, *, owner_id: str, task_id: Any, dataset: dict[str, Any], run_slug: str,
                      task_type: str, model_type: str, model_name: str, params: dict[str, Any],
                      storage_path: Path, job_id: str, connection) -> dict[str, Any]:
        task = self.get_task(owner_id, task_id, connection, for_update=True)
        if not task:
            raise FileNotFoundError("Training task was not found")
        if task["status"] != "draft":
            raise FileExistsError("Training task has already been started")
        row = connection.execute(
            """
            update training_tasks set dataset_id = %s, dataset_slug = %s, dataset_content_sha256 = %s,
              dataset_provenance = %s, rq_job_id = %s,
              run_slug = %s, task_type = %s, model_type = %s, model_name = %s, params = %s::jsonb,
              status = 'queued', storage_path = %s, error_detail = null, updated_at = now()
            where id = %s returning *
            """,
            (dataset.get("id"), dataset.get("slug"), dataset.get("content_sha256"),
             'unverified', job_id, run_slug, task_type, model_type, model_name,
             json.dumps(params), str(storage_path), task_id),
        ).fetchone()
        return dict(row)

    def delete_task(self, owner_id: str, task_id: Any) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        with self._connect() as connection:
            row = connection.execute(
                "delete from training_tasks where owner_user_id = %s and id = %s and not (status = any(%s)) returning *",
                (owner_id, task_id, list(ACTIVE_RUN_STATUSES)),
            ).fetchone()
            return dict(row) if row else None

    def reset_task_after_enqueue_failure(self, task_id: Any, error_detail: str) -> None:
        if not self.enabled:
            return
        with self._connect() as connection:
            connection.execute(
                """
                update training_tasks set status = 'draft', rq_job_id = null, run_slug = null,
                  storage_path = null, error_detail = %s, updated_at = now()
                where id = %s
                """,
                (error_detail, task_id),
            )

    def set_run_job(self, run_id: Any, job_id: str, connection=None) -> None:
        if not self.enabled:
            return
        if connection is not None:
            connection.execute("update training_tasks set rq_job_id = %s, updated_at = now() where id = %s", (job_id, run_id))
            return
        with self._connect() as owned_connection:
            owned_connection.execute("update training_tasks set rq_job_id = %s, updated_at = now() where id = %s", (job_id, run_id))

    def get_run_owner_by_slug(self, run_slug: str, owner_id: str | None = None) -> str | None:
        if not self.enabled:
            return None
        with self._connect() as connection:
            if owner_id is not None:
                row = connection.execute(
                    "select owner_user_id from training_tasks where owner_user_id = %s and run_slug = %s limit 1",
                    (owner_id, run_slug),
                ).fetchone()
            else:
                row = connection.execute("select owner_user_id from training_tasks where run_slug = %s limit 1", (run_slug,)).fetchone()
            return str(row["owner_user_id"]) if row and row["owner_user_id"] else None

    def get_run_owner_by_job(self, job_id: str) -> str | None:
        if not self.enabled:
            return None
        with self._connect() as connection:
            row = connection.execute("select owner_user_id from training_tasks where rq_job_id = %s limit 1", (job_id,)).fetchone()
            return str(row["owner_user_id"]) if row and row["owner_user_id"] else None

    def list_runs(self, owner_id: str) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                "select * from training_tasks where owner_user_id = %s and status <> 'draft' and run_slug is not null order by created_at desc", (owner_id,)
            ).fetchall()
            return [dict(row) for row in rows]

    def list_queued_runs(self) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                "select id, rq_job_id, run_slug from training_tasks where status = 'queued'"
            ).fetchall()
            return [dict(row) for row in rows]

    def get_run(self, owner_id: str, run_slug: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        with self._connect() as connection:
            row = connection.execute(
                "select * from training_tasks where owner_user_id = %s and run_slug = %s limit 1", (owner_id, run_slug)
            ).fetchone()
            return dict(row) if row else None

    def delete_run_by_slug(self, owner_id: str, run_slug: str) -> None:
        if not self.enabled:
            return
        with self._connect() as connection:
            connection.execute("delete from training_tasks where owner_user_id = %s and run_slug = %s", (owner_id, run_slug))

    def delete_run_record(self, run_id: Any) -> None:
        if not self.enabled:
            return
        with self._connect() as connection:
            connection.execute("delete from training_tasks where id = %s", (run_id,))

    def update_run_status(self, job_id: str, status: str, error_detail: str | None = None) -> None:
        if not self.enabled:
            return
        with self._connect() as connection:
            connection.execute(
                "update training_tasks set status = %s, error_detail = %s, updated_at = now(), finished_at = case when %s = any(%s) then now() else finished_at end where rq_job_id = %s",
                (status, error_detail, status, ["completed", "failed", "stopped", "cancelled"], job_id),
            )

    def update_run_status_by_id(self, run_id: Any, status: str, error_detail: str | None = None) -> None:
        if not self.enabled:
            return
        with self._connect() as connection:
            connection.execute(
                "update training_tasks set status = %s, error_detail = %s, updated_at = now(), "
                "finished_at = case when %s = any(%s) then now() else finished_at end where id = %s",
                (status, error_detail, status, ["completed", "failed", "stopped", "cancelled"], run_id),
            )

    def assert_active_user(self, user_id: str, connection=None) -> None:
        if not self.enabled:
            return
        with (self._connect() if connection is None else nullcontext(connection)) as active_connection:
            row = active_connection.execute(
                'select id,"emailVerified",banned from "user" where id = %s', (user_id,)
            ).fetchone()
            if not row or not row.get("emailVerified") or row.get("banned"):
                raise PermissionError("An active verified AILAB account is required.")

    def assert_admin(self, user_id: str) -> None:
        if not self.enabled:
            raise PermissionError("Resource database is unavailable")
        with self._connect() as connection:
            row = connection.execute('select role from "user" where id = %s', (user_id,)).fetchone()
            if not row or row["role"] != "admin":
                raise PermissionError("System admin role is required")

    def user_impact(self, user_id: str) -> dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("Resource database is unavailable")
        with self._connect() as connection:
            workspace_memberships = connection.execute(
                "select count(*)::int as count from workspace_members where user_id = %s", (user_id,)
            ).fetchone()["count"]
            projects = connection.execute(
                "select count(*)::int as count from projects where created_by in (%s, (select email from \"user\" where id = %s))",
                (user_id, user_id),
            ).fetchone()["count"]
            datasets = connection.execute(
                "select id, slug, storage_path, status from datasets where owner_user_id = %s", (user_id,)
            ).fetchall()
            runs = connection.execute(
                "select id, run_slug, rq_job_id, status, storage_path from training_tasks where owner_user_id = %s", (user_id,)
            ).fetchall()
            apps = connection.execute('select count(*) as n from model_apps where owner_user_id=%s', (user_id,)).fetchone()['n']
            app_jobs = connection.execute('''select id,'Model App prediction' as run_slug,status from compute_jobs
                where is_model_app and (owner_user_id=%s or app_requester_user_id=%s)
                and status in ('queued','dispatching','running','stopping','recovery_pending')''', (user_id, user_id)).fetchall()
        paths = {str(row["storage_path"]) for row in [*datasets, *runs] if row.get("storage_path")}
        total_bytes = 0
        for raw_path in paths:
            path = Path(raw_path)
            if path.is_dir():
                total_bytes += sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
        active = [dict(row) for row in runs if row["status"] in ACTIVE_RUN_STATUSES]
        deleted_datasets = sum(1 for row in datasets if row["status"] == "deleted")
        return {
            "workspaceMemberships": workspace_memberships,
            "projects": projects,
            "datasets": len(datasets),
            "deletedDatasets": deleted_datasets,
            "runs": len(runs),
            "activeJobs": active + [dict(row) for row in app_jobs],
            "modelApps": apps,
            "totalBytes": total_bytes,
        }

    @staticmethod
    def assert_no_pending_imports(connection, user_id: str) -> None:
        if connection.execute(
            "select 1 from dataset_import_intents where owner_user_id=%s and status='pending' limit 1", (user_id,)
        ).fetchone():
            raise ValueError('A dataset import is unfinished. Restore the account and retry that import before transferring or deleting its data.')

    @staticmethod
    def assert_no_storage_account(connection, user_id: str) -> None:
        table = connection.execute("select to_regclass('storage_accounts') as name").fetchone()
        if table['name'] and connection.execute(
            'select 1 from storage_accounts where owner_user_id=%s', (user_id,)
        ).fetchone():
            raise ValueError('Storage quota cleanup or transfer is not available for this account yet.')

    @staticmethod
    def assert_storage_cleanup_allowed(connection, user_id: str) -> None:
        if os.getenv('STORAGE_ENFORCEMENT', '').lower() == 'true':
            from storage_reservations import StorageReservations
            StorageReservations.assert_can_retire(connection, user_id)
        else:
            ResourceRepository.assert_no_storage_account(connection, user_id)

    def transfer_user_resources(self, source_user_id: str, target_user_id: str, *, _storage_transfer=None) -> dict[str, int]:
        if source_user_id == target_user_id:
            raise ValueError("Source and target users must be different")
        if os.getenv('STORAGE_ENFORCEMENT', '').lower() == 'true' and _storage_transfer is None:
            from storage_transfer import Transfer
            return Transfer(source_user_id, target_user_id).execute()
        from compute_repository import enabled, ACTIVE
        if enabled():
            with self._connect() as c:
                if c.execute('select 1 from compute_jobs where owner_user_id=%s and status=any(%s)', (source_user_id, ['queued', *ACTIVE])).fetchone():
                    raise ValueError('Cancel active Train and Test jobs before transferring resources.')
        if source_user_id == target_user_id:
            raise ValueError("Source and target users must be different")
        moves: list[tuple[Path, Path]] = []
        try:
            with self._connect() as connection:
                for user_id in sorted((source_user_id, target_user_id)):
                    connection.execute("select pg_advisory_xact_lock(%s)", (self._lock_key(f"user-resources:{user_id}"),))
                if enabled() and connection.execute('select 1 from compute_jobs where owner_user_id=%s and status=any(%s)', (source_user_id, ['queued', *ACTIVE])).fetchone():
                    raise ValueError('Cancel active Train and Test jobs before transferring resources.')
                if connection.execute("select 1 from evaluations where owner_user_id=%s and status='awaiting_queue'", (source_user_id,)).fetchone():
                    raise ValueError('Cancel pending evaluations before transferring resources.')
                if connection.execute("select 1 from dataset_indexes where owner_user_id=%s and status in ('queued','running')", (source_user_id,)).fetchone():
                    raise ValueError('Wait for dataset indexing to finish before transferring resources.')
                if connection.execute("select 1 from label_studio_operations where owner_user_id=%s and status in ('queued','running') limit 1", (source_user_id,)).fetchone():
                    raise ValueError('Wait for active Label Studio operations to finish before transferring resources.')
                self.assert_no_pending_imports(connection, source_user_id)
                if _storage_transfer is None:
                    self.assert_no_storage_account(connection, source_user_id)
                    self.assert_no_storage_account(connection, target_user_id)
                target = connection.execute('select id, email from "user" where id = %s', (target_user_id,)).fetchone()
                if not target:
                    raise FileNotFoundError("Transfer target user was not found")
                conflict = connection.execute(
                    "select d.slug from datasets d join datasets target on target.owner_user_id = %s and target.slug = d.slug where d.owner_user_id = %s limit 1",
                    (target_user_id, source_user_id),
                ).fetchone()
                if conflict:
                    raise ValueError(f"Target user already has dataset '{conflict['slug']}'")
                run_conflict = connection.execute(
                    "select t.run_slug from training_tasks t join training_tasks target on target.owner_user_id = %s and target.run_slug = t.run_slug "
                    "where t.owner_user_id = %s and t.run_slug is not null limit 1",
                    (target_user_id, source_user_id),
                ).fetchone()
                if run_conflict:
                    raise ValueError(f"Target user already has run '{run_conflict['run_slug']}'")
                if connection.execute('''select 1 from model_apps a join model_apps b on a.slug=b.slug
                    where a.owner_user_id=%s and b.owner_user_id=%s limit 1''', (source_user_id, target_user_id)).fetchone():
                    raise ValueError('Target user already has a Model App with the same address. Remove or transfer it separately first.')
                datasets = connection.execute(
                    "select id, slug, storage_path, status from datasets where owner_user_id = %s for update",
                    (source_user_id,),
                ).fetchall()
                active = connection.execute(
                    "select run_slug from training_tasks where owner_user_id = %s and status = any(%s) limit 1",
                    (source_user_id, list(ACTIVE_RUN_STATUSES)),
                ).fetchone()
                if active:
                    raise ValueError(f"Stop active training run '{active['run_slug']}' before transferring ownership")
                if _storage_transfer is not None:
                    _storage_transfer.copy(connection)
                for row in datasets:
                    source = registered_storage_path(DATASET_DIR, row["storage_path"])
                    destination = owner_dataset_path(DATASET_DIR, target_user_id, row["slug"])
                    if _storage_transfer is None and row["status"] != "deleted" and source != destination:
                        if not source.is_dir():
                            raise FileNotFoundError(f"Dataset storage for '{row['slug']}' was not found")
                        if destination.exists():
                            raise ValueError(f"Target storage already contains dataset '{row['slug']}'")
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        source.replace(destination)
                        moves.append((source, destination))
                    connection.execute(
                        """update datasets set owner_user_id=%s, created_by=%s, storage_path=%s,
                           source_manifest_path=case when source_manifest_path is null then null else %s end,
                           updated_at=now() where id=%s""",
                        (target_user_id, target["email"], str(destination), str(destination / '.ailab_source_manifest.json'), row["id"]),
                    )
                connection.execute('update dataset_import_intents set owner_user_id=%s where owner_user_id=%s', (target_user_id, source_user_id))
                connection.execute(
                    "update dataset_collections set owner_user_id=%s, label_studio_project_id=null where owner_user_id=%s",
                    (target_user_id, source_user_id),
                )
                runs = connection.execute(
                    "select id, run_slug, storage_path from training_tasks where owner_user_id = %s for update",
                    (source_user_id,),
                ).fetchall()
                transferred_runs: list[dict[str, Any]] = []
                for row in runs:
                    new_run_storage = row.get("storage_path")
                    if row.get("storage_path"):
                        source_run = registered_storage_path(RUNS_DIR, row["storage_path"])
                        if source_run.is_relative_to(RUNS_DIR / ".owners") and row.get("run_slug"):
                            dest_run = owner_run_path(RUNS_DIR, target_user_id, row["run_slug"])
                            if _storage_transfer is None and source_run.is_dir() and source_run != dest_run:
                                if dest_run.exists():
                                    raise ValueError(f"Target storage already contains run '{row['run_slug']}'")
                                dest_run.parent.mkdir(parents=True, exist_ok=True)
                                source_run.replace(dest_run)
                                moves.append((source_run, dest_run))
                            new_run_storage = str(dest_run)
                            old_prefix = str(source_run) + "/"
                            connection.execute(
                                "update evaluations set result_path = %s || substr(result_path, %s) where run_id = %s and result_path like %s",
                                (str(dest_run) + "/", len(old_prefix) + 1, row["id"], old_prefix + "%"),
                            )
                    connection.execute(
                        "update training_tasks set owner_user_id = %s, created_by = %s, storage_path = %s, updated_at = now() where id = %s",
                        (target_user_id, target["email"], new_run_storage, row["id"]),
                    )
                    transferred_runs.append({"storage_path": new_run_storage})
                runs = transferred_runs
                if enabled():
                    connection.execute('update compute_jobs set owner_user_id=%s,idempotency_key=null where owner_user_id=%s', (target_user_id, source_user_id))
                connection.execute('update evaluations set owner_user_id=%s,idempotency_key=null where owner_user_id=%s', (target_user_id, source_user_id))
                connection.execute('update dataset_indexes set owner_user_id=%s where owner_user_id=%s', (target_user_id, source_user_id))
                connection.execute('update notifications set owner_user_id=%s where owner_user_id=%s', (target_user_id, source_user_id))
                connection.execute('''update model_api_keys set revoked_at=coalesce(revoked_at,now())
                    where endpoint_id in (select id from model_endpoints where owner_user_id=%s)''', (source_user_id,))
                connection.execute('update model_endpoints set owner_user_id=%s,enabled=false,updated_at=now() where owner_user_id=%s',
                                   (target_user_id, source_user_id))
                connection.execute('''update model_app_releases set tested_at=null where app_id in
                    (select id from model_apps where owner_user_id=%s)''', (source_user_id,))
                connection.execute('update model_apps set owner_user_id=%s,published=false,updated_at=now() where owner_user_id=%s',
                                   (target_user_id, source_user_id))
                projects = connection.execute(
                    "update projects set created_by = %s, updated_at = now() where created_by in (%s, (select email from \"user\" where id = %s)) returning id",
                    (target_user_id, source_user_id, source_user_id),
                ).fetchall()
                memberships = connection.execute("select workspace_id, role from workspace_members where user_id = %s", (source_user_id,)).fetchall()
                for membership in memberships:
                    connection.execute(
                        "insert into workspace_members (workspace_id, user_id, role) values (%s, %s, %s) on conflict (workspace_id, user_id) do nothing",
                        (membership["workspace_id"], target_user_id, membership["role"]),
                    )
                connection.execute("delete from workspace_members where user_id = %s", (source_user_id,))
                if _storage_transfer is not None:
                    _storage_transfer.committed(connection)
        except Exception:
            for source, destination in reversed(moves):
                if destination.exists() and not source.exists():
                    source.parent.mkdir(parents=True, exist_ok=True)
                    destination.replace(source)
            raise
        destination_by_slug = {row["slug"]: owner_dataset_path(DATASET_DIR, target_user_id, row["slug"]) for row in datasets}
        for row in datasets:
            metadata_path = destination_by_slug[row["slug"]] / ".ailab_dataset.json"
            try:
                data = {}
                data = json.loads(metadata_path.read_text(encoding="utf-8"))
                data.update({"created_by": target_user_id, "created_by_email": target["email"]})
                metadata_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            except Exception:
                continue
        for row in runs:
            if not row.get("storage_path"):
                continue
            config_path = Path(row["storage_path"]) / "job_config.json"
            try:
                data = json.loads(config_path.read_text(encoding="utf-8"))
                data.update({"created_by": target_user_id, "created_by_email": target["email"]})
                dataset_slug = str(data.get("dataset_name") or "")
                if dataset_slug in destination_by_slug:
                    old_source = str(data.get("source_dataset_path") or "")
                    new_source = str(destination_by_slug[dataset_slug])
                    data["source_dataset_path"] = new_source
                    if str(data.get("dataset_path") or "") == old_source:
                        data["dataset_path"] = new_source
                config_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            except Exception:
                continue
        return {"datasets": len(datasets), "runs": len(runs), "projects": len(projects), "workspaceMemberships": len(memberships)}

    def list_user_compute_job_ids(self, user_id: str) -> list[str]:
        if not self.enabled:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                "select id from compute_jobs where owner_user_id = %s", (user_id,)
            ).fetchall()
            return [str(row["id"]) for row in rows]

    def delete_user_resource_records(self, user_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        with self._connect() as connection:
            connection.execute("select pg_advisory_xact_lock(%s)", (self._lock_key(f"user-resources:{user_id}"),))
            connection.execute('select pg_advisory_xact_lock(%s)', (self._lock_key('app-visitor:' + user_id),))
            if connection.execute("select 1 from compute_jobs where app_requester_user_id=%s and status in ('queued','dispatching','running','stopping','recovery_pending')", (user_id,)).fetchone():
                from api_errors import PublicError
                raise PublicError('RUN_IN_USE', 'Cancel this user\'s active Model App predictions before deleting the account.', status=409)
            if connection.execute("select 1 from compute_jobs where owner_user_id=%s and status in ('queued','dispatching','running','stopping','recovery_pending')", (user_id,)).fetchone():
                from api_errors import PublicError
                raise PublicError('RUN_IN_USE', 'Cancel active Train and Test jobs before deleting this user.', status=409)
            if os.getenv('COMPUTE_ENABLED', 'false').lower() == 'true':
                connection.execute('insert into compute_user_quotas(owner_user_id,accepting_jobs) values(%s,false) on conflict(owner_user_id) do update set accepting_jobs=false', (user_id,))
            if connection.execute("select 1 from evaluations where owner_user_id=%s and status in ('awaiting_queue','queued','running','stopping')", (user_id,)).fetchone():
                raise ValueError('Cancel pending evaluations before deleting this user.')
            if connection.execute("select 1 from dataset_indexes where owner_user_id=%s and status in ('queued','running')", (user_id,)).fetchone():
                raise ValueError('Wait for dataset indexing to finish before deleting this user.')
            if connection.execute("select 1 from label_studio_operations where owner_user_id=%s and status in ('queued','running')", (user_id,)).fetchone():
                raise ValueError('Cancel or finish active Label Studio operations before deleting this account.')
            self.assert_no_pending_imports(connection, user_id)
            self.assert_storage_cleanup_allowed(connection, user_id)
            connection.execute('''update model_api_keys set revoked_at=coalesce(revoked_at,now())
                where endpoint_id in (select id from model_endpoints where owner_user_id=%s)''', (user_id,))
            connection.execute('update model_endpoints set enabled=false,updated_at=now() where owner_user_id=%s', (user_id,))
            connection.execute('update model_apps set published=false,updated_at=now() where owner_user_id=%s', (user_id,))
            datasets = [dict(row) for row in connection.execute(
                "select * from datasets where owner_user_id = %s for update", (user_id,)
            ).fetchall()]
            connection.execute(
                "update datasets set status = 'deleting', updated_at = now() where owner_user_id = %s and status <> 'deleted' returning *", (user_id,)
            ).fetchall()
            runs = [dict(row) for row in connection.execute(
                "update training_tasks set status = case when status = any(%s) then 'stopping' else status end, updated_at = now() where owner_user_id = %s returning *",
                (list(ACTIVE_RUN_STATUSES), user_id),
            ).fetchall()]
        return datasets, runs

    def finalize_user_resource_delete(self, user_id: str) -> None:
        if os.getenv('STORAGE_ENFORCEMENT', '').lower() == 'true':
            from storage_service import ledger
            ledger.retire(user_id)
        with self._connect() as connection:
            connection.execute("select pg_advisory_xact_lock(%s)", (self._lock_key(f"user-resources:{user_id}"),))
            self.assert_no_storage_account(connection, user_id)
            connection.execute('delete from model_apps where owner_user_id=%s', (user_id,))
            connection.execute("delete from training_tasks where owner_user_id = %s", (user_id,))
            connection.execute("delete from dataset_import_intents where owner_user_id = %s", (user_id,))
            connection.execute("delete from datasets where owner_user_id = %s", (user_id,))
            connection.execute("delete from dataset_collections where owner_user_id = %s", (user_id,))
            connection.execute("delete from projects where created_by in (%s, (select email from \"user\" where id = %s))", (user_id, user_id))
            connection.execute("delete from workspace_members where user_id = %s", (user_id,))


resource_repository = ResourceRepository()
