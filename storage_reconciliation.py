"""Periodic category snapshots; the kernel quota remains the live usage authority."""
import json
import logging
import os
from pathlib import Path
import stat

from storage_inventory import category
from storage_project_quota import _attributes


def breakdown(root, projects, attributes=_attributes):
    root = Path(root)
    device = root.stat().st_dev
    totals = {owner: {} for owner in projects.values()}
    seen = set()
    for namespace in ('dataset', 'runs', 'storage', 'label-studio'):
        base = root / namespace
        if base.is_symlink() or not base.is_dir():
            raise ValueError('Missing or unsafe storage namespace')
        for current, dirs, files in os.walk(base, followlinks=False):
            for name in ['.', *files]:
                path = Path(current) if name == '.' else Path(current) / name
                try:
                    linfo = os.lstat(path)
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(linfo.st_mode):
                    raise ValueError('Unexpected symbolic link in user storage')
                if not (stat.S_ISDIR(linfo.st_mode) or stat.S_ISREG(linfo.st_mode)):
                    continue
                try:
                    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
                except FileNotFoundError:
                    continue
                try:
                    info = os.fstat(fd)
                    if info.st_dev != device or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
                        raise ValueError('Unexpected filesystem boundary or file type')
                    identity = (info.st_dev, info.st_ino)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    owner = projects.get(attributes(fd)[3])
                    if owner:
                        bucket = category(path.relative_to(root).as_posix())
                        totals[owner][bucket] = totals[owner].get(bucket, 0) + info.st_blocks * 512
                finally:
                    os.close(fd)
            if any((Path(current) / name).is_symlink() for name in dirs):
                raise ValueError('Unexpected symbolic link in user storage')
    return totals


def request_storage_reconcile(owner_id: str):
    """Invalidate after a committed deletion, even if a scan is already running."""
    from resource_repository import resource_repository as registry
    from storage_service import enabled
    if not enabled():
        return
    try:
        with registry._connect() as connection:
            connection.execute("""update storage_accounts set reconciled_at=null,updated_at=clock_timestamp()
                where owner_user_id=%s and state='ready'""", (owner_id,))
    except Exception:
        logging.getLogger(__name__).warning('Storage refresh deferred to the periodic scan.', exc_info=True)


def reconcile(owner_id: str | None = None, *, requested_only=False):
    from resource_repository import resource_repository as registry
    from storage_service import enabled, ledger
    if not enabled():
        return
    with registry._connect() as connection:
        rows = connection.execute("""select owner_user_id,project_id,updated_at from storage_accounts
            where state='ready' and (%s::text is null or owner_user_id=%s)
            and (not %s or reconciled_at is null)""", (owner_id, owner_id, requested_only)).fetchall()
    if not rows:
        return
    totals = breakdown(Path(os.environ.get('STORAGE_INVENTORY_ROOT', '/userdata-readonly')),
                       {row['project_id']: row['owner_user_id'] for row in rows})
    refreshed = []
    with registry._connect() as connection:
        for row in rows:
            # Do not publish a stale scan over a newer deletion or account change.
            owner = row['owner_user_id']
            result = connection.execute("""update storage_accounts set breakdown=%s::jsonb,reconciled_at=now()
                where owner_user_id=%s and project_id=%s and state='ready' and updated_at=%s""",
                (json.dumps(totals[owner]), owner, row['project_id'], row['updated_at']))
            if result.rowcount:
                refreshed.append(owner)
    for owner in refreshed:
        ledger.trim_idle(owner)
    logging.getLogger(__name__).info('Storage category snapshots updated for %s accounts', len(refreshed))
