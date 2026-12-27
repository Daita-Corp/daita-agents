"""Authorize and publish committed artifacts to configured local destinations."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import re
import stat
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import NoReturn, Protocol
from uuid import uuid4

from .._json import FrozenJsonObject, canonical_json
from ..adapters.local_workspace import (
    LocalBoundFileTarget,
    LocalWorkspaceError,
    physical_revision_for_facts,
)
from ..sources.models import SourceRegistration
from ..workspace import resolve_os_downloads_directory
from .models import (
    BOUND_FILE_DESTINATION_ID,
    DEFAULT_DESTINATION_SELECTOR,
    MAX_COLLISION_SUFFIX,
    MAX_PERSISTENT_DESTINATIONS,
    SYSTEM_DOWNLOADS_DESTINATION_ID,
    ArtifactDeliveryMode,
    ArtifactDeliveryOutcome,
    ArtifactDeliveryReceipt,
    ArtifactDestination,
    ArtifactDestinationKind,
    ArtifactError,
    ArtifactLocalFileBinding,
    ArtifactPayload,
    ArtifactRef,
    DestinationAuthorization,
    DestinationAvailability,
    artifact_text_change_summary_to_mapping,
    canonical_artifact_filename,
)
from .store import AgentHomeArtifactStore

_DESTINATION_ID = re.compile(r"destination-[0-9a-f]{32}\Z")
_MAX_CONFIG_BYTES = 256 * 1024
_DELIVERY_TIMEOUT_SECONDS = 60.0
# Labels the OS or a browser adds to ordinary files; losing them on replacement is
# harmless (SELinux relabels the new file from policy). ACLs and others still refuse.
_REPLACEABLE_EXTENDED_ATTRIBUTES = frozenset(
    {
        "security.selinux",
        "user.xdg.origin.url",
        "user.xdg.referrer.url",
        "user.xdg.publisher",
    }
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex}"


class DeliverySourceReader(Protocol):
    async def list_sources(self, agent_id: str) -> tuple[SourceRegistration, ...]: ...


class ExactBoundFileResolver(Protocol):
    workspace_id: str

    async def resolve_bound_target(
        self,
        *,
        workspace_id: str,
        relative_path: str,
        expected_physical_revision: str | None,
        expected_content_sha256: str,
    ) -> LocalBoundFileTarget: ...


@dataclass(frozen=True, slots=True)
class ArtifactDestinationGrant:
    destination_id: str
    display_name: str
    kind: ArtifactDestinationKind
    authorization: DestinationAuthorization
    path: Path
    device: int
    inode: int
    grant_digest: str
    authorized_at: datetime
    run_id: str | None = None


class _CancelledBeforePublication(BaseException):
    pass


class _DeliveryGate:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._published = False

    def cancel(self) -> bool:
        with self._lock:
            self._cancelled = True
            return self._published

    def require_active(self) -> None:
        with self._lock:
            if self._cancelled:
                raise _CancelledBeforePublication

    def publish(self, action: Callable[[], None]) -> None:
        with self._lock:
            if self._cancelled:
                raise _CancelledBeforePublication
            action()
            self._published = True

    @property
    def published(self) -> bool:
        with self._lock:
            return self._published


class LocalArtifactDelivery:
    """Resolve exact grants and copy only verified committed artifacts."""

    def __init__(
        self,
        *,
        agent_id: str,
        agent_home: Path,
        artifacts: AgentHomeArtifactStore,
        sources: DeliverySourceReader,
        exact_target_resolver: Callable[[], ExactBoundFileResolver | None],
        clock: Callable[[], datetime] = _utc_now,
        id_factory: Callable[[str], str] = _new_id,
    ) -> None:
        self.agent_id = agent_id
        self.agent_home = agent_home.resolve(strict=True)
        self.artifacts = artifacts
        # Shared with the embedded owner's read/save/delete operations. Model
        # deliveries must finish publication before deletion can mark the ID.
        self.publication_lock = asyncio.Lock()
        self._sources = sources
        self._exact_target_resolver = exact_target_resolver
        self._clock = clock
        self._id_factory = id_factory
        self._config_path = self.agent_home / "artifacts" / "delivery-config.json"
        self._persistent: dict[str, ArtifactDestinationGrant] = {}
        self._default_id: str | None = None
        self._system: ArtifactDestinationGrant | None = None
        self._config_error: ArtifactError | None = None
        self._downloads_error: ArtifactError | None = None

    @classmethod
    async def open(
        cls,
        *,
        agent_id: str,
        agent_home: Path,
        artifacts: AgentHomeArtifactStore,
        sources: DeliverySourceReader,
        exact_target_resolver: Callable[
            [], ExactBoundFileResolver | None
        ] = lambda: None,
        downloads_directory: Path | None,
        clock: Callable[[], datetime] = _utc_now,
        id_factory: Callable[[str], str] = _new_id,
    ) -> LocalArtifactDelivery:
        owner = cls(
            agent_id=agent_id,
            agent_home=agent_home,
            artifacts=artifacts,
            sources=sources,
            exact_target_resolver=exact_target_resolver,
            clock=clock,
            id_factory=id_factory,
        )
        try:
            await asyncio.to_thread(owner._load_config)
        except ArtifactError as error:
            owner._config_error = error
        try:
            candidate = (
                downloads_directory
                if downloads_directory is not None
                else await asyncio.to_thread(resolve_os_downloads_directory)
            )
            owner._system = await owner._admit_path(
                candidate,
                destination_id=SYSTEM_DOWNLOADS_DESTINATION_ID,
                authorization=DestinationAuthorization.SYSTEM,
                kind=ArtifactDestinationKind.SYSTEM_DOWNLOADS,
                display_name="Downloads",
                run_id=None,
            )
        except asyncio.CancelledError:
            raise
        except ArtifactError as error:
            owner._downloads_error = ArtifactError(
                "artifact_downloads_unavailable",
                "The operating system Downloads folder is unavailable.",
                {},
            )
            owner._downloads_error.__cause__ = error
        except Exception as error:
            owner._downloads_error = ArtifactError(
                "artifact_downloads_unavailable",
                "The operating system Downloads folder is unavailable.",
                {},
            )
            owner._downloads_error.__cause__ = error
        return owner

    async def close(self) -> None:
        return None

    async def export_destination(self) -> ArtifactDestination:
        if self._default_id is not None:
            grant = self._persistent.get(self._default_id)
            if grant is None:
                raise ArtifactError(
                    "artifact_storage_failed",
                    "The persisted export-location configuration is invalid.",
                    {"stage": "delivery_config"},
                )
            return self._view(grant, is_default=True)
        return self._system_view()

    async def set_export_destination(self, directory: Path) -> ArtifactDestination:
        self._require_config()
        try:
            resolved = directory.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise ArtifactError(
                "artifact_destination_unavailable",
                "The artifact destination is unavailable.",
                {},
            ) from error
        existing = next(
            (item for item in self._persistent.values() if item.path == resolved),
            None,
        )
        created = False
        if existing is None:
            if len(self._persistent) >= MAX_PERSISTENT_DESTINATIONS:
                raise ArtifactError(
                    "artifact_quota_exceeded",
                    "The persistent destination limit would be exceeded.",
                    {
                        "scope": "agent",
                        "limit_kind": "persistent_destinations",
                        "limit": MAX_PERSISTENT_DESTINATIONS,
                        "attempted": len(self._persistent) + 1,
                    },
                )
            existing = await self._admit_path(
                directory,
                destination_id=self._next_destination_id(),
                authorization=DestinationAuthorization.PERSISTENT,
                kind=ArtifactDestinationKind.LOCAL_DIRECTORY,
                display_name=None,
                run_id=None,
            )
            self._persistent[existing.destination_id] = existing
            created = True
        else:
            self._verify_grant(existing)
        previous_default = self._default_id
        self._default_id = existing.destination_id
        try:
            cancelled = await self._persist_config()
        except BaseException:
            self._default_id = previous_default
            if created:
                self._persistent.pop(existing.destination_id, None)
            raise
        if cancelled:
            raise asyncio.CancelledError
        return self._view(existing, is_default=True)

    async def reset_export_destination(self) -> ArtifactDestination:
        self._require_config()
        previous_default = self._default_id
        self._default_id = None
        try:
            cancelled = await self._persist_config()
        except BaseException:
            self._default_id = previous_default
            raise
        if cancelled:
            raise asyncio.CancelledError
        return self._system_view()

    async def preflight_save(
        self,
        *,
        run_id: str,
        artifact_id: str,
        mode: str,
        destination_id: str | None = None,
        filename: str | None = None,
    ) -> FrozenJsonObject:
        if mode == ArtifactDeliveryMode.REPLACE_BOUND_FILE.value:
            if destination_id is not None or filename is not None:
                raise ArtifactError(
                    "artifact_edit_binding_invalid",
                    "Bound replacement does not accept a destination or filename.",
                )
            return await self._preflight_bound_replacement(artifact_id)
        if mode != ArtifactDeliveryMode.CREATE_NEW.value or destination_id is None:
            raise ArtifactError(
                "artifact_delivery_invalid", "Artifact delivery mode is invalid."
            )
        ref = await self.artifacts.find_ref(artifact_id)
        requested = self._filename_for_ref(ref, filename)
        try:
            grant = self._resolve(destination_id)
            self._verify_grant(grant)
        except ArtifactError as error:
            raise _retained_artifact_error(error, ref.artifact_id) from error
        return FrozenJsonObject.from_mapping(
            {
                "artifact_id": ref.artifact_id,
                "artifact_sha256": ref.sha256,
                "artifact_byte_size": ref.byte_size,
                "destination_id": grant.destination_id,
                "grant_digest": grant.grant_digest,
                "requested_filename": requested,
                "authorization": grant.authorization.value,
                "mode": ArtifactDeliveryMode.CREATE_NEW.value,
                "requires_approval": False,
            }
        )

    async def save_committed(
        self,
        *,
        run_id: str,
        artifact_id: str,
        mode: str,
        destination_id: str | None = None,
        filename: str | None = None,
    ) -> ArtifactDeliveryReceipt:
        async with self.publication_lock:
            if mode == ArtifactDeliveryMode.REPLACE_BOUND_FILE.value:
                if destination_id is not None or filename is not None:
                    raise ArtifactError(
                        "artifact_edit_binding_invalid",
                        "Bound replacement does not accept a destination or filename.",
                    )
                return await self._replace_committed_bound_artifact(artifact_id)
            if mode != ArtifactDeliveryMode.CREATE_NEW.value or destination_id is None:
                raise ArtifactError(
                    "artifact_delivery_invalid", "Artifact delivery mode is invalid."
                )
            ref = await self.artifacts.find_ref(artifact_id)
            requested = self._filename_for_ref(ref, filename)
            try:
                grant = self._resolve(destination_id)
                self._verify_grant(grant)
            except ArtifactError as error:
                raise _retained_artifact_error(error, ref.artifact_id) from error
            payload = await self.artifacts.read_ref(ref)
            return await self._deliver(payload, grant, requested)

    def save_folders(self) -> dict[str, Path]:
        """Folders a new file may be written into with no approval, by label."""

        folders = {} if self._system is None else {"Downloads": self._system.path}
        for grant in self._persistent.values():
            default = grant.destination_id == self._default_id
            label = "Export folder" if default else f"Saved folder {grant.display_name}"
            folders[label] = grant.path
        return folders

    async def preflight_new_file(
        self, directory: Path, filename: str
    ) -> FrozenJsonObject:
        """Check the exact new file a write would create, without writing.

        Downloads and saved export folders keep their own grants, so a new file
        there needs no approval; any other existing folder is admitted once.
        """

        grant = await self._new_file_grant(directory)
        if os.path.lexists(grant.path / filename):
            raise _file_exists(filename)
        return FrozenJsonObject.from_mapping(
            {
                "mode": ArtifactDeliveryMode.CREATE_NEW.value,
                "filename": filename,
                "authorization": grant.authorization.value,
                "parent_device": grant.device,
                "parent_inode": grant.inode,
                "requires_approval": (
                    grant.authorization is DestinationAuthorization.ONE_TIME
                ),
            }
        )

    async def save_new_file(
        self,
        artifact_id: str,
        directory: Path,
        filename: str,
        *,
        parent_identity: tuple[int, int],
    ) -> ArtifactDeliveryReceipt:
        """Publish one committed artifact as exactly ``filename`` in the reviewed
        folder (``parent_identity`` is its device and inode); never overwrite."""

        async with self.publication_lock:
            ref = await self.artifacts.find_ref(artifact_id)
            try:
                grant = await self._new_file_grant(directory)
                if (grant.device, grant.inode) != parent_identity:
                    raise ArtifactError(
                        "artifact_destination_revoked",
                        "The folder changed after it was reviewed.",
                    )
            except ArtifactError as error:
                raise _retained_artifact_error(error, ref.artifact_id) from error
            payload = await self.artifacts.read_ref(ref)
            return await self._deliver(payload, grant, filename, exact=True)

    async def _new_file_grant(self, directory: Path) -> ArtifactDestinationGrant:
        for grant in (self._system, *self._persistent.values()):
            if grant is not None and grant.path == directory:
                self._verify_grant(grant)
                return grant
        return await self._admit_path(
            directory,
            destination_id=self._next_destination_id(),
            authorization=DestinationAuthorization.ONE_TIME,
            kind=ArtifactDestinationKind.LOCAL_DIRECTORY,
            display_name=None,
            run_id=None,
        )

    async def _preflight_bound_replacement(
        self,
        artifact_id: str,
    ) -> FrozenJsonObject:
        payload, binding = await self._bound_edit_payload(artifact_id)
        return FrozenJsonObject.from_mapping(
            {
                "artifact_id": payload.ref.artifact_id,
                "artifact_sha256": payload.ref.sha256,
                "artifact_byte_size": payload.ref.byte_size,
                "sensitivity": payload.ref.sensitivity.value,
                **(await self.preflight_bound_target(binding)).to_dict(),
            }
        )

    async def preflight_bound_target(
        self,
        binding: ArtifactLocalFileBinding,
    ) -> FrozenJsonObject:
        """Check the exact file a bound edit would replace, without writing."""

        target = await self._resolve_bound_target(binding)
        try:
            _validate_bound_target(target)
            return FrozenJsonObject.from_mapping(
                {
                    "mode": ArtifactDeliveryMode.REPLACE_BOUND_FILE.value,
                    "workspace_id": binding.workspace_id,
                    "relative_path": binding.relative_path,
                    "target_path": target.display_path,
                    "original_physical_revision": (binding.original_physical_revision),
                    "observed_content_sha256": (binding.observed_content_sha256),
                    "source_byte_size": binding.source_byte_size,
                    "target_device": target.device,
                    "target_inode": target.inode,
                    "target_mode": stat.S_IMODE(target.mode),
                    "target_uid": target.uid,
                    "target_gid": target.gid,
                    "target_link_count": target.link_count,
                    "parent_device": target.parent_device,
                    "parent_inode": target.parent_inode,
                    "parent_mode": stat.S_IMODE(target.parent_mode),
                    "parent_uid": target.parent_uid,
                    "parent_gid": target.parent_gid,
                    "change_summary": artifact_text_change_summary_to_mapping(
                        binding.change_summary
                    ),
                    "requires_approval": True,
                }
            )
        finally:
            target.close()

    async def _replace_committed_bound_artifact(
        self,
        artifact_id: str,
    ) -> ArtifactDeliveryReceipt:
        payload, binding = await self._bound_edit_payload(artifact_id)
        target = await self._resolve_bound_target(binding)
        try:
            _validate_bound_target(target)
        except BaseException:
            target.close()
            raise
        return await self._replace_bound(payload, binding, target)

    async def _bound_edit_payload(
        self,
        artifact_id: str,
    ) -> tuple[ArtifactPayload, ArtifactLocalFileBinding]:
        ref = await self.artifacts.find_ref(artifact_id)
        binding = ref.provenance.local_file_binding
        if binding is None or ref.filename != binding.relative_path.rsplit("/", 1)[-1]:
            raise ArtifactError(
                "artifact_edit_binding_invalid",
                "The committed artifact has no exact local-file edit binding.",
                {"artifact_id": ref.artifact_id, "artifact_retained": True},
            )
        payload = await self.artifacts.read_ref(ref)
        return payload, binding

    async def _resolve_bound_target(
        self,
        binding: ArtifactLocalFileBinding,
    ) -> LocalBoundFileTarget:
        resolver = self._exact_target_resolver()
        if resolver is None:
            raise ArtifactError(
                "artifact_edit_binding_invalid",
                "Exact local-file replacement is unavailable.",
            )
        try:
            return await resolver.resolve_bound_target(
                workspace_id=binding.workspace_id,
                relative_path=binding.relative_path,
                expected_physical_revision=binding.original_physical_revision,
                expected_content_sha256=binding.observed_content_sha256,
            )
        except LocalWorkspaceError as error:
            code = (
                "artifact_replacement_drift"
                if error.code
                in {
                    "file_changed",
                    "file_not_found",
                    "path_not_found",
                    "not_regular_file",
                    "path_invalid",
                    "symlink_not_allowed",
                }
                else "artifact_edit_binding_invalid"
            )
            message = (
                "The bound local file changed; read it again before editing."
                if code == "artifact_replacement_drift"
                else "The exact bound local target is unavailable."
            )
            raise ArtifactError(code, message, error.details) from error

    def approval_prompt_for_bound_replacement(
        self,
        fingerprint: Mapping[str, object],
    ) -> str:
        target_path = fingerprint.get("target_path")
        summary = fingerprint.get("change_summary")
        if not isinstance(target_path, str) or not isinstance(summary, Mapping):
            raise ArtifactError(
                "artifact_edit_binding_invalid",
                "The bound edit approval summary is unavailable.",
            )
        description = summary.get("description")
        if not isinstance(description, str):
            raise ArtifactError(
                "artifact_edit_binding_invalid",
                "The bound edit approval summary is unavailable.",
            )
        return (
            f"Replace the exact unchanged local file “{_safe_relative_display(target_path)}” "
            f"with the edit ({description})?"
        )

    async def save_public(
        self,
        artifact_id: str,
        *,
        destination: Path | None,
        filename: str | None,
    ) -> ArtifactDeliveryReceipt:
        ref = await self.artifacts.find_ref(artifact_id)
        requested = self._filename_for_ref(ref, filename)
        try:
            if destination is None:
                grant = self._resolve(DEFAULT_DESTINATION_SELECTOR)
            else:
                grant = await self._admit_path(
                    destination,
                    destination_id=self._next_destination_id(),
                    authorization=DestinationAuthorization.ONE_TIME,
                    kind=ArtifactDestinationKind.LOCAL_DIRECTORY,
                    display_name=None,
                    run_id=None,
                )
            self._verify_grant(grant)
        except ArtifactError as error:
            raise _retained_artifact_error(error, ref.artifact_id) from error
        payload = await self.artifacts.read_ref(ref)
        return await self._deliver(payload, grant, requested)

    async def preflight_set_default(self, destination_id: str) -> FrozenJsonObject:
        self._require_config()
        if destination_id == DEFAULT_DESTINATION_SELECTOR:
            raise ArtifactError(
                "artifact_destination_unauthorized",
                "The default selector cannot become a persistent destination.",
                {"destination_id": destination_id},
            )
        grant = self._resolve(destination_id)
        self._verify_grant(grant)
        return FrozenJsonObject.from_mapping(
            {
                "destination_id": grant.destination_id,
                "display_name": grant.display_name,
                "grant_digest": grant.grant_digest,
                "current_default_id": self._default_id,
                "delivery_config_sha256": self._config_digest(),
            }
        )

    async def set_default_by_id(self, destination_id: str) -> ArtifactDestination:
        self._require_config()
        grant = self._resolve(destination_id)
        self._verify_grant(grant)
        previous_default = self._default_id
        if grant.authorization is DestinationAuthorization.SYSTEM:
            self._default_id = None
        elif grant.authorization is DestinationAuthorization.PERSISTENT:
            self._default_id = grant.destination_id
        else:
            raise ArtifactError(
                "artifact_destination_unauthorized",
                "A one-time destination cannot become the default.",
                {"destination_id": grant.destination_id},
            )
        try:
            cancelled = await self._persist_config()
        except BaseException:
            self._default_id = previous_default
            raise
        if cancelled:
            raise asyncio.CancelledError
        return self._view(grant, is_default=True)

    def approval_prompt_for_default(self, fingerprint: Mapping[str, object]) -> str:
        display_name = fingerprint.get("display_name")
        if not isinstance(display_name, str):
            raise ArtifactError(
                "artifact_destination_unauthorized",
                "The destination display name is unavailable.",
                {},
            )
        return f"Make “{display_name}” the default location for future exports?"

    def _resolve(self, destination_id: str) -> ArtifactDestinationGrant:
        self._require_config()
        selected = destination_id
        if destination_id == DEFAULT_DESTINATION_SELECTOR:
            selected = self._default_id or SYSTEM_DOWNLOADS_DESTINATION_ID
        if selected == SYSTEM_DOWNLOADS_DESTINATION_ID:
            if self._system is None:
                raise ArtifactError(
                    "artifact_downloads_unavailable",
                    "The operating system Downloads folder is unavailable.",
                    {},
                )
            return self._system
        grant = self._persistent.get(selected)
        if grant is not None:
            return grant
        raise ArtifactError(
            "artifact_destination_unauthorized",
            "The requested artifact destination is not authorized.",
            {"destination_id": destination_id},
        )

    async def _admit_path(
        self,
        directory: Path,
        *,
        destination_id: str,
        authorization: DestinationAuthorization,
        kind: ArtifactDestinationKind,
        display_name: str | None,
        run_id: str | None,
    ) -> ArtifactDestinationGrant:
        if not isinstance(directory, Path):
            raise ArtifactError(
                "artifact_destination_unauthorized",
                "Artifact destinations must be supplied as exact local directories.",
                {"destination_id": destination_id},
            )
        try:
            original = directory.absolute()
            original_facts = original.lstat()
            if original.is_symlink() or not stat.S_ISDIR(original_facts.st_mode):
                raise OSError("destination is not an exact directory")
            resolved = original.resolve(strict=True)
            facts = resolved.stat()
        except OSError as error:
            raise ArtifactError(
                (
                    "artifact_downloads_unavailable"
                    if authorization is DestinationAuthorization.SYSTEM
                    else "artifact_destination_unavailable"
                ),
                "The artifact destination is unavailable.",
                (
                    {}
                    if authorization is DestinationAuthorization.SYSTEM
                    else {"destination_id": destination_id}
                ),
            ) from error
        if resolved == self.agent_home or self.agent_home in resolved.parents:
            raise ArtifactError(
                "artifact_destination_unauthorized",
                "The artifact destination is not eligible.",
                {"destination_id": destination_id},
            )
        if not os.access(resolved, os.W_OK):
            raise ArtifactError(
                (
                    "artifact_downloads_unavailable"
                    if authorization is DestinationAuthorization.SYSTEM
                    else "artifact_destination_unavailable"
                ),
                "The artifact destination is not writable.",
                (
                    {}
                    if authorization is DestinationAuthorization.SYSTEM
                    else {"destination_id": destination_id}
                ),
            )
        authorized_at = self._clock()
        safe_display = display_name or _display_name(resolved)
        identity = {"device": int(facts.st_dev), "inode": int(facts.st_ino)}
        digest = (
            "sha256:"
            + sha256(
                canonical_json(
                    {
                        "destination_id": destination_id,
                        "path": str(resolved),
                        "identity": identity,
                        "authorization": authorization.value,
                        "run_id": run_id,
                    }
                ).encode("utf-8")
            ).hexdigest()
        )
        return ArtifactDestinationGrant(
            destination_id=destination_id,
            display_name=safe_display,
            kind=kind,
            authorization=authorization,
            path=resolved,
            device=identity["device"],
            inode=identity["inode"],
            grant_digest=digest,
            authorized_at=authorized_at,
            run_id=run_id,
        )

    def _verify_grant(self, grant: ArtifactDestinationGrant) -> None:
        try:
            facts = grant.path.lstat()
        except OSError as error:
            self._destination_failure(grant, unavailable=True, cause=error)
        if grant.path.is_symlink() or not stat.S_ISDIR(facts.st_mode):
            self._destination_failure(grant, unavailable=False)
        if int(facts.st_dev) != grant.device or int(facts.st_ino) != grant.inode:
            self._destination_failure(grant, unavailable=False)
        if not os.access(grant.path, os.W_OK):
            self._destination_failure(grant, unavailable=True)

    def _destination_failure(
        self,
        grant: ArtifactDestinationGrant,
        *,
        unavailable: bool,
        cause: BaseException | None = None,
    ) -> NoReturn:
        if grant.authorization is DestinationAuthorization.SYSTEM:
            error = ArtifactError(
                "artifact_downloads_unavailable",
                "The operating system Downloads folder is unavailable.",
                {},
            )
        else:
            error = ArtifactError(
                (
                    "artifact_destination_unavailable"
                    if unavailable
                    else "artifact_destination_revoked"
                ),
                (
                    "The artifact destination is unavailable."
                    if unavailable
                    else "The artifact destination authorization was revoked."
                ),
                {
                    "destination_id": grant.destination_id,
                    "display_name": grant.display_name,
                },
            )
        if cause is not None:
            error.__cause__ = cause
        raise error

    def _filename_for_ref(self, ref: ArtifactRef, filename: str | None) -> str:
        requested = ref.filename if filename is None else filename
        extension = "." + ref.filename.rsplit(".", 1)[1].casefold()
        return canonical_artifact_filename(
            requested,
            ref.media_type,
            ((ref.media_type, (extension,)),),
        )

    async def _deliver(
        self,
        payload: ArtifactPayload,
        grant: ArtifactDestinationGrant,
        filename: str,
        *,
        exact: bool = False,
    ) -> ArtifactDeliveryReceipt:
        gate = _DeliveryGate()
        worker = asyncio.create_task(
            asyncio.to_thread(self._deliver_sync, payload, grant, filename, gate, exact)
        )
        cancelled = False
        try:
            async with asyncio.timeout(_DELIVERY_TIMEOUT_SECONDS):
                while not worker.done():
                    try:
                        await asyncio.shield(worker)
                    except asyncio.CancelledError:
                        cancelled = True
                        gate.cancel()
                    except BaseException:
                        break
        except TimeoutError:
            gate.cancel()
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    cancelled = True
                except BaseException:
                    break
            if cancelled:
                raise asyncio.CancelledError
            raise ArtifactError(
                "artifact_delivery_failed",
                "Artifact delivery exceeded its I/O limit.",
                {
                    "artifact_id": payload.ref.artifact_id,
                    "destination_id": grant.destination_id,
                    "stage": "timeout",
                    "artifact_retained": True,
                },
            )
        try:
            receipt = worker.result()
        except _CancelledBeforePublication:
            raise asyncio.CancelledError from None
        except ArtifactError as error:
            raise _retained_artifact_error(error, payload.ref.artifact_id) from error
        if cancelled:
            raise asyncio.CancelledError
        return receipt

    async def _replace_bound(
        self,
        payload: ArtifactPayload,
        binding: ArtifactLocalFileBinding,
        target: LocalBoundFileTarget,
    ) -> ArtifactDeliveryReceipt:
        gate = _DeliveryGate()
        worker = asyncio.create_task(
            asyncio.to_thread(
                self._replace_bound_sync,
                payload,
                binding,
                target,
                gate,
            )
        )
        cancelled = False
        timed_out = False
        try:
            async with asyncio.timeout(_DELIVERY_TIMEOUT_SECONDS):
                while not worker.done():
                    try:
                        await asyncio.shield(worker)
                    except asyncio.CancelledError:
                        cancelled = True
                        gate.cancel()
                    except BaseException:
                        break
        except TimeoutError:
            timed_out = True
            gate.cancel()
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    cancelled = True
                except BaseException:
                    break
        try:
            receipt = worker.result()
        except _CancelledBeforePublication:
            if cancelled:
                raise asyncio.CancelledError from None
            raise ArtifactError(
                "artifact_delivery_failed",
                "The bound replacement was cancelled before publication.",
                {"artifact_id": payload.ref.artifact_id, "artifact_retained": True},
            ) from None
        except ArtifactError as error:
            raise _retained_artifact_error(error, payload.ref.artifact_id) from error
        if cancelled or timed_out:
            if not gate.published:
                if cancelled:
                    raise asyncio.CancelledError
                raise ArtifactError(
                    "artifact_delivery_failed",
                    "Bound replacement exceeded its I/O limit before publication.",
                    {"artifact_id": payload.ref.artifact_id, "artifact_retained": True},
                )
            return replace(
                receipt,
                outcome=ArtifactDeliveryOutcome.UNCERTAIN,
                failure_code="artifact_replacement_uncertain",
            )
        return receipt

    def _replace_bound_sync(
        self,
        payload: ArtifactPayload,
        binding: ArtifactLocalFileBinding,
        target: LocalBoundFileTarget,
        gate: _DeliveryGate,
    ) -> ArtifactDeliveryReceipt:
        temp_name: str | None = None
        publication_attempted = False
        published = False
        result_revision: str | None = None
        try:
            _validate_bound_target(target)
            target.revalidate_namespace()
            gate.require_active()
            temp_name = f".daita-edit-{uuid4().hex}.tmp"
            temp_flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0)
            )
            staged = os.open(
                temp_name,
                temp_flags,
                0o600,
                dir_fd=target.parent_descriptor,
            )
            try:
                digest = sha256()
                total = 0
                view = memoryview(payload.content)
                while view:
                    gate.require_active()
                    written = os.write(staged, view[: 1024 * 1024])
                    if written <= 0:
                        raise OSError("bound replacement staging made no progress")
                    digest.update(view[:written])
                    total += written
                    view = view[written:]
                if total != payload.ref.byte_size or (
                    "sha256:" + digest.hexdigest() != payload.ref.sha256
                ):
                    raise OSError("bound replacement staging verification mismatch")
                if hasattr(os, "fchown"):
                    os.fchown(staged, target.uid, target.gid)
                os.fchmod(staged, stat.S_IMODE(target.mode))
                _fsync_descriptor(staged)
            finally:
                os.close(staged)
            assert temp_name is not None
            _verify_staged_bound_file(
                target.parent_descriptor,
                temp_name,
                payload,
                target,
            )
            target.revalidate_namespace()

            def publish() -> None:
                nonlocal publication_attempted, published
                assert temp_name is not None
                publication_attempted = True
                os.replace(
                    temp_name,
                    target.filename,
                    src_dir_fd=target.parent_descriptor,
                    dst_dir_fd=target.parent_descriptor,
                )
                published = True

            gate.publish(publish)
            temp_name = None
            _fsync_descriptor(target.parent_descriptor)
            result_revision = _verify_published_bound_file(target, payload)
            return _bound_receipt(
                payload,
                binding,
                outcome=ArtifactDeliveryOutcome.SUCCEEDED,
                result_revision=result_revision,
                failure_code=None,
                clock=self._clock,
            )
        except _CancelledBeforePublication:
            raise
        except Exception:
            uncertain = published
            if publication_attempted:
                try:
                    result_revision = _verify_published_bound_file(target, payload)
                except Exception:
                    try:
                        target.revalidate_namespace()
                    except Exception:
                        uncertain = True
                else:
                    uncertain = True
            return _bound_receipt(
                payload,
                binding,
                outcome=(
                    ArtifactDeliveryOutcome.UNCERTAIN
                    if uncertain
                    else ArtifactDeliveryOutcome.FAILED
                ),
                result_revision=result_revision,
                failure_code=(
                    "artifact_replacement_uncertain"
                    if uncertain
                    else "artifact_delivery_failed"
                ),
                clock=self._clock,
            )
        finally:
            if temp_name is not None:
                try:
                    os.unlink(temp_name, dir_fd=target.parent_descriptor)
                except OSError:
                    pass
            target.close()

    def _deliver_sync(
        self,
        payload: ArtifactPayload,
        grant: ArtifactDestinationGrant,
        filename: str,
        gate: _DeliveryGate,
        exact: bool = False,
    ) -> ArtifactDeliveryReceipt:
        """Copy one artifact in; ``exact`` takes only ``filename`` and the umask."""

        descriptor = -1
        temp_name: str | None = None
        final_name: str | None = None
        published = False
        try:
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            flags |= getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(grant.path, flags)
            opened = os.fstat(descriptor)
            if (
                not stat.S_ISDIR(opened.st_mode)
                or int(opened.st_dev) != grant.device
                or int(opened.st_ino) != grant.inode
            ):
                self._destination_failure(grant, unavailable=False)
            gate.require_active()
            temp_name = f".daita-artifact-{uuid4().hex}.tmp"
            temp_flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0)
            )
            # An exact write is the person's own new file (umask); copies stay 0600.
            temp = os.open(
                temp_name, temp_flags, 0o666 if exact else 0o600, dir_fd=descriptor
            )
            try:
                digest = sha256()
                total = 0
                view = memoryview(payload.content)
                while view:
                    gate.require_active()
                    written = os.write(temp, view[: 1024 * 1024])
                    if written <= 0:
                        raise OSError("artifact delivery write made no progress")
                    digest.update(view[:written])
                    total += written
                    view = view[written:]
                os.fsync(temp)
                if not exact:
                    os.fchmod(temp, 0o600)
                if total != payload.ref.byte_size or (
                    "sha256:" + digest.hexdigest() != payload.ref.sha256
                ):
                    raise OSError("artifact delivery verification mismatch")
            finally:
                os.close(temp)
            assert temp_name is not None
            staged_name = temp_name
            stem, extension = filename.rsplit(".", 1)
            for suffix in range(1 if exact else MAX_COLLISION_SUFFIX + 1):
                candidate = (
                    filename if suffix == 0 else f"{stem} ({suffix}).{extension}"
                )
                try:

                    def publish() -> None:
                        nonlocal final_name, published
                        os.link(
                            staged_name,
                            candidate,
                            src_dir_fd=descriptor,
                            dst_dir_fd=descriptor,
                            follow_symlinks=False,
                        )
                        final_name = candidate
                        published = True

                    gate.publish(publish)
                    break
                except FileExistsError:
                    continue
            if (not published or final_name is None) and exact:
                raise _file_exists(filename, payload.ref.artifact_id)
            if not published or final_name is None:
                raise ArtifactError(
                    "artifact_name_collision",
                    "No collision-free artifact filename is available.",
                    {
                        "artifact_id": payload.ref.artifact_id,
                        "requested_filename": filename,
                    },
                )
            os.unlink(temp_name, dir_fd=descriptor)
            temp_name = None
            _fsync_descriptor(descriptor)
            current = grant.path.lstat()
            if (
                grant.path.is_symlink()
                or int(current.st_dev) != grant.device
                or int(current.st_ino) != grant.inode
            ):
                os.unlink(final_name, dir_fd=descriptor)
                published = False
                self._destination_failure(grant, unavailable=False)
            final_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            final_flags |= getattr(os, "O_NOFOLLOW", 0)
            final = os.open(final_name, final_flags, dir_fd=descriptor)
            try:
                facts = os.fstat(final)
                if not stat.S_ISREG(facts.st_mode):
                    raise OSError("published artifact is not a regular file")
                digest = sha256()
                total = 0
                while True:
                    chunk = os.read(final, 1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    total += len(chunk)
                if total != payload.ref.byte_size or (
                    "sha256:" + digest.hexdigest() != payload.ref.sha256
                ):
                    raise OSError("published artifact verification mismatch")
            finally:
                os.close(final)
            saved = (grant.path / final_name).resolve(strict=True)
            if saved.parent != grant.path:
                raise OSError("published artifact escaped its authorized directory")
            return ArtifactDeliveryReceipt(
                artifact_id=payload.ref.artifact_id,
                destination_id=grant.destination_id,
                filename=final_name,
                saved_path=str(saved),
                byte_size=payload.ref.byte_size,
                sha256=payload.ref.sha256,
                renamed_for_collision=final_name != filename,
                delivered_at=self._clock(),
            )
        except _CancelledBeforePublication:
            raise
        except ArtifactError:
            raise
        except Exception as error:
            failed_after_publication = published
            if published and final_name is not None and descriptor >= 0:
                try:
                    os.unlink(final_name, dir_fd=descriptor)
                    published = False
                except OSError:
                    pass
            raise ArtifactError(
                "artifact_delivery_failed",
                "The artifact could not be delivered.",
                {
                    "artifact_id": payload.ref.artifact_id,
                    "destination_id": grant.destination_id,
                    "stage": "verification" if failed_after_publication else "copy",
                    "artifact_retained": True,
                },
            ) from error
        finally:
            if temp_name is not None and descriptor >= 0:
                try:
                    os.unlink(temp_name, dir_fd=descriptor)
                except OSError:
                    pass
            if descriptor >= 0:
                os.close(descriptor)

    def _system_view(self) -> ArtifactDestination:
        if self._system is None:
            return ArtifactDestination(
                destination_id=SYSTEM_DOWNLOADS_DESTINATION_ID,
                display_name="Downloads",
                kind=ArtifactDestinationKind.SYSTEM_DOWNLOADS,
                authorization=DestinationAuthorization.SYSTEM,
                availability=DestinationAvailability.UNAVAILABLE,
                is_default=self._default_id is None,
            )
        return self._view(self._system, is_default=self._default_id is None)

    def _view(
        self, grant: ArtifactDestinationGrant, *, is_default: bool
    ) -> ArtifactDestination:
        try:
            self._verify_grant(grant)
        except ArtifactError as error:
            availability = (
                DestinationAvailability.REVOKED
                if error.code == "artifact_destination_revoked"
                else DestinationAvailability.UNAVAILABLE
            )
        else:
            availability = DestinationAvailability.AVAILABLE
        return ArtifactDestination(
            destination_id=grant.destination_id,
            display_name=grant.display_name,
            kind=grant.kind,
            authorization=grant.authorization,
            availability=availability,
            is_default=is_default,
        )

    def _next_destination_id(self) -> str:
        destination_id = self._id_factory("destination")
        if (
            not isinstance(destination_id, str)
            or _DESTINATION_ID.fullmatch(destination_id) is None
        ):
            raise ArtifactError(
                "artifact_storage_failed",
                "The destination identity factory returned an invalid identity.",
                {"stage": "destination_identity"},
            )
        return destination_id

    def _require_config(self) -> None:
        if self._config_error is not None:
            raise ArtifactError(
                self._config_error.code,
                self._config_error.message,
                self._config_error.details,
            )

    def _load_config(self) -> None:
        try:
            loaded = _read_delivery_configuration(self._config_path)
            if loaded is None:
                return
            persistent, default_id = loaded
            self._persistent = persistent
            self._default_id = default_id
        except Exception as error:
            raise ArtifactError(
                "artifact_storage_failed",
                "The export-location configuration is invalid.",
                {"stage": "delivery_config"},
            ) from error

    async def _persist_config(self) -> bool:
        """Finish the bounded atomic write and report any late cancellation."""

        worker = asyncio.create_task(asyncio.to_thread(self._write_config))
        cancelled = False
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancelled = True
        worker.result()
        return cancelled

    def _write_config(self) -> None:
        try:
            self._write_config_unchecked()
        except ArtifactError:
            raise
        except Exception as error:
            raise ArtifactError(
                "artifact_storage_failed",
                "The export-location configuration could not be saved.",
                {"stage": "delivery_config"},
            ) from error

    def _write_config_unchecked(self) -> None:
        content = canonical_json(self._config_mapping()).encode("utf-8")
        temporary = self.artifacts.staging / f"delivery-config.{uuid4().hex}.tmp"
        try:
            flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0)
            )
            descriptor = os.open(temporary, flags, 0o600)
            try:
                view = memoryview(content)
                while view:
                    written = os.write(descriptor, view)
                    if written <= 0:
                        raise OSError("delivery config write made no progress")
                    view = view[written:]
                os.fsync(descriptor)
                os.fchmod(descriptor, 0o600)
            finally:
                os.close(descriptor)
            os.replace(temporary, self._config_path)
            _fsync_directory(self._config_path.parent)
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass

    def _config_mapping(self) -> dict[str, object]:
        return {
            "default_destination_id": self._default_id,
            "persistent_destinations": tuple(
                _grant_to_mapping(item)
                for item in sorted(
                    self._persistent.values(), key=lambda grant: grant.destination_id
                )
            ),
        }

    def _config_digest(self) -> str:
        return (
            "sha256:"
            + sha256(canonical_json(self._config_mapping()).encode("utf-8")).hexdigest()
        )


def _read_delivery_configuration(
    path: Path,
) -> tuple[dict[str, ArtifactDestinationGrant], str | None] | None:
    if not path.exists():
        if path.is_symlink():
            raise ValueError("delivery config cannot be a broken symlink")
        return None
    facts = path.lstat()
    if not stat.S_ISREG(facts.st_mode) or path.is_symlink():
        raise ValueError("delivery config is not a regular file")
    if os.name != "nt" and stat.S_IMODE(facts.st_mode) != 0o600:
        raise ValueError("delivery config permissions are invalid")
    content = path.read_bytes()
    if len(content) > _MAX_CONFIG_BYTES:
        raise ValueError("delivery config exceeds its bound")
    raw = json.loads(content.decode("utf-8"))
    if not isinstance(raw, dict) or set(raw) != {
        "default_destination_id",
        "persistent_destinations",
    }:
        raise ValueError("delivery config shape is invalid")
    entries = raw["persistent_destinations"]
    if not isinstance(entries, list) or len(entries) > MAX_PERSISTENT_DESTINATIONS:
        raise ValueError("delivery destination count is invalid")
    persistent: dict[str, ArtifactDestinationGrant] = {}
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("delivery destination entry is invalid")
        grant = _grant_from_mapping(item)
        if grant.destination_id in persistent:
            raise ValueError("delivery destination identity duplicates")
        persistent[grant.destination_id] = grant
    default_id = raw["default_destination_id"]
    if default_id is not None and default_id not in persistent:
        raise ValueError("delivery default is not a persistent destination")
    if content != canonical_json(raw).encode("utf-8"):
        raise ValueError("delivery config is not canonical")
    return persistent, default_id


def validate_delivery_configuration(agent_home: Path) -> None:
    """Validate the current optional export-location document without mutation."""

    if not isinstance(agent_home, Path) or not agent_home.is_absolute():
        raise ValueError("agent home must be an absolute path")
    home = Path(os.path.abspath(os.fspath(agent_home)))
    facts = home.lstat()
    if (
        not stat.S_ISDIR(facts.st_mode)
        or stat.S_ISLNK(facts.st_mode)
        or home.resolve(strict=True) != home
    ):
        raise ValueError("agent home must be an exact directory")
    _read_delivery_configuration(home / "artifacts" / "delivery-config.json")


def _grant_to_mapping(grant: ArtifactDestinationGrant) -> dict[str, object]:
    return {
        "destination_id": grant.destination_id,
        "display_name": grant.display_name,
        "kind": grant.kind.value,
        "authorization": grant.authorization.value,
        "path": str(grant.path),
        "device": grant.device,
        "inode": grant.inode,
        "grant_digest": grant.grant_digest,
        "authorized_at": grant.authorized_at.isoformat().replace("+00:00", "Z"),
    }


def _validate_bound_target(target: LocalBoundFileTarget) -> None:
    target_facts = os.fstat(target.target_descriptor)
    parent_facts = os.fstat(target.parent_descriptor)
    unsafe_special_bits = stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX
    eligible_groups = (
        {os.getegid(), *os.getgroups()} if hasattr(os, "getgroups") else {os.getegid()}
    )
    if (
        not stat.S_ISREG(target_facts.st_mode)
        or not stat.S_ISDIR(parent_facts.st_mode)
        or int(target_facts.st_dev) != target.device
        or int(target_facts.st_ino) != target.inode
        or int(parent_facts.st_dev) != target.parent_device
        or int(parent_facts.st_ino) != target.parent_inode
        or target.device != target.parent_device
        or int(target_facts.st_nlink) != 1
        or int(target_facts.st_uid) != os.geteuid()
        or int(target_facts.st_gid) not in eligible_groups
        or stat.S_IMODE(target_facts.st_mode) & unsafe_special_bits
        or target.flags != 0
        or not _mode_permits_directory_write(parent_facts)
    ):
        raise ArtifactError(
            "artifact_edit_binding_invalid",
            "The bound local target has unsafe identity, ownership, links, or metadata.",
        )
    list_extended_attributes = getattr(os, "listxattr", None)
    if list_extended_attributes is not None:
        try:
            attributes = list_extended_attributes(target.target_descriptor)
        except OSError as error:
            if error.errno not in {errno.ENOTSUP, errno.EOPNOTSUPP}:
                raise ArtifactError(
                    "artifact_edit_binding_invalid",
                    "The bound local target metadata could not be verified.",
                ) from error
        else:
            if set(attributes) - _REPLACEABLE_EXTENDED_ATTRIBUTES:
                raise ArtifactError(
                    "artifact_edit_binding_invalid",
                    "The bound local target has unsupported extended metadata.",
                )


def _mode_permits_directory_write(facts: os.stat_result) -> bool:
    if os.geteuid() == 0:
        return True
    mode = stat.S_IMODE(facts.st_mode)
    if int(facts.st_uid) == os.geteuid():
        return bool(mode & stat.S_IWUSR and mode & stat.S_IXUSR)
    groups = (
        {os.getegid(), *os.getgroups()} if hasattr(os, "getgroups") else {os.getegid()}
    )
    if int(facts.st_gid) in groups:
        return bool(mode & stat.S_IWGRP and mode & stat.S_IXGRP)
    return bool(mode & stat.S_IWOTH and mode & stat.S_IXOTH)


def _verify_staged_bound_file(
    parent_descriptor: int,
    staged_name: str,
    payload: ArtifactPayload,
    target: LocalBoundFileTarget,
) -> None:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(staged_name, flags, dir_fd=parent_descriptor)
    try:
        facts = os.fstat(descriptor)
        if (
            not stat.S_ISREG(facts.st_mode)
            or int(facts.st_nlink) != 1
            or int(facts.st_uid) != target.uid
            or int(facts.st_gid) != target.gid
            or stat.S_IMODE(facts.st_mode) != stat.S_IMODE(target.mode)
        ):
            raise OSError("staged bound replacement metadata mismatch")
        total, digest = _descriptor_content_facts(descriptor)
        if total != payload.ref.byte_size or digest != payload.ref.sha256:
            raise OSError("staged bound replacement content mismatch")
    finally:
        os.close(descriptor)


def _verify_published_bound_file(
    target: LocalBoundFileTarget,
    payload: ArtifactPayload,
) -> str:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(target.filename, flags, dir_fd=target.parent_descriptor)
    try:
        facts = os.fstat(descriptor)
        if (
            not stat.S_ISREG(facts.st_mode)
            or int(facts.st_nlink) != 1
            or int(facts.st_uid) != target.uid
            or int(facts.st_gid) != target.gid
            or stat.S_IMODE(facts.st_mode) != stat.S_IMODE(target.mode)
        ):
            raise OSError("published bound replacement metadata mismatch")
        total, digest = _descriptor_content_facts(descriptor)
        if total != payload.ref.byte_size or digest != payload.ref.sha256:
            raise OSError("published bound replacement content mismatch")
        return physical_revision_for_facts(facts)
    finally:
        os.close(descriptor)


def _descriptor_content_facts(descriptor: int) -> tuple[int, str]:
    digest = sha256()
    total = 0
    offset = 0
    while True:
        chunk = os.pread(descriptor, 1024 * 1024, offset)
        if not chunk:
            break
        digest.update(chunk)
        total += len(chunk)
        offset += len(chunk)
    return total, "sha256:" + digest.hexdigest()


def _bound_receipt(
    payload: ArtifactPayload,
    binding: ArtifactLocalFileBinding,
    *,
    outcome: ArtifactDeliveryOutcome,
    result_revision: str | None,
    failure_code: str | None,
    clock: Callable[[], datetime],
) -> ArtifactDeliveryReceipt:
    filename = binding.relative_path.rsplit("/", 1)[-1]
    return ArtifactDeliveryReceipt(
        artifact_id=payload.ref.artifact_id,
        destination_id=BOUND_FILE_DESTINATION_ID,
        filename=filename,
        saved_path=binding.relative_path,
        byte_size=payload.ref.byte_size,
        sha256=payload.ref.sha256,
        renamed_for_collision=False,
        delivered_at=clock(),
        mode=ArtifactDeliveryMode.REPLACE_BOUND_FILE,
        outcome=outcome,
        workspace_id=binding.workspace_id,
        relative_path=binding.relative_path,
        prior_physical_revision=binding.original_physical_revision,
        result_physical_revision=result_revision,
        failure_code=failure_code,
    )


def _safe_relative_display(value: str) -> str:
    import unicodedata

    projected = "".join(
        character
        for character in value
        if character.isprintable()
        and unicodedata.category(character) not in {"Cc", "Cf", "Cs"}
    )
    return projected[:512] or "local file"


def _grant_from_mapping(value: Mapping[str, object]) -> ArtifactDestinationGrant:
    if set(value) != {
        "destination_id",
        "display_name",
        "kind",
        "authorization",
        "path",
        "device",
        "inode",
        "grant_digest",
        "authorized_at",
    }:
        raise ValueError("persistent destination grant shape is invalid")
    destination_id = value.get("destination_id")
    display_name = value.get("display_name")
    raw_kind = value.get("kind")
    raw_authorization = value.get("authorization")
    raw_path = value.get("path")
    grant_digest = value.get("grant_digest")
    authorized_at = value.get("authorized_at")
    if not all(
        isinstance(item, str)
        for item in (
            destination_id,
            display_name,
            raw_kind,
            raw_authorization,
            raw_path,
            grant_digest,
            authorized_at,
        )
    ):
        raise ValueError("persistent destination grant values are invalid")
    assert isinstance(destination_id, str)
    assert isinstance(display_name, str)
    assert isinstance(raw_kind, str)
    assert isinstance(raw_authorization, str)
    assert isinstance(raw_path, str)
    assert isinstance(grant_digest, str)
    assert isinstance(authorized_at, str)
    if not authorized_at.endswith("Z"):
        raise ValueError("destination authorized_at is invalid")
    moment = datetime.fromisoformat(authorized_at[:-1] + "+00:00")
    offset = moment.utcoffset()
    if (
        offset is None
        or offset.total_seconds() != 0
        or moment.isoformat().replace("+00:00", "Z") != authorized_at
    ):
        raise ValueError("destination authorized_at is not UTC")
    raw_device = value.get("device")
    raw_inode = value.get("inode")
    if (
        type(raw_device) is not int
        or type(raw_inode) is not int
        or raw_device < 0
        or raw_inode < 0
    ):
        raise ValueError("persistent destination identity is invalid")
    path = Path(raw_path)
    grant = ArtifactDestinationGrant(
        destination_id=destination_id,
        display_name=display_name,
        kind=ArtifactDestinationKind(raw_kind),
        authorization=DestinationAuthorization(raw_authorization),
        path=path,
        device=raw_device,
        inode=raw_inode,
        grant_digest=grant_digest,
        authorized_at=moment,
    )
    expected_digest = (
        "sha256:"
        + sha256(
            canonical_json(
                {
                    "destination_id": grant.destination_id,
                    "path": str(grant.path),
                    "identity": {"device": grant.device, "inode": grant.inode},
                    "authorization": grant.authorization.value,
                    "run_id": None,
                }
            ).encode("utf-8")
        ).hexdigest()
    )
    if (
        _DESTINATION_ID.fullmatch(grant.destination_id) is None
        or grant.authorization is not DestinationAuthorization.PERSISTENT
        or grant.kind is not ArtifactDestinationKind.LOCAL_DIRECTORY
        or not grant.path.is_absolute()
        or os.path.normpath(raw_path) != raw_path
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", grant.grant_digest)
        or grant.grant_digest != expected_digest
    ):
        raise ValueError("persistent destination grant is invalid")
    ArtifactDestination(
        destination_id=grant.destination_id,
        display_name=grant.display_name,
        kind=grant.kind,
        authorization=grant.authorization,
        availability=DestinationAvailability.AVAILABLE,
        is_default=False,
    )
    return grant


def _file_exists(filename: str, artifact_id: str | None = None) -> ArtifactError:
    return ArtifactError(
        "file_exists",
        "A file with this name already exists; pass overwrite=true to replace it.",
        {
            "requested_filename": filename,
            **({} if artifact_id is None else {"artifact_id": artifact_id}),
        },
    )


def _retained_artifact_error(error: ArtifactError, artifact_id: str) -> ArtifactError:
    details = error.details.to_dict()
    details.setdefault("artifact_id", artifact_id)
    details.setdefault("artifact_retained", True)
    return ArtifactError(error.code, error.message, details)


def _display_name(path: Path) -> str:
    candidate = path.name or path.anchor or "Authorized folder"
    projected = "".join(
        character
        for character in candidate
        if character.isprintable() and not _unsafe_display_character(character)
    )[:80]
    return projected or "Authorized folder"


def _unsafe_display_character(value: str) -> bool:
    import unicodedata

    return unicodedata.category(value) in {"Cc", "Cf", "Cs"}


def _fsync_descriptor(descriptor: int) -> None:
    if os.name != "nt":
        os.fsync(descriptor)


def _fsync_directory(path: Path) -> None:
    if os.name == "nt" or not hasattr(os, "O_DIRECTORY"):
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = [
    "ArtifactDestinationGrant",
    "DeliverySourceReader",
    "LocalArtifactDelivery",
    "resolve_os_downloads_directory",
    "validate_delivery_configuration",
]
