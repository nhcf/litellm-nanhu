from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, Self
from uuid import NAMESPACE_URL, uuid5

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from litellm._logging import verbose_proxy_logger
from litellm.constants import LITELLM_PROXY_ADMIN_NAME, LITELLM_PROXY_MASTER_KEY_ALIAS, MINIMUM_CUSTOM_KEY_LENGTH
from litellm.proxy._types import GenerateKeyRequest, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import cache_key_object, get_key_object
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

if TYPE_CHECKING:
    from opentelemetry.trace import Span

    from litellm.proxy.utils import PrismaClient, ProxyLogging

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
YUNGUAN_SK_SYNC_ACTOR: Final = "sk-sync-job"


def hash_token(token: str) -> str:
    import hashlib

    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class YunguanAuthConfig:
    base_url: str
    auth_path: str = "/apis/control-zjic/projectSk/check"
    timeout: float = 10.0

    @classmethod
    def from_general_settings(cls, general_settings: Mapping[str, object]) -> Self | None:
        if general_settings.get("enable_yunguan_auth") is not True:
            return None
        base_url: Final = general_settings.get("yunguan_base_url")
        if not isinstance(base_url, str) or not base_url:
            verbose_proxy_logger.warning("运管认证已启用但 yunguan_base_url 未配置")
            return None
        auth_path: Final = general_settings.get("yunguan_auth_path", cls.auth_path)
        timeout: Final = general_settings.get("yunguan_timeout", cls.timeout)
        if not isinstance(auth_path, str) or not isinstance(timeout, (int, float)):
            verbose_proxy_logger.warning("运管认证配置格式无效")
            return None
        return cls(base_url=base_url, auth_path=auth_path, timeout=float(timeout))


class YunguanAuthResponse(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)

    sk: str
    token_total: float = Field(validation_alias="tokenTotal")
    expire_time: datetime | None = Field(default=None, validation_alias="expireTime")
    project_sk_id: int = Field(validation_alias="projectSkId")
    sk_type: str = Field(validation_alias="skType")
    project_id: str = Field(validation_alias="projectId")
    quota_used: float = Field(validation_alias="quotaUsed")
    free_model: bool = Field(validation_alias="freeModel")
    success: bool = True

    @field_validator("expire_time", mode="before")
    @classmethod
    def parse_expire_time(cls, value: object) -> object:
        if value is None or value == "":
            return None
        if isinstance(value, datetime):
            return value
        if not isinstance(value, str):
            return None
        try:
            parsed: Final = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)

    @classmethod
    def from_api_response(cls, data: Mapping[str, object]) -> tuple[Self | None, str | None]:
        if data.get("code") != "200" or data.get("success") is not True:
            code: Final = data.get("code", "UNKNOWN_ERROR")
            verbose_proxy_logger.warning(f"运管认证失败: {data.get('message', '未知错误')}, code={code}")
            return None, str(code)
        result_data: Final = data.get("data")
        if not isinstance(result_data, Mapping) or not result_data:
            return None, "YUNGUAN_NO_DATA"
        try:
            return cls.model_validate(result_data), None
        except ValidationError:
            verbose_proxy_logger.warning("运管认证响应字段格式无效")
            return None, "YUNGUAN_INVALID_DATA"


async def verify_sk_with_yunguan(
    sk: str,
    model_name: str | None,
    config: YunguanAuthConfig,
) -> tuple[YunguanAuthResponse | None, str | None]:
    url: Final = f"{config.base_url.rstrip('/')}{config.auth_path}"
    params: Final = {"sk": sk, **({"modelCode": model_name} if model_name else {})}
    sk_preview: Final = sk[:8] + "..." if len(sk) > 8 else sk
    verbose_proxy_logger.info(f"调用运管接口认证: url={url}, sk={sk_preview}, model={model_name}")

    async with httpx.AsyncClient(timeout=config.timeout) as client:
        try:
            response: Final = await client.get(
                url,
                params=params,
                headers={"Content-Type": "application/json", "Accept": "*/*"},
            )
            verbose_proxy_logger.debug(f"运管接口响应: status={response.status_code}, url={url}")
            try:
                data: Final = _JSON_OBJECT.validate_python(response.json())
                verbose_proxy_logger.debug(f"运管接口响应内容: code={data.get('code')}, success={data.get('success')}")
                error_code: Final = data.get("code")
                if error_code is not None and error_code != "200":
                    verbose_proxy_logger.warning(f"运管认证业务失败: code={error_code}, message={data.get('message')}")
                    return None, str(error_code)
                return YunguanAuthResponse.from_api_response(data)
            except (ValueError, TypeError) as json_error:
                verbose_proxy_logger.error(f"运管接口响应解析失败: status={response.status_code}, error={json_error}")
                return None, "YUNGUAN_PARSE_ERROR"
        except httpx.TimeoutException:
            verbose_proxy_logger.error(f"运管接口超时: url={url}, timeout={config.timeout}s")
            return None, "YUNGUAN_TIMEOUT"
        except httpx.HTTPError as e:
            verbose_proxy_logger.error(f"运管接口 HTTP 错误: {e}")
            return None, "YUNGUAN_HTTP_ERROR"
        except Exception as e:  # noqa: BLE001  # transport implementations can raise arbitrary exceptions
            verbose_proxy_logger.error(f"运管接口异常: {e}")
            return None, "YUNGUAN_EXCEPTION"


@dataclass(frozen=True)
class YunguanTeamMetadata:
    sk_type: str
    project_sk_id: int | None = None


async def get_or_create_team_for_yunguan(
    project_id: str,
    yunguan_response: YunguanAuthResponse | YunguanTeamMetadata,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None = None,
) -> str:
    cache_key: Final = f"yunguan_project_team:{project_id}"
    cached_team_id: Final = await user_api_key_cache.async_get_cache(cache_key)  # pyright: ignore[reportAny]  # cache values use runtime types
    if isinstance(cached_team_id, str) and cached_team_id:
        verbose_proxy_logger.info(f"命中运管 Team 缓存: project={project_id}, team={cached_team_id}")
        return cached_team_id

    existing_team: Final = await prisma_client.db.litellm_teamtable.find_first(  # pyright: ignore[reportAny]  # Prisma generated methods are dynamically typed
        where={"team_alias": project_id}
    )
    if existing_team is not None:
        existing_team_id: Final = str(existing_team.team_id)  # pyright: ignore[reportAny]  # Prisma rows are dynamically typed
        await user_api_key_cache.async_set_cache(cache_key, existing_team_id)
        verbose_proxy_logger.info(f"查找到现有 Team: project={project_id}, team={existing_team_id}")
        return existing_team_id

    new_team_id: Final = str(uuid5(NAMESPACE_URL, f"https://litellm.ai/yunguan/team/{project_id}"))
    team_data: Final = prisma_client.jsonify_team_object(
        db_data={
            "team_id": new_team_id,
            "team_alias": project_id,
            "models": [],
            "blocked": False,
            "metadata": {
                "yunguan_project_id": project_id,
                "yunguan_source": True,
                **(
                    {"yunguan_project_sk_id": yunguan_response.project_sk_id}
                    if yunguan_response.project_sk_id is not None
                    else {}
                ),
                "yunguan_sk_type": yunguan_response.sk_type,
            },
        }
    )
    verbose_proxy_logger.info(f"创建运管 Team: project={project_id}, team_id={new_team_id}")

    try:
        team_row: Final = await prisma_client.db.litellm_teamtable.create(data=team_data)  # pyright: ignore[reportAny]  # Prisma generated methods are dynamically typed
    except Exception as e:  # noqa: BLE001  # Prisma drivers expose different exception classes for uniqueness conflicts
        error_str: Final = str(e)
        if "Unique constraint" in error_str or "already exists" in error_str.lower():
            verbose_proxy_logger.warning(f"Team 创建冲突，重新查找: project={project_id}, error={e}")
            conflict_team: Final = await prisma_client.db.litellm_teamtable.find_first(  # pyright: ignore[reportAny]  # Prisma generated methods are dynamically typed
                where={"team_alias": project_id}
            )
            if conflict_team is not None:
                conflict_team_id: Final = str(conflict_team.team_id)  # pyright: ignore[reportAny]  # Prisma rows are dynamically typed
                await user_api_key_cache.async_set_cache(cache_key, conflict_team_id)
                return conflict_team_id
        verbose_proxy_logger.error(f"创建运管 Team 失败: project={project_id}, error={e}")
        raise

    created_team_id: Final = str(team_row.team_id)  # pyright: ignore[reportAny]  # Prisma rows are dynamically typed
    await user_api_key_cache.async_set_cache(cache_key, created_team_id)
    verbose_proxy_logger.info(f"运管 Team 创建成功: project={project_id}, team_id={created_team_id}")
    return created_team_id


@dataclass(frozen=True)
class YunguanControllerKeyRegistration:
    project_id: str
    team_id: str
    token_hash: str

    async def already_registered(self, prisma_client: PrismaClient) -> bool:
        row: Final = await prisma_client.db.litellm_verificationtoken.find_unique(
            where={"token": self.token_hash},
        )
        if row is None:
            return False
        metadata: Final = row.metadata
        if (
            row.team_id != self.team_id
            or not isinstance(metadata, Mapping)
            or metadata.get("yunguan_sk") is not True
            or metadata.get("yunguan_project_id") != self.project_id
        ):
            raise HTTPException(status_code=409, detail="Key already exists with a different Yunguan project or Team")
        return True


async def prepare_yunguan_controller_key(
    data: GenerateKeyRequest,
    actor: UserAPIKeyAuth,
    general_settings: Mapping[str, object],
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> YunguanControllerKeyRegistration:
    if actor.user_role != LitellmUserRoles.PROXY_ADMIN or actor.api_key != LITELLM_PROXY_MASTER_KEY_ALIAS:
        raise HTTPException(status_code=403, detail="Yunguan controller key sync requires the master key")
    if general_settings.get("enable_yunguan_auth") is not True:
        raise HTTPException(status_code=403, detail="Yunguan authentication is disabled")

    key: Final = data.key
    metadata: Final = _JSON_OBJECT.validate_python(data.metadata or {})
    project_id: Final = metadata.get("yunguan_project_id")
    sk_type: Final = metadata.get("yunguan_sk_type")
    if (
        not isinstance(key, str)
        or not key.startswith("sk-")
        or len(key) < MINIMUM_CUSTOM_KEY_LENGTH
        or metadata.get("yunguan_sk") is not True
        or not isinstance(project_id, str)
        or not project_id.strip()
    ):
        raise HTTPException(status_code=400, detail="Yunguan sync requires a valid SK and project ID")

    team_id: Final = await get_or_create_team_for_yunguan(
        project_id=project_id,
        yunguan_response=YunguanTeamMetadata(sk_type=sk_type if isinstance(sk_type, str) else ""),
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=None,
    )
    if data.team_id is not None and data.team_id != team_id:
        raise HTTPException(status_code=409, detail="Requested Team does not match the Yunguan project")
    return YunguanControllerKeyRegistration(project_id, team_id, hash_token(key))


async def create_or_get_key_for_yunguan(
    sk: str,
    team_id: str,
    project_id: str,
    yunguan_response: YunguanAuthResponse,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None = None,
    parent_otel_span: Span | None = None,
) -> UserAPIKeyAuth | None:
    sk_hash: Final = hash_token(sk)
    try:
        existing_key: Final = await get_key_object(
            hashed_token=sk_hash,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception:  # noqa: BLE001  # legacy get_key_object uses different exceptions for cache and DB misses
        verbose_proxy_logger.info(f"运管 Key 不存在，创建新 Key: {sk[:8]}..., team={team_id}")
    else:
        verbose_proxy_logger.info(f"查找到现有运管 Key: {sk[:8]}..., team={team_id}")
        existing_key.parent_otel_span = parent_otel_span
        return existing_key

    key_alias: Final = sk
    metadata: Final[dict[str, object]] = {  # mutable-ok: Prisma and UserAPIKeyAuth require dict payloads
        "yunguan_sk": True,
        "yunguan_project_id": project_id,
        "yunguan_sk_type": yunguan_response.sk_type,
        "yunguan_project_sk_id": yunguan_response.project_sk_id,
    }
    key_data: Final[dict[str, object]] = {  # mutable-ok: Prisma requires a dict payload with an optional expiry
        "token": sk_hash,
        "key_alias": key_alias,
        "user_id": LITELLM_PROXY_ADMIN_NAME,
        "team_id": team_id,
        "models": [],
        "max_budget": None,
        "blocked": False,
        "metadata": metadata,
        **({"expires": yunguan_response.expire_time} if yunguan_response.expire_time else {}),
    }
    db_key_data: Final = prisma_client.jsonify_object(data=key_data)

    try:
        await prisma_client.db.litellm_verificationtoken.create(data=db_key_data)  # pyright: ignore[reportAny]  # Prisma generated methods are dynamically typed
    except Exception as e:  # noqa: BLE001  # Prisma drivers expose different exception classes for uniqueness conflicts
        error_str: Final = str(e)
        if "Unique constraint" in error_str and "token" in error_str:
            verbose_proxy_logger.warning(f"Key 创建冲突，重新查找: sk={sk[:8]}..., error={e}")
            try:
                conflict_key: Final = await get_key_object(
                    hashed_token=sk_hash,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    parent_otel_span=parent_otel_span,
                    proxy_logging_obj=proxy_logging_obj,
                )
            except Exception as lookup_error:  # noqa: BLE001  # preserve the original key-creation failure contract
                verbose_proxy_logger.error(f"重新查找 Key 失败: {lookup_error}")
                return None
            else:
                conflict_key.parent_otel_span = parent_otel_span
                return conflict_key
        verbose_proxy_logger.error(f"创建运管 Key 失败: sk={sk[:8]}..., error={e}")
        return None

    verbose_proxy_logger.info(f"运管 Key 创建成功: sk={sk[:8]}..., team={team_id}")
    user_api_key_auth: Final = UserAPIKeyAuth(
        api_key=sk_hash,
        token=sk_hash,
        key_alias=key_alias,
        user_id=LITELLM_PROXY_ADMIN_NAME,
        team_id=team_id,
        team_alias=project_id,
        models=[],
        user_role=LitellmUserRoles.INTERNAL_USER,
        blocked=False,
        max_budget=None,
        metadata=metadata,
        expires=yunguan_response.expire_time,
        parent_otel_span=parent_otel_span,
    )
    await cache_key_object(
        hashed_token=sk_hash,
        user_api_key_obj=user_api_key_auth,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    return user_api_key_auth


async def yunguan_auth_fallback(
    api_key: str,
    model: str | Sequence[str] | None,
    general_settings: Mapping[str, object],
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None = None,
    parent_otel_span: Span | None = None,
) -> tuple[UserAPIKeyAuth | None, str | None]:
    config: Final = YunguanAuthConfig.from_general_settings(general_settings)
    if config is None:
        verbose_proxy_logger.warning("运管配置未启用或无效")
        return None, "YUNGUAN_NOT_ENABLED"
    if prisma_client is None:
        verbose_proxy_logger.warning("prisma_client 为 None，无法继续运管认证")
        return None, "YUNGUAN_NO_DB"

    model_name: Final = model if isinstance(model, str) else model[0] if model else None
    verbose_proxy_logger.info(f"调用运管接口: sk={api_key[:8]}..., model={model_name}")
    yunguan_response, yunguan_error_code = await verify_sk_with_yunguan(
        sk=api_key,
        model_name=model_name,
        config=config,
    )
    if yunguan_response is None:
        verbose_proxy_logger.warning(f"运管接口返回 None (认证失败), error_code={yunguan_error_code}")
        return None, yunguan_error_code

    project_id: Final = yunguan_response.project_id
    if not project_id:
        verbose_proxy_logger.warning("运管认证返回的数据中没有 projectId")
        return None, "YUNGUAN_NO_PROJECT_ID"
    verbose_proxy_logger.info(
        f"运管认证通过: sk={api_key[:8]}..., project={project_id}, "
        f"quota_used={yunguan_response.quota_used}, token_total={yunguan_response.token_total}"
    )

    try:
        team_id: Final = await get_or_create_team_for_yunguan(
            project_id=project_id,
            yunguan_response=yunguan_response,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception as e:  # noqa: BLE001  # Prisma drivers expose different exception classes for connection and write failures
        verbose_proxy_logger.error(f"获取/创建运管 Team 失败: {e}")
        return None, "YUNGUAN_TEAM_ERROR"

    user_api_key_auth: Final = await create_or_get_key_for_yunguan(
        sk=api_key,
        team_id=team_id,
        project_id=project_id,
        yunguan_response=yunguan_response,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        parent_otel_span=parent_otel_span,
    )
    if user_api_key_auth is None:
        return None, "YUNGUAN_KEY_ERROR"
    return user_api_key_auth, None
