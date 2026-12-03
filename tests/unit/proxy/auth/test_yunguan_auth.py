"""
单元测试: 运管认证模块

覆盖 yunguan_auth.py 中的核心函数:
- hash_token
- YunguanAuthConfig.from_general_settings
- YunguanAuthResponse.from_api_response
- verify_sk_with_yunguan (mock httpx)
- get_or_create_team_for_yunguan
- create_or_get_key_for_yunguan
- yunguan_auth_fallback (编排集成)
"""

import hashlib
from contextlib import contextmanager
from datetime import timezone
from types import SimpleNamespace
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException, Request

from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.proxy._types import GenerateKeyRequest, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.yunguan_auth import (
    YunguanAuthConfig,
    YunguanAuthResponse,
    YunguanControllerKeyRegistration,
    create_or_get_key_for_yunguan,
    get_or_create_team_for_yunguan,
    hash_token,
    prepare_yunguan_controller_key,
    verify_sk_with_yunguan,
    yunguan_auth_fallback,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

# ── Fixtures ──────────────────────────────────────────────────


@pytest.fixture
def valid_config() -> YunguanAuthConfig:
    return YunguanAuthConfig(
        base_url="https://zjic.zhejianglab.com",
        auth_path="/apis/control-zjic/projectSk/check",
        timeout=5.0,
    )


@pytest.fixture
def valid_api_response_data() -> dict[str, Any]:
    return {
        "code": "200",
        "message": "成功",
        "data": {
            "sk": "sk-test12345678",
            "tokenTotal": 2.00002e14,
            "expireTime": "2026-06-30T15:59:59.000+00:00",
            "projectSkId": 283,
            "skType": "PROJECT_CUSTOM",
            "projectId": "pr-1228421016223940608",
            "quotaUsed": 1563,
            "freeModel": False,
        },
        "success": True,
    }


@pytest.fixture
def valid_yunguan_response(valid_api_response_data) -> YunguanAuthResponse:
    resp, _ = YunguanAuthResponse.from_api_response(valid_api_response_data)
    assert resp is not None
    return resp


@pytest.fixture
def mock_prisma_client():
    client = MagicMock()
    client.db = MagicMock()
    client.db.litellm_teamtable = MagicMock()
    client.db.litellm_verificationtoken = MagicMock()
    client.jsonify_team_object = MagicMock(side_effect=lambda db_data: db_data)
    client.jsonify_object = MagicMock(side_effect=lambda data: data)
    return client


@pytest.fixture
def mock_user_api_key_cache():
    cache = MagicMock(spec=UserApiKeyCache)
    cache.async_get_cache = AsyncMock(return_value=None)
    cache.async_set_cache = AsyncMock()
    return cache


# ── hash_token ────────────────────────────────────────────────


class TestHashToken:
    def test_should_produce_sha256_hex(self):
        result = hash_token("sk-test123")
        expected = hashlib.sha256(b"sk-test123").hexdigest()
        assert result == expected

    def test_should_be_deterministic(self):
        assert hash_token("abc") == hash_token("abc")

    def test_should_differ_for_different_inputs(self):
        assert hash_token("abc") != hash_token("def")


# ── YunguanAuthConfig.from_general_settings ───────────────────


class TestYunguanAuthConfig:
    def test_should_return_none_when_not_enabled(self):
        assert YunguanAuthConfig.from_general_settings({"enable_yunguan_auth": False}) is None

    def test_should_return_none_when_enabled_but_no_base_url(self):
        assert YunguanAuthConfig.from_general_settings({"enable_yunguan_auth": True}) is None

    def test_should_use_defaults_when_not_specified(self):
        cfg = YunguanAuthConfig.from_general_settings(
            {
                "enable_yunguan_auth": True,
                "yunguan_base_url": "https://example.com",
            }
        )
        assert cfg is not None
        assert cfg.base_url == "https://example.com"
        assert cfg.auth_path == "/apis/control-zjic/projectSk/check"
        assert cfg.timeout == 10.0

    def test_should_use_custom_settings(self):
        cfg = YunguanAuthConfig.from_general_settings(
            {
                "enable_yunguan_auth": True,
                "yunguan_base_url": "https://custom.example.com",
                "yunguan_auth_path": "/custom/check",
                "yunguan_timeout": 3.0,
            }
        )
        assert cfg is not None
        assert cfg.base_url == "https://custom.example.com"
        assert cfg.auth_path == "/custom/check"
        assert cfg.timeout == 3.0

    def test_should_return_none_when_key_missing(self):
        assert YunguanAuthConfig.from_general_settings({}) is None


# ── YunguanAuthResponse.from_api_response ─────────────────────


class TestYunguanAuthResponse:
    def test_should_parse_success_response(self, valid_api_response_data):
        resp, error = YunguanAuthResponse.from_api_response(valid_api_response_data)
        assert error is None
        assert resp is not None
        assert resp.sk == "sk-test12345678"
        assert resp.token_total == 2.00002e14
        assert resp.project_id == "pr-1228421016223940608"
        assert resp.project_sk_id == 283
        assert resp.sk_type == "PROJECT_CUSTOM"
        assert resp.quota_used == 1563
        assert resp.free_model is False
        # 过期时间解析
        assert resp.expire_time is not None
        assert resp.expire_time.tzinfo == timezone.utc
        assert resp.expire_time.year == 2026

    def test_should_return_error_for_failed_response(self):
        data = {"code": "PROJECT_SK_NOT_EXIST", "message": "SK不存在", "success": False}
        resp, error = YunguanAuthResponse.from_api_response(data)
        assert resp is None
        assert error == "PROJECT_SK_NOT_EXIST"

    def test_should_return_error_when_code_not_200(self):
        data = {"code": "500", "message": "服务器错误", "success": False}
        resp, error = YunguanAuthResponse.from_api_response(data)
        assert resp is None
        assert error == "500"

    def test_should_return_error_when_success_false(self):
        data = {"code": "200", "message": "成功", "success": False}
        resp, error = YunguanAuthResponse.from_api_response(data)
        assert resp is None

    def test_should_handle_missing_data_field(self):
        resp, error = YunguanAuthResponse.from_api_response({"code": "200", "success": True})
        assert resp is None
        assert error == "YUNGUAN_NO_DATA"

    def test_should_handle_malformed_expire_time(self):
        data = {
            "code": "200",
            "success": True,
            "data": {
                "sk": "sk-test",
                "tokenTotal": 100,
                "expireTime": "not-a-date",
                "projectSkId": 1,
                "skType": "T",
                "projectId": "pr",
                "quotaUsed": 0,
                "freeModel": False,
            },
        }
        resp, error = YunguanAuthResponse.from_api_response(data)
        assert error is None
        assert resp is not None
        assert resp.expire_time is None  # 解析失败 -> None


# ── verify_sk_with_yunguan ────────────────────────────────────


class TestVerifySkWithYunguan:
    async def _mock_httpx(self, return_value=None, side_effect=None):
        mock_resp = MagicMock(spec=httpx.Response) if return_value else None
        if mock_resp is not None:
            mock_resp.status_code = 200
            mock_resp.json.return_value = return_value

        class _Ctx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

        ctx = _Ctx()
        ctx.get = AsyncMock(return_value=mock_resp, side_effect=side_effect)
        return ctx

    @pytest.mark.asyncio
    async def test_should_return_response_on_success(self, valid_config, valid_api_response_data):
        ctx = await self._mock_httpx(return_value=valid_api_response_data)
        with patch("httpx.AsyncClient", return_value=ctx):
            resp, error = await verify_sk_with_yunguan("sk-test12345678", "test-model", valid_config)
        assert error is None
        assert resp is not None
        assert resp.project_id == "pr-1228421016223940608"

    @pytest.mark.asyncio
    async def test_should_return_error_on_timeout(self, valid_config):
        ctx = await self._mock_httpx(side_effect=httpx.TimeoutException("timeout"))
        with patch("httpx.AsyncClient", return_value=ctx):
            resp, error = await verify_sk_with_yunguan("sk-test", None, valid_config)
        assert resp is None
        assert error == "YUNGUAN_TIMEOUT"

    @pytest.mark.asyncio
    async def test_should_return_error_on_exception(self, valid_config):
        ctx = await self._mock_httpx(side_effect=RuntimeError("unexpected"))
        with patch("httpx.AsyncClient", return_value=ctx):
            resp, error = await verify_sk_with_yunguan("sk-test", None, valid_config)
        assert resp is None
        assert error == "YUNGUAN_EXCEPTION"

    @pytest.mark.asyncio
    async def test_should_return_business_error_code(self, valid_config):
        error_data = {"code": "PROJECT_SK_NOT_EXIST", "message": "SK不存在", "success": False}
        ctx = await self._mock_httpx(return_value=error_data)
        with patch("httpx.AsyncClient", return_value=ctx):
            resp, error = await verify_sk_with_yunguan("sk-test", None, valid_config)
        assert resp is None
        assert error == "PROJECT_SK_NOT_EXIST"

    @pytest.mark.asyncio
    async def test_should_pass_model_code_param(self, valid_config):
        """验证 model_name 正确传递为 modelCode 查询参数"""
        data = {
            "code": "200",
            "success": True,
            "data": {
                "sk": "s",
                "tokenTotal": 1,
                "expireTime": None,
                "projectSkId": 1,
                "skType": "T",
                "projectId": "p",
                "quotaUsed": 0,
                "freeModel": False,
            },
        }
        ctx = await self._mock_httpx(return_value=data)
        with patch("httpx.AsyncClient", return_value=ctx):
            await verify_sk_with_yunguan("sk-test", "Qwen3-Coder-Next-FP8", valid_config)
        assert ctx.get.call_args is not None
        assert ctx.get.call_args.kwargs["params"]["modelCode"] == "Qwen3-Coder-Next-FP8"

    @pytest.mark.asyncio
    async def test_should_handle_json_parse_error(self, valid_config):
        mock_resp = MagicMock(spec=httpx.Response)
        mock_resp.status_code = 200
        mock_resp.json.side_effect = ValueError("bad json")

        class _Ctx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

        ctx = _Ctx()
        ctx.get = AsyncMock(return_value=mock_resp)
        with patch("httpx.AsyncClient", return_value=ctx):
            resp, error = await verify_sk_with_yunguan("sk-test", None, valid_config)
        assert resp is None
        assert error == "YUNGUAN_PARSE_ERROR"


# ── get_or_create_team_for_yunguan ────────────────────────────


class TestGetOrCreateTeamForYunguan:
    @pytest.mark.asyncio
    async def test_should_return_cached_team(self, mock_prisma_client, mock_user_api_key_cache, valid_yunguan_response):
        mock_user_api_key_cache.async_get_cache.return_value = "cached-uuid"
        team_id = await get_or_create_team_for_yunguan(
            "pr-test", valid_yunguan_response, mock_prisma_client, mock_user_api_key_cache
        )
        assert team_id == "cached-uuid"
        mock_prisma_client.db.litellm_teamtable.find_first.assert_not_called()

    @pytest.mark.asyncio
    async def test_should_return_db_team(self, mock_prisma_client, mock_user_api_key_cache, valid_yunguan_response):
        mock_user_api_key_cache.async_get_cache.return_value = None
        mock_team = MagicMock(team_id="db-uuid")
        mock_prisma_client.db.litellm_teamtable.find_first = AsyncMock(return_value=mock_team)
        team_id = await get_or_create_team_for_yunguan(
            "pr-test", valid_yunguan_response, mock_prisma_client, mock_user_api_key_cache
        )
        assert team_id == "db-uuid"
        mock_user_api_key_cache.async_set_cache.assert_called_once()

    @pytest.mark.asyncio
    async def test_should_create_new_team(self, mock_prisma_client, mock_user_api_key_cache, valid_yunguan_response):
        mock_user_api_key_cache.async_get_cache.return_value = None
        mock_prisma_client.db.litellm_teamtable.find_first = AsyncMock(return_value=None)
        mock_team = MagicMock(team_id="new-uuid")
        mock_prisma_client.db.litellm_teamtable.create = AsyncMock(return_value=mock_team)

        team_id = await get_or_create_team_for_yunguan(
            "pr-new", valid_yunguan_response, mock_prisma_client, mock_user_api_key_cache
        )
        assert team_id == "new-uuid"
        create_call = mock_prisma_client.db.litellm_teamtable.create.call_args
        data = create_call.kwargs.get("data", create_call.args[0] if create_call.args else {})
        assert data.get("team_alias") == "pr-new"
        assert data.get("models") == []

    @pytest.mark.asyncio
    async def test_should_handle_concurrent_creation_conflict(
        self, mock_prisma_client, mock_user_api_key_cache, valid_yunguan_response
    ):
        mock_user_api_key_cache.async_get_cache.return_value = None
        mock_prisma_client.db.litellm_teamtable.find_first = AsyncMock(return_value=None)
        mock_prisma_client.db.litellm_teamtable.create = AsyncMock(side_effect=Exception("Unique constraint failed"))
        mock_team = MagicMock(team_id="retry-uuid")
        mock_prisma_client.db.litellm_teamtable.find_first = AsyncMock(return_value=mock_team)

        team_id = await get_or_create_team_for_yunguan(
            "pr-test", valid_yunguan_response, mock_prisma_client, mock_user_api_key_cache
        )
        assert team_id == "retry-uuid"

    @pytest.mark.asyncio
    async def test_should_raise_on_unknown_create_error(
        self, mock_prisma_client, mock_user_api_key_cache, valid_yunguan_response
    ):
        mock_user_api_key_cache.async_get_cache.return_value = None
        mock_prisma_client.db.litellm_teamtable.find_first = AsyncMock(return_value=None)
        mock_prisma_client.db.litellm_teamtable.create = AsyncMock(side_effect=RuntimeError("db down"))
        with pytest.raises(RuntimeError, match="db down"):
            await get_or_create_team_for_yunguan(
                "pr-test", valid_yunguan_response, mock_prisma_client, mock_user_api_key_cache
            )


# ── create_or_get_key_for_yunguan ─────────────────────────────


class TestCreateOrGetKeyForYunguan:
    @pytest.mark.asyncio
    async def test_should_return_existing_key(
        self, mock_prisma_client, mock_user_api_key_cache, valid_yunguan_response
    ):
        existing = UserAPIKeyAuth(
            api_key=hash_token("sk-x"),
            token=hash_token("sk-x"),
            key_alias="sk-x",
            user_id="admin",
            team_id="t1",
            user_role=LitellmUserRoles.INTERNAL_USER,
        )
        with patch("litellm.proxy.auth.yunguan_auth.get_key_object", AsyncMock(return_value=existing)):
            result = await create_or_get_key_for_yunguan(
                "sk-x", "t1", "pr", valid_yunguan_response, mock_prisma_client, mock_user_api_key_cache
            )
            assert result is not None
            assert result.api_key == hash_token("sk-x")

    @pytest.mark.asyncio
    async def test_should_create_new_key(self, mock_prisma_client, mock_user_api_key_cache, valid_yunguan_response):
        with patch("litellm.proxy.auth.yunguan_auth.get_key_object", AsyncMock(side_effect=Exception("not found"))):
            mock_prisma_client.db.litellm_verificationtoken.create = AsyncMock()
            result = await create_or_get_key_for_yunguan(
                "sk-new", "team-uuid", "pr-test", valid_yunguan_response, mock_prisma_client, mock_user_api_key_cache
            )
        assert result is not None
        assert result.team_id == "team-uuid"
        assert result.user_role == LitellmUserRoles.INTERNAL_USER
        assert result.key_alias == "sk-new"
        assert result.models == []
        assert result.metadata.get("yunguan_sk") is True

    @pytest.mark.asyncio
    async def test_should_sync_expires(self, mock_prisma_client, mock_user_api_key_cache, valid_yunguan_response):
        with patch("litellm.proxy.auth.yunguan_auth.get_key_object", AsyncMock(side_effect=Exception("not found"))):
            mock_prisma_client.db.litellm_verificationtoken.create = AsyncMock()
            result = await create_or_get_key_for_yunguan(
                "sk-e", "t", "p", valid_yunguan_response, mock_prisma_client, mock_user_api_key_cache
            )
        assert result is not None
        assert result.expires is not None
        assert result.expires.tzinfo == timezone.utc

    @pytest.mark.asyncio
    async def test_should_handle_concurrent_key_conflict(
        self, mock_prisma_client, mock_user_api_key_cache, valid_yunguan_response
    ):
        existing = UserAPIKeyAuth(
            api_key=hash_token("sk-c"),
            token=hash_token("sk-c"),
            key_alias="sk-c",
            user_id="admin",
            team_id="t",
            user_role=LitellmUserRoles.INTERNAL_USER,
        )
        with patch(
            "litellm.proxy.auth.yunguan_auth.get_key_object", AsyncMock(side_effect=[Exception("not found"), existing])
        ):
            mock_prisma_client.db.litellm_verificationtoken.create = AsyncMock(
                side_effect=Exception("Unique constraint on token")
            )
            result = await create_or_get_key_for_yunguan(
                "sk-c", "t", "p", valid_yunguan_response, mock_prisma_client, mock_user_api_key_cache
            )
        assert result is not None


# ── yunguan_auth_fallback ─────────────────────────────────────


class TestYunguanAuthFallback:
    @pytest.mark.asyncio
    async def test_should_return_error_when_not_enabled(self, mock_prisma_client, mock_user_api_key_cache):
        result, error = await yunguan_auth_fallback(
            "sk-test", "m", {"enable_yunguan_auth": False}, mock_prisma_client, mock_user_api_key_cache
        )
        assert result is None
        assert error == "YUNGUAN_NOT_ENABLED"

    @pytest.mark.asyncio
    async def test_should_return_error_when_no_db(self, mock_user_api_key_cache):
        gs = {"enable_yunguan_auth": True, "yunguan_base_url": "https://x.com"}
        result, error = await yunguan_auth_fallback("sk-test", "m", gs, None, mock_user_api_key_cache)
        assert result is None
        assert error == "YUNGUAN_NO_DB"

    @pytest.mark.asyncio
    async def test_should_return_auth_on_success(
        self, valid_yunguan_response, mock_prisma_client, mock_user_api_key_cache
    ):
        gs = {"enable_yunguan_auth": True, "yunguan_base_url": "https://zjic.zhejianglab.com"}
        mock_auth = UserAPIKeyAuth(
            api_key=hash_token("sk-t"),
            token=hash_token("sk-t"),
            key_alias="sk-t",
            user_id="admin",
            team_id="t-123",
            team_alias="pr-x",
            user_role=LitellmUserRoles.INTERNAL_USER,
        )

        with (
            patch(
                "litellm.proxy.auth.yunguan_auth.verify_sk_with_yunguan",
                AsyncMock(return_value=(valid_yunguan_response, None)),
            ),
            patch("litellm.proxy.auth.yunguan_auth.get_or_create_team_for_yunguan", AsyncMock(return_value="t-123")),
            patch("litellm.proxy.auth.yunguan_auth.create_or_get_key_for_yunguan", AsyncMock(return_value=mock_auth)),
        ):
            result, error = await yunguan_auth_fallback(
                "sk-test12345678", "Qwen3-Coder-Next-FP8", gs, mock_prisma_client, mock_user_api_key_cache
            )
        assert error is None
        assert result is not None
        assert result.team_id == "t-123"

    @pytest.mark.asyncio
    async def test_should_return_error_when_verify_fails(self, mock_prisma_client, mock_user_api_key_cache):
        gs = {"enable_yunguan_auth": True, "yunguan_base_url": "https://zjic.zhejianglab.com"}
        with patch(
            "litellm.proxy.auth.yunguan_auth.verify_sk_with_yunguan",
            AsyncMock(return_value=(None, "PROJECT_SK_NOT_EXIST")),
        ):
            result, error = await yunguan_auth_fallback("sk-bad", "m", gs, mock_prisma_client, mock_user_api_key_cache)
        assert result is None
        assert error == "PROJECT_SK_NOT_EXIST"

    @pytest.mark.asyncio
    async def test_should_return_error_when_project_id_empty(self, mock_prisma_client, mock_user_api_key_cache):
        gs = {"enable_yunguan_auth": True, "yunguan_base_url": "https://zjic.zhejianglab.com"}
        empty_resp = YunguanAuthResponse(
            sk="s",
            token_total=1,
            expire_time=None,
            project_sk_id=1,
            sk_type="T",
            project_id="",
            quota_used=0,
            free_model=False,
        )
        with patch(
            "litellm.proxy.auth.yunguan_auth.verify_sk_with_yunguan", AsyncMock(return_value=(empty_resp, None))
        ):
            result, error = await yunguan_auth_fallback("sk-t", "m", gs, mock_prisma_client, mock_user_api_key_cache)
        assert result is None
        assert error == "YUNGUAN_NO_PROJECT_ID"

    @pytest.mark.asyncio
    async def test_should_return_error_when_team_creation_fails(
        self, valid_yunguan_response, mock_prisma_client, mock_user_api_key_cache
    ):
        gs = {"enable_yunguan_auth": True, "yunguan_base_url": "https://zjic.zhejianglab.com"}
        with (
            patch(
                "litellm.proxy.auth.yunguan_auth.verify_sk_with_yunguan",
                AsyncMock(return_value=(valid_yunguan_response, None)),
            ),
            patch(
                "litellm.proxy.auth.yunguan_auth.get_or_create_team_for_yunguan",
                AsyncMock(side_effect=RuntimeError("db error")),
            ),
        ):
            result, error = await yunguan_auth_fallback("sk-t", "m", gs, mock_prisma_client, mock_user_api_key_cache)
        assert result is None
        assert error == "YUNGUAN_TEAM_ERROR"

    @pytest.mark.asyncio
    async def test_should_extract_first_model_from_list(
        self, valid_yunguan_response, mock_prisma_client, mock_user_api_key_cache
    ):
        """model 为 list 时取第一个元素传给运管接口"""
        gs = {"enable_yunguan_auth": True, "yunguan_base_url": "https://zjic.zhejianglab.com"}
        mock_auth = UserAPIKeyAuth(
            api_key=hash_token("sk-t"), token=hash_token("sk-t"), user_role=LitellmUserRoles.INTERNAL_USER
        )
        with (
            patch(
                "litellm.proxy.auth.yunguan_auth.verify_sk_with_yunguan",
                AsyncMock(return_value=(valid_yunguan_response, None)),
            ) as mock_verify,
            patch("litellm.proxy.auth.yunguan_auth.get_or_create_team_for_yunguan", AsyncMock(return_value="t")),
            patch("litellm.proxy.auth.yunguan_auth.create_or_get_key_for_yunguan", AsyncMock(return_value=mock_auth)),
        ):
            await yunguan_auth_fallback("sk-t", ["model-a", "model-b"], gs, mock_prisma_client, mock_user_api_key_cache)
        assert mock_verify.call_args.kwargs["model_name"] == "model-a"


# ── v1.111.1 authentication entrypoint ─────────────────────────


from litellm.proxy.auth.resolvers.exceptions import KeyNotFoundError
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_builder
from litellm.rust_bridge._native import RustPlan


async def _raise_authentication_error(e, **kwargs):
    raise e


@contextmanager
def _builder_environment(*, enabled, resolve_error, local_token, fallback_result, validated_result):
    import litellm.proxy.proxy_server

    server = litellm.proxy.proxy_server
    cache = MagicMock()
    cache.async_get_cache = AsyncMock(return_value=None)
    settings = {
        "general_settings": {"enable_yunguan_auth": enabled},
        "master_key": "sk-master-not-requested",
        "open_telemetry_logger": None,
        "user_custom_auth": None,
        "prisma_client": MagicMock(),
        "user_api_key_cache": cache,
        "proxy_logging_obj": MagicMock(),
        "llm_router": None,
        "model_max_budget_limiter": MagicMock(),
        "litellm_proxy_admin_name": "admin",
        "jwt_handler": MagicMock(),
    }
    with (
        patch.dict(server.__dict__, settings, clear=False),
        patch("litellm.proxy.auth.user_api_key_auth.enterprise_custom_auth", None),
        patch("litellm.proxy.auth.user_api_key_auth.pre_db_read_auth_checks", AsyncMock()),
        patch("litellm.proxy.auth.user_api_key_auth.resolve_and_validate_end_user_id", AsyncMock(return_value=None)),
        patch("litellm.proxy.auth.user_api_key_auth.prefetch_identity_keys", AsyncMock()),
        patch("litellm.proxy.auth.user_api_key_auth.IdentityStore") as store_type,
        patch(
            "litellm.proxy.auth.user_api_key_auth.validate_resolved_virtual_key",
            AsyncMock(return_value=validated_result),
        ) as validate,
        patch(
            "litellm.proxy.auth.yunguan_auth.yunguan_auth_fallback",
            AsyncMock(return_value=fallback_result),
        ) as fallback,
        patch("litellm.proxy.auth.user_api_key_auth._get_model_from_request_context", return_value="model-a"),
        patch("litellm.proxy.auth.user_api_key_auth.RustAuth.plan", return_value=RustPlan.Key),
        patch(
            "litellm.proxy.auth.user_api_key_auth.UserAPIKeyAuthExceptionHandler.handle_authentication_error",
            AsyncMock(side_effect=_raise_authentication_error),
        ),
    ):
        store_type.return_value.resolve = AsyncMock(
            side_effect=resolve_error,
            return_value=local_token,
        )
        store_type.key_from_principal = MagicMock(return_value=local_token)
        yield fallback, validate


async def _call_builder():
    request = Request(
        scope={
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [],
        }
    )
    return await user_api_key_auth_builder(
        request=request,
        api_key="Bearer sk-yunguan-entrypoint",
        azure_api_key_header="",
        anthropic_api_key_header=None,
        google_ai_studio_api_key_header=None,
        azure_apim_header=None,
        request_data={"model": "model-a", "messages": []},
    )


@pytest.mark.asyncio
async def test_missing_local_key_uses_yunguan_then_continues_common_validation():
    yunguan_token = UserAPIKeyAuth(token="yunguan-token", team_id="team-yunguan")
    with _builder_environment(
        enabled=True,
        resolve_error=KeyNotFoundError(hash_token("sk-yunguan-entrypoint")),
        local_token=None,
        fallback_result=(yunguan_token, None),
        validated_result=yunguan_token,
    ) as (fallback, validate):
        result = await _call_builder()

    assert result is yunguan_token
    fallback.assert_awaited_once()
    assert fallback.call_args.kwargs["api_key"] == "sk-yunguan-entrypoint"
    assert fallback.call_args.kwargs["model"] == "model-a"
    validate.assert_awaited_once()
    assert validate.call_args.kwargs["valid_token"] is yunguan_token


@pytest.mark.asyncio
async def test_existing_local_key_does_not_call_yunguan():
    local_token = UserAPIKeyAuth(token="local-token", team_id="team-local")
    with _builder_environment(
        enabled=True,
        resolve_error=None,
        local_token=local_token,
        fallback_result=(None, "PROJECT_SK_NOT_EXIST"),
        validated_result=local_token,
    ) as (fallback, validate):
        result = await _call_builder()

    assert result is local_token
    fallback.assert_not_awaited()
    validate.assert_awaited_once()


@pytest.mark.asyncio
async def test_disabled_yunguan_preserves_key_not_found_error():
    with _builder_environment(
        enabled=False,
        resolve_error=KeyNotFoundError(hash_token("sk-yunguan-entrypoint")),
        local_token=None,
        fallback_result=(None, "YUNGUAN_NOT_ENABLED"),
        validated_result=None,
    ) as (fallback, validate):
        with pytest.raises(KeyNotFoundError):
            await _call_builder()

    fallback.assert_not_awaited()
    validate.assert_not_awaited()


@pytest.mark.asyncio
async def test_yunguan_failure_keeps_business_error_code():
    with _builder_environment(
        enabled=True,
        resolve_error=KeyNotFoundError(hash_token("sk-yunguan-entrypoint")),
        local_token=None,
        fallback_result=(None, "PROJECT_SK_NOT_EXIST"),
        validated_result=None,
    ) as (fallback, validate):
        with pytest.raises(KeyNotFoundError, match="ZJIC.PROJECT_SK_NOT_EXIST"):
            await _call_builder()

    fallback.assert_awaited_once()
    validate.assert_not_awaited()


@pytest.mark.asyncio
async def test_controller_key_registration_reuses_project_team_and_checks_existing_key(
    mock_prisma_client, mock_user_api_key_cache
):
    key: Final = "sk-controller-registration-test"
    metadata: Final = {"yunguan_sk": True, "yunguan_project_id": "qa-project"}
    actor: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key=LITELLM_PROXY_MASTER_KEY_ALIAS)
    mock_prisma_client.db.litellm_teamtable.find_first = AsyncMock(return_value=SimpleNamespace(team_id="test-team"))
    registration: Final = await prepare_yunguan_controller_key(
        GenerateKeyRequest(key=key, metadata=metadata),
        actor,
        {"enable_yunguan_auth": True},
        mock_prisma_client,
        mock_user_api_key_cache,
    )
    assert registration.team_id == "test-team"
    mock_prisma_client.db.litellm_verificationtoken.find_unique = AsyncMock(
        side_effect=[None, SimpleNamespace(team_id=registration.team_id, metadata=metadata)]
    )
    assert not await registration.already_registered(mock_prisma_client)
    assert await registration.already_registered(mock_prisma_client)
    mock_prisma_client.db.litellm_verificationtoken.find_unique.assert_awaited_with(
        where={"token": hashlib.sha256(key.encode()).hexdigest()}
    )


@pytest.mark.asyncio
async def test_controller_header_with_an_admin_virtual_key_cannot_register_yunguan_keys(
    mock_prisma_client, mock_user_api_key_cache
):
    with pytest.raises(HTTPException) as error:
        await prepare_yunguan_controller_key(
            GenerateKeyRequest(
                key="sk-controller-registration-test",
                metadata={"yunguan_sk": True, "yunguan_project_id": "qa-project"},
            ),
            UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin-virtual-key"),
            {"enable_yunguan_auth": True},
            mock_prisma_client,
            mock_user_api_key_cache,
        )
    assert error.value.status_code == 403
    mock_prisma_client.db.litellm_teamtable.find_first.assert_not_called()


@pytest.mark.parametrize(
    "team_id,project_id", [(None, "qa-project"), ("other-team", "qa-project"), ("test-team", "other")]
)
@pytest.mark.asyncio
async def test_controller_registration_rejects_existing_key_with_different_binding(
    team_id, project_id, mock_prisma_client
):
    registration: Final = YunguanControllerKeyRegistration("qa-project", "test-team", "hashed-token")
    mock_prisma_client.db.litellm_verificationtoken.find_unique = AsyncMock(
        return_value=SimpleNamespace(team_id=team_id, metadata={"yunguan_sk": True, "yunguan_project_id": project_id})
    )
    with pytest.raises(HTTPException) as error:
        await registration.already_registered(mock_prisma_client)
    assert error.value.status_code == 409
