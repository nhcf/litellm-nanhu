# 运管认证集成设计

> 基线：LiteLLM v1.111.1，上游提交 `5da7b2353e560e137bfff716fa7247692fed7883`
>
> 运管来源：`develop` 提交 `2f00080`
>
> 当前状态：已迁移到新版认证入口

## 1. 目标

运管 SK 可以直接用于 LiteLLM 推理接口，不要求调用方提前手工创建 LiteLLM Virtual Key。

当前实现保持“本地优先、运管兜底”：

```text
请求携带运管 SK
  -> LiteLLM 查询本地 Key
  -> 命中后执行统一认证和授权检查
  -> 未命中且确认 KeyNotFoundError 时调用运管
  -> 运管通过后创建或复用 Team 和 Key
  -> 继续执行统一认证和授权检查
  -> 路由到实际模型部署
```

本次迁移不包含 DeepSeek 或其他模型协议改动，也不改变“本地 Key 命中后不再调用运管”的既有语义。

## 2. 新版认证入口

旧实现捕获 `get_key_object()` 返回的通用 401。v1.111.1 使用 `IdentityStore.resolve()` 查询本地 Key，并通过 `KeyNotFoundError` 明确表示本地 Key 不存在。

新入口只在 `KeyNotFoundError` 路径调用 `yunguan_auth_fallback()`：

- 运管未启用时直接沿用上游客原异常。
- Key 被禁用、过期或模型无权访问时不调用运管。
- 运管成功后继续执行 `validate_resolved_virtual_key()` 和外层统一检查。
- 运管失败时在原 401 上附加运管业务错误码。

这样可避免绕过 Team 模型权限、Key 模型权限、过期、blocked、预算和其他授权规则。

## 3. 运管认证流程

### 3.1 本地 Key 命中

LiteLLM 对原始 SK 计算 SHA-256，然后查询缓存和 `LiteLLM_VerificationToken`。命中后直接使用本地认证上下文，不再调用运管。

### 3.2 本地 Key 不存在

运管接口为：

```http
GET /apis/control-zjic/projectSk/check?sk={原始SK}&modelCode={请求模型}
```

运管返回的主要字段包括：

- `projectId`
- `projectSkId`
- `skType`
- `expireTime`
- `tokenTotal`
- `quotaUsed`
- `freeModel`

### 3.3 创建或复用 Team

`get_or_create_team_for_yunguan()` 按以下顺序处理：

1. 查询 `yunguan_project_team:{projectId}` 缓存。
2. 查询 `LiteLLM_TeamTable` 中 `team_alias=projectId` 的记录。
3. 不存在时创建 Team。

Team 的关键属性为：

```text
team_id = LiteLLM UUID
team_alias = 运管 projectId
models = []
blocked = false
```

`models=[]` 表示默认不限制模型。metadata 记录运管项目、SK 类型和 `projectSkId`。

### 3.4 创建或复用 Key

`create_or_get_key_for_yunguan()` 先通过 `hash(SK)` 查找本地 Key，不存在时创建：

```text
token = hash(原始SK)
team_id = 上述 Team 的 UUID
models = []
max_budget = None
expires = 运管 expireTime
user_role = INTERNAL_USER
```

metadata 包含 `yunguan_sk=true` 和运管项目标识。已有 Key 会复用，并发创建冲突时重新查询。

当前仍保留 `key_alias=原始SK`，因为 maas-controller 的全量同步依赖该约定枚举并校验 SK。该值可能进入数据库和部分调用方日志，后续需要两侧共同改为非敏感关联方式，不能只修改 LiteLLM 单侧。

## 4. 配置

```yaml
general_settings:
  enable_yunguan_auth: true
  yunguan_base_url: "https://zjic.zhejianglab.com"
  yunguan_auth_path: "/apis/control-zjic/projectSk/check"
  yunguan_timeout: 10.0
```

`yunguan_auth_path` 和 `yunguan_timeout` 可省略，默认值如上。

当前代码未实现 `yunguan_team_alias`，不要把它写入配置并期待统一 Team 别名生效。当前 Team 别名始终是运管 `projectId`。

## 5. 错误处理

| 场景 | 错误码或行为 |
|---|---|
| 运管未启用或配置不完整 | `YUNGUAN_NOT_ENABLED`，入口在禁用时直接沿用上游客原异常 |
| 数据库客户端不可用 | `YUNGUAN_NO_DB` |
| 运管业务失败 | 使用运管返回的业务 code，例如 `PROJECT_SK_NOT_EXIST` |
| 运管响应缺少有效 data | `YUNGUAN_NO_DATA` |
| 运管响应缺少 projectId | `YUNGUAN_NO_PROJECT_ID` |
| Team 创建或查询失败 | `YUNGUAN_TEAM_ERROR` |
| Key 创建失败 | `YUNGUAN_KEY_ERROR` |
| 运管超时 | `YUNGUAN_TIMEOUT` |
| JSON 解析失败 | `YUNGUAN_PARSE_ERROR` |
| 其他运管调用异常 | `YUNGUAN_EXCEPTION` |

运管失败后，入口保留 401，并在原异常信息后附加 `ZJIC.{error_code}`。

## 6. Team 模型权限和私有部署

运管成功不等于请求一定被允许。返回的 Key 仍需要经过 LiteLLM 的统一检查：

- Key 是否 blocked 或过期。
- Key 是否允许调用请求模型。
- Team 是否允许调用请求模型。
- Team 和 Key 的预算及其他限制。

Team 私有部署使用 `model_info.team_id` 标识。LiteLLM 为其生成内部名称 `model_name_{team_id}_{uuid}`，同时保留 `team_public_model_name` 作为调用方使用的公开名称。

因此，运管创建的 Key 必须具有正确的 `team_id`，否则 Team 白名单和私有部署路由可能失效。

## 7. maas-controller 对接约束

maas-controller 也会通过 `/key/generate` 补建运管 SK。两条创建路径都使用 `hash(原始SK)`，从而命中同一条本地 Key 记录。

当前 maas-controller 的同步补建请求没有显式传入 `TeamID`，与 LiteLLM 懒创建的 Team 映射并不完全一致。联调时必须检查：

- 两条路径是否使用相同 Team。
- Key 是否具有正确的 `team_id`。
- Team 白名单是否生效。
- Team 私有部署是否路由到正确后端。
- 修改 `key_alias` 后，全量 SK 同步是否仍然成立。

`/key/info` 同时接受原始 Key 和 SHA-256 哈希。后续安全改造应优先使用哈希查询，并同步调整 maas-controller，而不是只修改 LiteLLM。

## 8. 镜像构建

`Dockerfile.yunguan-patch` 基于官方 `ghcr.io/berriai/litellm:v1.111.1`，将运管模块和新版认证入口复制到 Python 3.13 的安装路径，并验证模块可以导入。

```bash
docker build -f Dockerfile.yunguan-patch -t litellm:v1.111.1-yunguan .
docker run -p 4000:4000 \
  -v /path/to/config.yaml:/app/config.yaml \
  litellm:v1.111.1-yunguan
```

不要把真实 SK、Master Key 或数据库密码写入镜像或仓库。

## 9. 测试

运管单元测试位于：

```text
tests/unit/proxy/auth/test_yunguan_auth.py
```

运行命令：

```bash
uv run pytest tests/unit/proxy/auth/test_yunguan_auth.py -q
```

覆盖范围包括：

- 配置和运管响应解析。
- 运管 HTTP 调用及错误处理。
- Team 和 Key 创建、复用及并发冲突。
- 本地 Key 命中时不调用运管。
- 本地 Key 不存在时才调用运管。
- 运管成功后继续统一认证检查。
- 运管未启用和运管失败时的错误行为。

真实环境还应验证独立 PostgreSQL 下的首次创建、缓存命中、Team 白名单和 Team 私有部署，不能只依据单元测试判断整个链路可用。

## 10. 已知边界

- 本地 Key 命中后不会重新校验运管，运管侧的后续禁用、配额和模型权限变化不一定立即生效。
- 已存在 Key 的 Team 和过期时间主要依赖首次创建及后续 maas-controller 同步。
- 一个运管 SK 对应多个 Project 时，LiteLLM 单 Team 模型无法完整表达该关系。
- `key_alias=原始SK` 是现有同步协议的兼容约束，后续需要 LiteLLM 和 maas-controller 一起改为非敏感关联方式。
