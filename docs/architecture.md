# gaoji 系统架构

本文描述仓库当前实现中的服务边界和数据流。架构取舍见 [`docs/adr/`](adr/README.md)；容器隔离细节见 [`container-sandbox.md`](container-sandbox.md)。

## 系统数据流

```text
QQ 官方网关 ─┐
             ├─ 平台 adapter：身份、路由、账号租约与 ingress
Discord 网关 ┘                     │
                                   ▼
                     共享 inbox / turn execution
                                   │
              消息账本与上下文 ─ TurnConsumer
                                   │
                              PlatformChat
                                   │
                ModelCatalog → LLMGateway → Agent Loop
                                   │
                   tool policy → host-side tools
                                   │
                            turn handoff
                                   ▼
                  共享 Outbox / 平台 sender
                                   │
                          平台投递与回执

          PostgreSQL：持久事实、租约、execution 与队列
          Admin API ─────────────────── React 管理界面
```

QQ 官方和 Discord 通过各自的 transport 与 adapter 接入；共享 application / platform-delivery 服务负责 turn、执行状态及持久化投递。每个账号仍由它自己的 adapter、身份与 transport 处理；跨平台共用状态模型不把一个平台的权限或身份转交给另一个平台。

## 启动与生命周期

`bot.py` 进入 `platform_entrypoint.serve()`，启动 ASGI 应用。`application_runtime.create_application()` 先创建 FastAPI 外壳；数据库和账号资源在 ASGI lifespan 的 `OfficialApplicationRuntime.start()` 中建立。启动时构造唯一的共享 `AppContext`，注册 HTTP surfaces，再按配置启动 QQ 官方和 Discord account adapter，并启动共享后台 worker。关闭时先停止账号 ingress，再停止受 supervisor 管理的后台任务，等待活动 turn 结束，最后关闭共享服务、数据库调用队列和 PostgreSQL pool。

`AppContext.accounts` 是进程内已有账号实例的索引，不负责动态发现或创建账号。账号 adapter 拥有 transport、账号租约和平台服务；application 拥有共享 `JobGateway`、sandbox lifecycle router、公共存储和最终关闭顺序。资源创建失败时由 `application_construction` 负责按生命周期关闭已取得资源。

## 平台边界与 turn

`platform_types.py` 定义账号、endpoint、actor、inbound message 与 send request 等共享值；平台 adapter 负责把平台事件归一化，并保留平台自己的认证、权限和路由校验。QQ 官方 transport 位于 `src/qq_official/`，Discord transport 位于 `src/discord_api/`；平台专属实现分别位于 `adapters/qq_official/` 和 `adapters/discord/`。

入站消息进入平台 inbox 后，由共享执行服务在账号 lease / fencing 约束下准备和消费 turn。`TurnConsumer` 载入并校验执行输入，调用 `PlatformChatService`。它选择模型 profile、准备上下文和工具，并进入 `agent_loop`。工具策略与执行发生在宿主侧；模型输出不是授权。完成的回复通过 `TurnPlatform` 绑定到原 execution，再写入共享 Outbox；平台 sender 执行 transport 调用并保存回执。发送结果不明确时，不能仅凭等待超时认定未执行或自动重放。

追问接着上一轮：同一会话里，上一轮正常结束后 5 分钟内的下一轮，由 `application/turn_carry.py` 把上一轮给模型看过的内容、工具结果和回答原样接上，只追加这之后的新消息和变化了的记忆、后台任务，因此不必重查，提示词缓存的前缀也不变。模型或系统提示词变了、上一轮失败或被宿主叫停、`/clear` 之后、或累计新增超过约 6 万 token（上下文较小的模型取其八分之一）时，从账本重新组上下文，并在日志里写明原因。这份内容只在进程内存里，重启即失效，也不会跨会话使用。

一轮还没开口就来了新消息：正在进行的模型调用会停下，把新消息加进去重新回答，连续最多 3 次；已经开口、正在执行工具或正在收尾时不打断，新消息在下一次调用模型时带上。主动搭话判定送来的消息也不打断。已经生成但还没发出去的回答会作废，不会留在上下文里当作说过。目前只有 QQ 会把运行中的新消息并进当前这一轮；Discord 的新消息另起一轮。

要等半分钟以上的活，gaoji 先用 `say` 应一声再做：哪些活算，写在 `prompt.py` 和 `say` 的工具说明里，两处要一致。它自己不知道过了多久，所以由 `agent_loop` 计时：前台一轮过了 20 秒群里还没看到一句话，就在最后一条工具结果后面附一句 `[进度提醒]`；`say` 过或发过图片、文件之后，改为每 120 秒提醒一次。和工具调用写在一起的文字不会发到群里，只进日志。

模型上游临时没接下请求（503、连不上）时，这一轮不结束：`agent_loop` 用同一个模型、同样的内容隔 5、10、20、30、60 秒再问，之后每 60 秒一次，一次断线最多等 5 分钟，并在这一轮自己的时限前停下。限流（429）只在对方写明 `Retry-After` 时按那个时间等。已完成的工具步骤不会重做。等到约 20 秒时，私聊或直接 @ 的人会收到一句说明；其他情况安静地等。等待中来了新消息，就立刻带上它再问一次，已等的时间照算。不会换成别的模型。对方可能已经处理过的请求（响应中途断开、超时）、没写时间的限流、已经开口的回答和请求本身的错误都不重发：重发会多花订阅账号的额度，也有被停用的风险。

后台任务的模型请求由 `job_gateway.py` 代发，规则不同：按 `AI_BACKGROUND_MODELS` 的顺序，一个模型 120 秒没有回音、账号没钱（402）、限流或报 5xx，就把同一步交给下一个，这个任务之后也一直用新的那个，不再回头等前面的。同一步不会问同一个模型两次（只有去掉别的模型留下的思考记录再问一次除外）。没回音的那次对方可能已经算了钱，但不会重复做事，因为工具都由沙盒里的 pi 执行。全部试完还不行，任务才失败。

前台的上下文最多用到模型窗口的一半，用到其中九成（或到了轮数上限）就收尾：再给一轮工具，只能用 `say`、`send_file`、`send_image` 和 `agent`，可以一起调，之后直接作答。窗口取自模型配置的 `max_input_tokens`，没写按 128k 算。

同一轮里的多张 `generate_image` 同时画，最多 3 张，结果仍按调用顺序记录。某张没等到结果只算这一次调用失败，不影响这一轮后面的事。

一轮做了几步才断掉（等不回来、超时、报错）时，已做的步骤不丢：同一个人在这个会话里的下一轮，由 `application/unfinished_turn.py` 从 `turn_requests` 取出断掉那轮最后一次请求，把做完的步骤和结果写成文字放进上下文，由模型判断是接着做还是先办新的事。用文字而不是原样重放，是因为思考签名只属于一个模型，断线后常会换模型；从数据库读，所以重启也不丢。连着断几轮就都带上，最多约 4.8 万字，超出时略去最早的步骤。得到回答、被叫停、`/clear` 或过了 24 小时之后不再带。

消息原文保存在账本；连续上下文、召回、任务、执行 journal 和 delivery 状态由各自的 application/storage 服务管理。派生摘要或索引不替代原始事实。

## 模型、任务与沙盒

`ModelCatalog` 解析当前配置的 provider/profile；`LLMGateway` 封装模型协议；`agent_loop` 执行模型—工具循环。`tools/registry.py` 根据 host-owned `ToolContext` 和 `tool_policy.py` 注册、授权及限时执行工具。每个工具循环的累计工具结果预算按当前模型输入上下文限额的 4 倍字符数计算；接近上下文限额时停止工具调用并转入最终回答。工具结果先按单结果与剩余上下文预算裁剪，组装请求时再按 HTML 转义后的封套预算裁剪；两处都保留头尾并在中间标明省略字符数，保留内容按约 40% 头部、60% 尾部分配以多留 shell 错误和最终输出；第二次裁剪碰到第一次的省略标记时会把它合并进来，数字是总共省略的字符数。

`BackgroundTaskSupervisor` 是应用生命周期内无结果后台任务的托管入口；结构化任务由其作用域或拥有它的对象负责等待、取消和异常处理。可恢复的 durable job 由 PostgreSQL job store 和 worker 驱动。到点的定时回复各自作为独立任务运行，不占用账号的维护循环；同一个计划上次没跑完时，这次等它结束再开始。带 `check` 的计划先在会话容器里跑这条命令，没有输出就不调用模型；命令失败只唤醒一次，错误留在 `schedules.last_error`，恢复后清空。检查不算使用容器，容器照常空闲休眠。VM、文件及 browser 操作经过 application service 和 `sandbox_runtime` 的宿主接口进入受隔离容器；敏感凭据留在宿主侧，不传入可执行任意命令的沙盒。

## 管理与持久化

`admin.py` 装配管理 API；`admin-ui/` 是对应的 React 界面。管理接口通过 application services 读取或修改其明确拥有的状态，审计、授权和后台运行状态由服务端负责。

`src/bot_storage/` 提供 PostgreSQL 访问和 schema 管理，迁移位于 `migrations/`。数据库配置决定 schema；不要仅凭产品名或本地测试配置推断部署 schema。文件、媒体、沙盒工作区等有各自的存储与清理路径。

## 代码边界

| 路径 | 当前职责 |
| --- | --- |
| `bot.py` | 加载 dotenv 并进入服务入口 |
| `src/plugins/ai_chat/platform_entrypoint.py` | 创建并运行 ASGI 应用 |
| `src/plugins/ai_chat/application_runtime.py` | 应用 lifespan、共享 context 与已配置账号的启动/关闭 |
| `src/plugins/ai_chat/runtime.py` | `AppContext`、共享资源装配及 shutdown |
| `src/plugins/ai_chat/application_construction.py` | 构造期间的资源登记、回滚与所有权转移 |
| `src/plugins/ai_chat/application/accounts.py` | 进程内账号实例与服务字段 |
| `src/plugins/ai_chat/adapters/qq_official/composition.py` | QQ 官方账号接入 application |
| `src/plugins/ai_chat/adapters/discord/composition.py` | Discord 账号接入 application |
| `src/plugins/ai_chat/adapters/qq_official/runtime.py` | QQ 官方连接、账号租约与 ingress 生命周期 |
| `src/plugins/ai_chat/adapters/discord/runtime.py` | Discord 连接、账号租约与 ingress 生命周期 |
| `src/plugins/ai_chat/platform_types.py` | 平台间共享的类型化值对象 |
| `src/plugins/ai_chat/platform_delivery/inbox.py` | 共享持久 ingress 存储 |
| `src/plugins/ai_chat/platform_delivery/executions.py` | durable turn execution 和 execution binding |
| `src/plugins/ai_chat/platform_delivery/lease.py` | 账号 lease 与 fencing |
| `src/plugins/ai_chat/platform_delivery/turn_platform.py` | 共享 turn readiness、结果 handoff 与 delivery binding |
| `src/plugins/ai_chat/platform_delivery/outbox.py` | 共享持久 Outbox |
| `src/plugins/ai_chat/adapters/qq_official/sender.py` | QQ 官方 Outbox sender |
| `src/plugins/ai_chat/adapters/discord/sender.py` | Discord Outbox sender |
| `src/plugins/ai_chat/application/turn_consumer.py` | 执行共享持久 turn |
| `src/plugins/ai_chat/application/platform_chat.py` | 平台无关聊天流程和工具调用 |
| `src/plugins/ai_chat/ledger.py` | 入站及对话消息事实 |
| `src/plugins/ai_chat/conversation_window.py` | turn 上下文窗口 |
| `src/plugins/ai_chat/model_catalog.py` | 模型 profile 解析与选择 |
| `src/plugins/ai_chat/llm_gateway.py` | provider 请求与流协议边界 |
| `src/plugins/ai_chat/agent_loop.py` | 模型响应、工具调用及 turn 内循环 |
| `src/plugins/ai_chat/tool_policy.py` | host-owned 工具执行策略 |
| `src/plugins/ai_chat/tools/registry.py` | 工具定义与执行注册 |
| `src/plugins/ai_chat/lifecycle.py` | 后台任务监督与关闭 |
| `src/plugins/ai_chat/application_workers.py` | 共享后台 worker 启动 |
| `src/plugins/ai_chat/workers/durable_jobs.py` | durable job worker |
| `src/bot_storage/database.py` | PostgreSQL pool、连接和 schema 接口 |
| `src/qq_official/gateway.py` | QQ 官方 gateway transport |
| `src/discord_api/gateway.py` | Discord gateway transport |
| `src/sandbox_runtime/container_broker.py` | 容器进程执行与 IO 生命周期 |
| `src/plugins/ai_chat/admin.py` | 管理 API 装配 |
| `admin-ui/src/App.tsx` | React 管理界面入口 |
