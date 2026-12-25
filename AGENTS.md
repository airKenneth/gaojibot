# gaojibot 开发须知

官方 QQ 群聊机器人。架构决策见 `docs/adr/`，沙盒结构见 `docs/container-sandbox.md`。

## 红线

- 这是公开仓库。不要提交真实的 QQ 号、群号、openid、AppID/AppSecret、token、主机名或内网地址；测试一律用 `TEST_…` 这样的假值。
- 不部署、不连生产服务器、不改生产库。这些都由 owner 来做。
- 任何密钥、token、ssh key 都不能放进沙盒容器：群友能让 AI 在容器里执行任意命令。需要密钥的操作由宿主上的工具代为调用。
- 不要恢复已经删除的功能（项目工作区、群百科、固定消息、MCP、桥接、桌面 App、OneBot）。旧代码在 tag `pre-rework-20261031`，只作参考。

## 做法

- 先管模型看到什么（提示词、上下文、记忆、工具说明），再考虑加代码。
- 删代码优先，不写兼容层。多步操作、跑命令、跑很久的事交给后台 agent，不要做成前台专用工具。
- 维护者一件事一个 commit，手写改动约 400 行以内；本地跑过相关测试和 ruff 后直接推 main，不开 PR。CI 不是测试机，main 变红先修再推新的。每项都要在测试群用真实对话验收。
- 改了运行行为的 commit，要同时更新对应文档。
- 过程记录、交接和报告不提交进仓库。
- 出错要报出来，不要静默降级。

## 命令

- 在仓库根目录运行 `tools/dev/check.sh` 作为唯一提交前检查入口；完整运行包含静态检查和全套测试，`tools/dev/check.sh --static` 只跑静态检查。
- 测试环境：`source tools/dev/testenv.sh <库名_test>`，然后 `env -u AI_POSTGRES_DSN -u AI_POSTGRES_SCHEMA tools/dev/check.sh`（不清掉继承的生产库变量，测试会连错库）。
- 全套测试由 `tools/dev/run_tests.py` 按模块并行跑（默认 CPU 数、最多 8 个进程，`-j` 可改）：每个进程从测试库 `CREATE DATABASE … TEMPLATE` 复制一个独立库，跑完删除，所以测试库用户要有建库权限，跑的时候不能有别的连接连着测试库。单个模块直接 `python -m unittest tests.test_xxx`。
- 改了提示词、工具说明或技能，部署前由 owner 跑一遍考题：`tools/dev/prompt_eval.sh root@<gaoji 所在主机>`。它用当前目录的代码（没提交的也算）和线上的人设、模型去答 `tools/dev/prompt_cases.py` 里的虚构对话，工具结果是假的，不往群里发消息，也不连数据库。一遍约花一百万输入 token；修了一个新毛病，就顺手加一题。
- 删代码后检查按文件路径读取的 `.py` 文件（例如 `nix/guest/tools.nix` 会打包 `sandbox_pdf.py`）。
