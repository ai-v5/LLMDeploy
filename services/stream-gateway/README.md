# Rust 推理网关组件

此 crate 将带独立并发配额的模型池接入已有的本机路由。目录和其他接口由适配层处理。图片默认交给适配层，只有经过验证的单目标池可显式开启图片支持。部署程序提供监听地址、模型映射、私有认证存储、上游模型策略、分词器和监控页。仓库不含运行配置。

## 构建和验证

使用支持 Rust 2024 Edition 的工具链。HTTPS 使用操作系统的 TLS 信任链，分词器使用 Oniguruma。构建机应有对应的 C 工具链。在本目录运行以下命令。

```sh
cargo fmt --check
cargo clippy --locked --release --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked
```

测试只使用临时目录、虚构认证值和本机模拟服务，不需要远端模型或任何真实凭据。

## 接入方式

用 `Gateway::new(Config)` 构造共享实例，同一进程的所有入口都要共用这一实例。将 `Gateway::api()` 和 `Gateway::monitor()` 绑定到不同的环回监听器。只有推理入口可置于已配置访问控制的反向代理之后。监控入口没有内置认证，只应在受信环境使用。

```rust
use std::net::Ipv4Addr;
use stream_gateway::{Config, Gateway};
use tokio::net::TcpListener;

async fn serve(config: Config, api: u16, monitor: u16) -> Result<(), Box<dyn std::error::Error>> {
    let gateway = Gateway::new(config)?;
    let inference = TcpListener::bind((Ipv4Addr::LOCALHOST, api)).await?;
    let dashboard = TcpListener::bind((Ipv4Addr::LOCALHOST, monitor)).await?;
    tokio::try_join!(
        axum::serve(inference, gateway.api()).into_future(),
        axum::serve(dashboard, gateway.monitor()).into_future()
    )?;
    Ok(())
}
```

- `store` 指向现有 version 1 客户端认证存储。每次请求重新读取，记录损坏时拒绝准入。仅受信的本机适配层接收客户端 Authorization。直连上游单独构建请求头，禁止自动重定向和透明重试。
- `Routes` 定义可记录的公开标签、短文本入口、跳过短上下文的入口、短文本窗口和本机适配端口。适配层必须理解上下文窗口头，按自身策略处理媒体和长输入，并保证模型形态与入口契约一致。旧端口与独立回退端口均不得回指网关。
- `Target` 对应一条凭据的并发上限及模型策略。部署方需核验身份并避免多个进程重复使用相同额度。原有后端独立持有的容量须提前从新池预算扣除。生产上游仅用 HTTPS，环回 HTTP 供隔离测试。
- `ModelPolicy::Verified` 校验上游响应的模型名。`ModelPolicy::Requested` 将身份绑定到配置指定的出站模型，忽略响应中的模型名，仍检查响应状态、错误字段和生成结构。此策略只证明请求了指定模型，无法证明上游实际加载的权重。两种策略均仅允许公开入口别名出现在响应正文的模型字段。
- `overflow` 可指向独立配额的下一层本机池。`image_candidates` 必须由部署方按入口显式批准。适配层若与网关共享同一个上游，应通过 `prepare_fallback` 或独立回退端口排除重复准入，保留原有上下文和图文约束。单模型入口可根据调用结果区分请求无效、满载、上游异常与排空状态。
- `Settings` 使用完整配额表和单调递增的版本号。降低配额时等待已选中的请求自然结束。若输入长度超过保守字节预算，按提供的分词器逐块计算。无法可靠估算时交回适配层。
- `Ordered` 按层级和轮询选择候选。 `Decode` 优先使用最近有效样本的中位数，定期用正常请求更新闲置候选的估计，不发额外探测。限流、身份不符和传输错误分别计数并冷却。只在回复提交前换候选，已提交的流发生错误时结束该响应，禁止拼接生成内容。
- `dashboard` 接收部署方提供的可信静态 HTML。 `/api/metrics` 返回内存在途快照和有界完成窗口，`/api/status` 返回调度模式和配额。可选的有界事件通道只接收脱敏统计。实时速率基于最近约十秒的文本估算，完成记录优先用上游 usage。首输出等待包含网络与排队，不能直接当作设备预填充时间。
- `route_reason` 说明请求进入直连池、转发或回退的原因。候选耗尽时，`unavailable` 与准入选择在同一次加锁中生成，按候选条数区分满载、冷却、预留、已尝试和禁用。`failed_attempts` 只记录已知候选标签和失败类别。独立适配层内部未公开的重试不能从网关快照推断。

## 平滑迁移

1. 用旁路端口启动 `Relay`。验证模型目录、认证、请求和响应格式、媒体路由、流式取消及故障回退。在独立环境演练反向代理平滑重载和撤回。
2. 只将新请求引到 Rust，保留旧服务。独立核验外部旧连接，不可仅根据 Rust 统计判断切换前的旧请求已结束。停用任何会在后台重新写回旧路由的控制器。
3. 优先使用 `promote_idle`。控制器在检查旧入口、执行单元和上游连接全空前后，核对进程、配置版本与 `relay_epoch`。任意一项变化都要作废本次证明。该方法在同一临界区核对没有存活的转发预留，清理已证实退出的旧请求并接管。需要带在途请求接管时可使用 `apply_when_ready`。未收到响应头的旧请求在所有可能的候选上预留名额，收到可信后端标签后只在对应候选保留。旧请求异常退出时，等独立控制器确认旧服务和上游连接都已排空，再按当前版本调用 `confirm_previous_idle`。
4. 进程重启后，旧的内存预留会丢失。若持久配置要求原生调度，启动时须先进入 `Drain`，新请求只去独立回退层。独立控制器须重新核对当前进程身份、旧连接和配置版本，再以新版本接管。上次的交接记录不能用作本次排空证明。
5. 回滚时先进入 `Drain`，确认直连请求全部结束，再启用 `Relay` 和恢复原入口。适配层须在整个流程中维持其原有容量限制。
