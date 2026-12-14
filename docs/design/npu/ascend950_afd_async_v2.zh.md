# Ascend 950 异步 AFD 通信算子 V2｜设计原理、实现与验证

> 适用范围　Ascend 950 · AFDPlugin `rfc/FULL_AFD` · [2026-12-14 合入点 bc3e395c](https://github.com/vllm-project/afd-plugin/commit/bc3e395c89e45e1f61ed8fb51a104e8475d7b7aa) · vLLM 0.34.0 · CANN 9.3
> 本文只介绍 AFDPlugin 自身的实现。固定点用于复查当时的接口与数据。文中的测试覆盖多个候选版本，各表单列适用范围。

**一句话理解。** Attention 把一个 token 发往命中的每张 FFN 卡各一次。FFN 在本卡按专家展开、选层计算、乘权并归并，再把每个 token 的本地部分和发回。Attention 合并各张 FFN 卡的部分和。网络两端通过带代际的就绪和完成记录推进，可以按实际依赖工作。

**先看结论**

| 问题 | 当前答案 |
|---|---|
| 装了 V2 会改变既有作业吗 | V1 仍是默认路径。构建 V2、在启动时选择 V2、选定通信格式是三个不同动作。 |
| 能用在哪些规模 | 通信验证覆盖 2A2F 和 4A4F。八卡模型验证为 2PA + 2DA + 4F，含 Attention DP1/TP2 和 DP2/TP1。 |
| 每张卡要留多少空间 | 八卡混部、DA 双窗时，PA 每卡 1,040 MiB、DA 每卡 60 MiB、F 每卡 574 MiB（BF16）或 318 MiB（MXFP8）。这些数只含注册通信窗。 |
| 是否要在框架里循环发 PA | 一次微批、一个 MoE 层发一次 DS，收一次 CR。DS 在设备内部按通信轮长推进。F 侧用多次 DR 到 CS 处理超出计算容量的一轮。 |
| 一次最大输入 | PA 每个源 32,768 个 token，DA 每窗 512 个。一条请求的上下文长度、一次 DS 的输入行数、F 的专家展开行数是三个量。 |
| 数据类型 | BF16 默认。紧凑角色窗可选 MXFP8 激活和 scale。回程保持 BF16。 |
| 怎样验证 | 先检查安装、注册与主机合同，再跑同一路由的四卡、八卡通信，最后验证选层、流式文本、KV 交接与资源退出。 |

**阅读导航**

- 初次接触　[1 目标](#s1) → [2 一次请求](#s2) → [7 手算路由](#s7)
- 部署接入　[3 通信资源](#s3) → [4 HBM 预算](#s4) → [8 PA 分轮](#s8) → [9 DA 多窗](#s9) → [11 启用方式](#s11)
- 算子维护　[5 协议](#s5) → [6 接口字典](#s6) → [10 数值与选层](#s10)
- 回归与评审　[12 验证和性能](#s12) → [13 边界与源码索引](#s13)

<a id="s1"></a>
## 1. 为什么把一次专家并行通信拆成四段

在 MoE 层，路由器为每个 token 选出 K 个专家。专家按卡放置。普通专家并行通常由同一组 rank 共同完成 dispatch、专家计算和 combine。Attention–FFN Disaggregation（AFD）把产生 token 的进程和运行专家的进程拆开。两侧有独立的输入速率、张量生命周期和任务队列。

例如一张 Prefill 卡还在处理长提示词，另一组 Decode 卡已产生下一批 token。若每层强制所有 Attention 进程凑齐同一个批次，短 Decode 会被长 Prefill 拉住。V2 把控制粒度缩到一笔事务真正依赖的来源。一个模型层需要两个 TP 成员时，缺少任何一个都不能假装已到齐。与之无关且满足条件的另一笔事务仍有机会推进。

| 缩写 | 含义 | 它负责的结果 |
|---|---|---|
| A / F | Attention rank / FFN rank | A 拥有原始 token 顺序，F 拥有本地专家权重 |
| PA / DA | Prefill Attention / Decode Attention | PA 处理输入阶段，DA 在接收 KV 后逐步生成 |
| DS / DR | DispatchSend / DispatchRecv | A 发去重数据；F 展开为按专家分组的计算行 |
| CS / CR | CombineSend / CombineRecv | F 归并本卡专家并发回；A 完成跨 F 的归并 |
| 事务 | 一次冻结的来源集合、模型层和窗口代际 | F 在其生命周期内使用一致的成员与映射 |
| 轮 / 片 | 一次通信窗口载荷 / 一次有界计算载荷 | 前者限制接收存储，后者限制专家展开和计算容量 |
| owner / session | 资源所有者 / 框架会话 | 前者建立可访问内存和队列，后者组织请求、流与生命周期 |

### 1.1 版本和职责

| 变更 | 负责的功能 | 建议先读 |
|---|---|---|
| [#688](https://github.com/vllm-project/afd-plugin/pull/688)、[#689](https://github.com/vllm-project/afd-plugin/pull/689) | 既有 Ascend 950 通信与模型接入 | [V1 设计](ascend950_afd_async_registered.md) |
| [#729](https://github.com/vllm-project/afd-plugin/pull/729) | 四个 V2 接口、owner、时间戳 Poll、设备参考 Scheduler | [Torch 注册](../../../csrc/npu/pybind/torch_binding_cam_v2.cpp) |
| [#736](https://github.com/vllm-project/afd-plugin/pull/736) | 按设备层号选择权重和 scale 的 A5 计算 | [计算测试](../../../tests/npu/test_gmm_layered_a5_quant.py) |
| [#730](https://github.com/vllm-project/afd-plugin/pull/730) | CAMAsyncAFDConnector、服务循环、DeepSeek-V4-Flash | [角色会话](../../../afd_plugin/connectors/npu/async_cam_runtime/cam_v2_a5_pd_session.py) |

V2 从普通 [DeepEP-Ascend 的固定版本](https://github.com/deepseek-ai/DeepEP-Ascend/commit/f5ea3045ba7f5c181b10f804f1eabd572db7b431) 演进。保留路由去重、记录布局、设备搬运、按原 k 归并等核心思路。为适应独立服务，增加了角色建链、逐源发布、选批、容量规划和显式退役。代码通过 AFDPlugin 自定义算子工程编译。上游依赖的精确版本和适配过程见 [NPU 构建说明](../../../csrc/npu/README.md)。

### 1.2 从 V1 迁移时容易误判的地方

V2 保留 V1 入口和默认选择。新入口在同一 Torch 通信命名空间下增加 `_v2`。它使用独立的 schema、资源持有方式及 OPP。请同时切换会话和所依赖的算子，不要把旧调用中的同名 Tensor 按位置套进新入口。尤其要核对专家编号、权重是否已经相乘、回程是逐专家还是逐 F，以及窗口何时可以重新写入。旧脚本即使通过形状检查，也可能在其中任意一项上解释错误。

<a id="s2"></a>
## 2. 跟踪一次请求

以八卡 2PA + 2DA + 4F 为例。rank 0、1 负责 PA，2、3 负责 DA，4–7 为 F0–F3。每个 F 对应 64 个业务专家。以 DP1/TP2 举例，两个 PA 是同一组 Attention 的两个参与者。DP2/TP1 的差异见第 9 节。

```mermaid
flowchart LR
  Client["提示词"] --> P["PA · rank 0,1"]
  P -->|"KV 与调度交接"| D["DA · rank 2,3"]
  subgraph FF["共享专家 EP4"]
    F0["F0 · 专家 0–63"]
    F1["F1 · 专家 64–127"]
    F2["F2 · 专家 128–191"]
    F3["F3 · 专家 192–255"]
  end
  P <-->|"每个 MoE 层 DS / CR"| FF
  D <-->|"每个 MoE 层 DS / CR"| FF
  D --> Out["生成 token"]
```

一条请求的 MoE 通信会随层数反复发生。KV 交接属于 Attention 服务之间的请求生命周期，DS 和 CS 不负责传送整个 KV Cache。下图将模型非 MoE 部分及独立的共享专家支路省略。

```mermaid
sequenceDiagram
  participant R as 请求与KV服务
  participant P as PA
  participant F as 共享FFN
  participant D as DA
  R->>P: 输入提示词
  loop Prefill 各 MoE 层
    P->>F: DS 发送本层激活、路由、权重与层槽
    F->>F: 选批、DR、专家计算、乘权
    F-->>P: CS 回传，PA 执行 CR
  end
  P-->>D: 交接请求与 KV
  loop Decode 多步，每步经过多个 MoE 层
    D->>F: DS 在当前微批独占窗发布
    F-->>D: 该层部分和与完成通知
    D->>D: CR 后推进当前层
  end
  D-->>R: 流式输出
```

### 2.1 缩小到一个 MoE 层

假设 PA 当前有 257 个 token，通信轮长为 128。框架提交完整激活和一次 DS，随后在同一有序执行路径上安排一次 CR。DS 按 128、128、1 分轮。某一轮可能让 F0 执行两片、F1 执行一片，A 只关心匹配回执。这里的片数是图示，实际由路由和物理容量决定。

```mermaid
sequenceDiagram
  participant A as A 的 DS
  participant B as F 接收窗
  participant S as Poll 与调度
  participant G as DR 和本地计算
  participant C as F 的 CS
  participant O as A 回程窗和 CR
  loop 通信轮 r
    A->>B: 等可复写后发送载荷与统计
    A->>S: 数据就绪后发布本源 Ready
    S->>S: 观察、选择、冻结
    loop 本 F 的有效计算片
      B->>G: 读本片记录，展开并生成组表
      G->>C: 选层计算、乘权后的行
      C->>O: 写到整批中的正确位置
    end
    C-->>A: 本轮最后片回传完成，输入可释放
  end
  O->>O: 收齐匹配结果，按原 token 写出并退役
```

**异步的准确范围。** A、F 可以在不同时间提交和推进，DA 可有独立在途窗口，各 F 按自己的就绪状态和容量工作。单条执行流仍有数据依赖。V2 允许 DS 在算子内部等复写许可，也允许 CR 等回程。参考服务循环仍读调度状态并推进下一个计算片。不能由接口名字推断每次调用都没有等待，也不能由设备选层推断主机完全退出调度。

<a id="s3"></a>
## 3. 通信资源是怎样建立和释放的

### 3.1 分清三种编号

| 编号 | 八卡示例 | 用途 |
|---|---|---|
| 物理 world rank | 0…7 | owner 建链、控制记录、设备算子参数 |
| 角色内编号 | PA 源 0、1，DA 源 0、1，F 编号 0…3 | 紧凑数据区和回程组定位，须按角色掩码或 F 起点转换 |
| 专家编号 | 业务 0…255，通信 F 区 256…511 | 算子按物理分布找目标。会话在 DS 前转换，负值保持无效标记 |

例如 DA 的物理 rank 2 是该角色第一个源。它的紧凑 payload 段编号为 0；在逐物理源排列的表里仍保留其物理身份。若直接拿 2 乘紧凑区 stride，就可能写到预留范围之外。

### 3.2 建链顺序

```mermaid
flowchart TD
  N["框架配置和实际 rank"] --> X["启动协商 · 签名、角色、格式、窗口数"]
  X --> A["owner 计算本地布局并分配注册区"]
  A --> E["按数字 Layer 1 选可用网络端点"]
  E --> H["注册内存，交换 peer 描述和传输资源"]
  H --> C["初始化通道、队列与设备上下文"]
  C --> V["向会话交付 buffer、workspace 与控制视图"]
  V --> J["首笔 DS / Poll"]
```

[owner 实现](../../../csrc/npu/pybind/cam_v2_owner/cam_v2_owner.cpp) 负责把设备分配、跨进程协商和设备可读的通信信息绑定起来。启动时各方要对同一拓扑、协议和调度容量达成一致。DA 提报实际在途窗数，F 按协商结果构造可访问的区域。这里使用的网络层号 1 是数字 ID，与“枚举出的第二个元素”没有等价关系。

从程序视角，Endpoint 提供本地网络身份及通信资源的承载。Jetty 对应传输提交和完成资源的组合。目标地址来自交换后的对端描述。执行某个发送分工的 AIV 按其拥有的 SQ 顺序写 WQE，用 doorbell 通知硬件，在需要的位置消费 CQ 完成信息。一个逻辑发送队列可对多个目标提交，不能推导出每个 A–F 对都需要一个全新的框架通信域。

```mermaid
flowchart LR
  V["当前发送分工"] --> Q["本地 SQ"]
  Q --> W["WQE · 本地数据和远端位置"]
  W --> DB["Doorbell"]
  DB --> P0["peer 0 的指定窗"]
  DB --> P1["peer 1 的指定窗"]
  P0 --> CQ["完成与额度回收"]
  P1 --> CQ
  CQ --> Q
```

### 3.3 从发送到可以安全复用

1. 从当前队列可用空间核对提交额度。一个请求的描述可能占多个队列块，不能只数 token。
2. 保持 payload、元数据和地址描述有效，填妥 WQE 并按实现的顺序要求推进生产位置。
3. 通知硬件提交。doorbell 发出只代表启动了后续传输。
4. 在协议规定的边界等相关传输完成，保证接收端读取时数据可见。不同发送分工的结果需要按协议汇合。
5. 再发布 Ready 或回程完成。消费者不依据“某个发送核退出”猜测全体完成。
6. 只有最后读者与相关 DMA、队列、回程操作都不再引用旧内容，才能复写对应区域。

PA 与 DA 的窗口、工作状态和队列所有权分开。共享一张 F 不意味着两个未完成事务可以同时操作同一个生产指针。复用相同的物理执行核与复用未完成的队列是两件不同的事。

### 3.4 对端寻址和销毁

紧凑布局记录 `source_mask`、`local_stride`、`remote_stride`、`window_count`、`tokens_per_window` 和格式信息。远端偏移采用目标角色协商的步长。同一角色内使用已校验的一致几何；不同角色、A/F 两端的 stride 可以相差很大。不能把本卡 payload 的大小套在对端，也不能擅自给某一 peer 换一个更短的窗口。

关停顺序从停止新工作开始，保留已有事务所需的流、输入和 owner，等已接收的任务、结果和通信退出后再释放。退出验收同时看输出、每个 owner 的释放和服务退出状态。只检查回答文本会遗漏回程后的资源问题。


<a id="s4"></a>
## 4. 给每张卡做 HBM 预算

**先分开三本账。** 第一是 owner 注册的通信窗口，下文可以按字节精确推算。第二是每次调用或在途会话持有的 Tensor、队列资源和计算 workspace。第三是模型权重、KV Cache 和框架预留。把第一项当作整卡运行需求会严重低估。反过来，把包含在窗头里的控制区再加一次也会多算。

### 4.1 记录里究竟装了什么

固定几何为 H=4096、K=6，记录按 32 B 对齐。定义 `up(n,a) = ceil(n/a) × a`。下面写的是容量布局，偏移均相对于各段起点。DS 可以把激活和打包的 metadata 作为不同的传输段提交，不要求它们在 A 的输入 Tensor 里连续相邻。

| 记录或区段 | 有效内容 | 占用 | 生产方 → 消费方 |
|---|---|---:|---|
| BF16 激活 | 4,096 个 BF16 | 8,192 B | DS → DR |
| MXFP8 激活 | 4,096 个 E4M3FN | 4,096 B | A 量化、DS → DR、W13 |
| 路由头 | 6 个 INT64 ID 占 48 B，该段对齐到 64 B | 64 B | DS → DR |
| 权重及来源 | 6 个 FP32 加 1 个 INT32，共 28 B，尾部对齐 | 32 B | DS → DR，保留原路由次序 |
| MX 比例因子 | 128 个比例字节，传输视图每行 64 个 INT16 | 128 B | A 量化 → F 计算 |
| 回程激活 | 4,096 个 BF16，已做本地专家归并 | 8,192 B | CS → CR |
| 回程附带信息 | 6 个 FP32 所需空间按 32 B 对齐 | 32 B | CS → CR |

```text
route_bytes = up(up(6 × 8, 32) + 6 × 4 + 4, 32) = 96
B_bf16      = 8192 + 96                          = 8288 B
B_mxfp8     = 4096 + 96 + 128                    = 4320 B
R_return    = 8192 + up(6 × 4, 32)               = 8224 B
```

`sf` 的 INT16 是传输打包视图。把它数值转换成 half，或者按每个 INT16 只有一个 scale 解释，都可能破坏结果。回程仍为 BF16，因此更改去程格式不改变 A 注册的回程容量。记录容量也不能直接当成链路全部字节，控制写、包头、分段和实际有效行数需要另计。

### 4.2 一个注册窗的布局

```text
窗起点
  + 0                     工作区 / 同步信号 / 暂存
  + 9 MiB                 F Active 事务描述所在区域
  + 9 MiB + 32 KiB        RoleLayout 描述
  + 10 MiB                DispatchControl，含逐源计数和 Ready
  + DispatchControl 之后   ReturnControl、Credit 及 PA 轮次账本
  + 12 MiB                payload 数据区
下一个窗起点              当前窗起点 + 12 MiB + up(payload, 2 MiB)
```

这是协议视图，禁止根据图示自行拼接不相干的 Tensor。owner 的控制视图里有别名和偏移约束。以当前定义计算：

- 单源计数区 128 B、专家计数区 512 × 4 B、Ready 128 B，每源 2,304 B，最多 4 源共 9,216 B。预留长度按 ABI 上界，F 并不因此拥有 512 个业务专家。
- 普通回程控制 4 × 128 B = 512 B。其后是 128 B 信用记录。PA 的轮次账本相对回程区起点偏移 640 B，大小 1,152 B。PA 扩展回程控制一共覆盖 1,792 B，其中已经包含前述普通控制与信用区。
- 账本有两组交替使用的轮次信号，每组最多 4 个 F。两组信号不等于两块 32K 的数据区。
- 以上控制都在 12 MiB 内。依据为 [窗口定义](../../../csrc/npu/ascend_kernels/utils/op_kernel/cam_v2_role_layout.h)、[容量头](../../../csrc/npu/ascend_kernels/utils/op_kernel/afd_native_capacity.h)、[PA 轮次账本](../../../csrc/npu/ascend_kernels/utils/op_kernel/afd_native_pa_device_round.hpp) 和 owner 中的偏移断言。

### 4.3 计算公式

以下只适用于角色窗路径。设 P、D 是 PA 和 DA 的**物理源数量**，F 是 FFN 卡数，W 是每个 DA 源协商的窗口数。这里 A 总数 = P + D = F，物理 world 为 4 或 8。T = 32,768，U = 512，G = min(F,6)。B 根据去程格式选 8,288 或 4,320。R = 8,224。每 MiB 为 1,048,576 字节。

```text
S(x) = 12 MiB + up(x, 2 MiB)

每张 PA 的注册区 = S(T × G × R)
每张 DA 的注册区 = W × S(U × G × R)
每张 F 的 PA 区  = S(P × T × B)       当 P > 0
每张 F 的 DA 区  = W × S(D × U × B)   当 D > 0
每张 F 合计       = PA 区 + DA 区       未启用的角色按 0 计算
全机合计          = P × 单 PA + D × 单 DA + F × 单 F
```

为什么 A 乘 G？因为同一 token 在一张 F 上的有效路线先归并成一个向量。即使本地命中三个不同专家，也只从该 F 收到一行。为什么一张 F 的 PA 区乘 P？每个 PA 源都可能把整轮每个 token 的至少一条路由送到这一张 F，必须允许这些去重后的记录共存。每条专家展开行另由 DR 的计算输出负责。

**示例，2PA + 2DA + 4F，W=2，BF16。**

1. PA 的 payload 为 `32768 × 4 × 8224 = 1,077,936,128 B`，恰好 1,028 MiB，加窗头为 **1,040 MiB**。
2. 每个 DA 窗是 `512 × 4 × 8224`，约 16.06 MiB。向上对齐为 18 MiB，含窗头 30 MiB，两窗 **60 MiB**。
3. F 的 PA 区为 `S(2 × 32768 × 8288) = 530 MiB`。DA 每窗为 `S(2 × 512 × 8288) = 22 MiB`。每 F 合计 **574 MiB**。
4. 换成 MXFP8，F 的 PA 区 282 MiB，DA 每窗 18 MiB，每 F 合计 **318 MiB**。四张 F 合计节约 1,024 MiB。A 的回程空间保持原值。

### 4.4 不同部署的每卡速查表

单位 MiB。下表由上述公式计算，覆盖可表达的几何组合，不能把所有行都算作实模运行记录。横线代表该角色未启用。

| 拓扑 | W | 每 PA | 每 DA | 每 F · BF16 | 每 F · MXFP8 |
|---|---:|---:|---:|---:|---:|
| 2PA + 0DA + 2F | — | 526 | — | 530 | 282 |
| 0PA + 2DA + 2F | 1 | — | 22 | 22 | 18 |
| 0PA + 2DA + 2F | 2 | — | 44 | 44 | 36 |
| 0PA + 2DA + 2F | 3 | — | 66 | 66 | 54 |
| 1PA + 1DA + 2F | 1 | 526 | 22 | 290 | 164 |
| 1PA + 1DA + 2F | 2 | 526 | 44 | 308 | 180 |
| 1PA + 1DA + 2F | 3 | 526 | 66 | 326 | 196 |
| 4PA + 0DA + 4F | — | 1040 | — | 1048 | 552 |
| 0PA + 4DA + 4F | 1 | — | 30 | 30 | 22 |
| 0PA + 4DA + 4F | 2 | — | 60 | 60 | 44 |
| 0PA + 4DA + 4F | 3 | — | 90 | 90 | 66 |
| 2PA + 2DA + 4F | 1 | 1040 | 30 | 552 | 300 |
| 2PA + 2DA + 4F | 2 | 1040 | 60 | 574 | 318 |
| 2PA + 2DA + 4F | 3 | 1040 | 90 | 596 | 336 |

上表的八卡 BF16 双窗混部一行可与 [#729 记录的早期注册量](https://github.com/vllm-project/afd-plugin/pull/729) 交叉核对。超过已支持的地址几何时，光把公式中的 F 改大不够。尤其当 F 大于 K，需同时核实回程分组与写读索引是否已压缩。

### 4.5 还应给框架留多少空间

对于一个 F 的一次 DR，设 Q 为输出容量，M 为去重元数据的张量容量，取 `M = (world_size / 2) × kMaxTokensPerRank`。在 32K 编译配置中八卡 M=131,072。M 与本次实际收到的 token 数不同。

| 项目 | 该项 Tensor 大小 |
|---|---:|
| DR 的 BF16 x 或 MXFP8 x | Q × 8,192 B 或 Q × 4,096 B |
| DR 的 sf | BF16 占位 2 B，或 MXFP8 的 Q × 128 B |
| DR 的原权重 | Q × 4 B |
| DR 的反向映射 | M × (K+2) × 4 B |
| 专家组表、专家前缀、源前缀 | 本地专家数 × (8+4) B，再加 world_size × 4 B |
| 乘权后 BF16 张量 | 按路径预留 Q × 8,192 B |
| CS 返回给调用方的发送暂存 Tensor | 当前 binding 按 M × 8,224 B 创建 |

例如八卡 32K 构建，反向映射为 4 MiB，CS 暂存张量的逻辑大小可达 **1,028 MiB**。这个值尤其容易漏算。它不等于每个事务都实际发出了这么多数据，也不在每 F 574 MiB 的注册窗中。再加上 GMM 权重、激活、量化工作区、A 侧仍被 pending 持有的输入和输出，才接近运行所需内存。峰值要根据各 Tensor 同时存活的时段和分配器实测；不能简单把所有调用的历史分配量累加。

<a id="s5"></a>
## 5. 逐源发布、冻结和退役

### 5.1 从 A 看一笔工作

```mermaid
stateDiagram-v2
  [*] --> Free
  Free --> Reserved: 为当前代际保留窗口
  Reserved --> Writing: 写远端激活和路由
  Writing --> Published: 提交计数和 Ready
  Published --> Writing: PA 尚有下一轮且旧轮可复写
  Published --> Returned: 所需回程满足
  Returned --> Reduced: CR 归并并写出
  Reduced --> Free: 退役本窗口
```

不能只看一个布尔 flag。某个地址可能保存上次使用的有效数据。控制记录包含完整代际、层槽以及 PA 所需的基础代际、轮号、微批长度和轮长。接收方先确认记录属于本次，再按规定顺序读取计数和数据。控制可以是有效的零行到达。未发布、已发布但目标 F 零命中、发布后已被消费是不同状态。

### 5.2 从 F 看一笔工作

```mermaid
stateDiagram-v2
  [*] --> Observed: Poll 发现候选
  Observed --> Observed: 缺依赖或暂未入选
  Observed --> Selected: Scheduler 绑定成员
  Selected --> Materialized: DR 完成并发布本片
  Materialized --> Computing: 专家计算
  Computing --> Returned: 乘权并执行 CS
  Returned --> Selected: PA 尚有下一片
  Returned --> Retired: 本轮结束
  Retired --> [*]
```

这是逻辑状态图，便于区分数据依赖与协议字段。图中的 Computing 表示实际计算时段，无须额外下发名为 ComputeReady 的算子。会话在同一流上按顺序衔接，跨流时要保证生产流对消费流可见。模型层、所选源、窗口、原始路由和代际都必须来自同一次冻结。

| 信息 | 写入或更新者 | 消费者 | 保证什么 |
|---|---|---|---|
| 激活、scale、路由和计数 | DS | Poll / DR | 本次去重来多少条、各专家要展开多少行 |
| Ready | DS 在对端发布 | Poll 与接收校验 | 对应源和代际可以开始观察 |
| 首次到达时间 | Poll | Scheduler、诊断 | 同一代际重复观察保留首次到达依据 |
| 选择、层槽、窗口代际 | Scheduler | DR、CS、服务循环 | 下游使用一致的成员，不能临时改选 |
| 前缀、组表、行权重、逆映射 | DR | GMM、乘权、CS | 确定行归属、有效边界及回程定位 |
| 回程部分和 | CS | CR | 同一 token 在该 F 的路线已按次序处理 |
| Done / Consumed | F 侧收尾路径 | A 侧轮次与回程逻辑 | 分别处理回程完成和源窗后续复写所需的证明，具体字段随模式变化 |
| 信用与本地退休 | A 侧回程或对应会话 | 后继调用 | 原内容不再被当前工作使用 |

普通 DA 回程按窗口对代际，PA 扩展协议另有轮次账本。不要把所有模式理解为每片都独立发一组 Done、Consumed、Credit。中间计算片只推进冻结计算的游标，过早发最终回执会使数据仍被读时遭到覆盖。

### 5.3 独立进展的条件

F 只能消费已选中且满足合同的成员。两个 TP 源属于同一 PA 任务时，任意一方晚到都可能阻止这笔 PA 被选择；已就绪且容量允许的 DA 仍可被选。若某源确实无有效 token，也必须按协议表达零工作，不能把网络延迟当作零行。各 F 可能在不同时间完成同一源的不同数量计算片。A 等自己需要的 F 回程，不要求无关请求推进到相同逻辑阶段。


<a id="s6"></a>
## 6. 算子接口字典

[跳至 DS](#ds-v2) · [DR](#dr-v2) · [CS](#cs-v2) · [CR](#cr-v2) · [Poll / Scheduler](#poll-v2)

主入口属于 `torch.ops.afd_async_op_lib`，辅助入口属于 `torch.ops.afd_ascend`。以下签名由该版本 [Torch binding](../../../csrc/npu/pybind/torch_binding_cam_v2.cpp) 提取，仅调整换行。`Tensor(a!)` 等是可写别名标注，`?` 表示该形参允许传 `None`，具体模式仍有额外限制。Python 位置参数中的可选 Tensor 若无默认值仍需占位。

记 `Pworld` 为 4 或 8，`A = F = Pworld/2`，`E = 512/Pworld` 为本 F 专家数，`L` 为 A 输入 Tensor 的物理行数，`N` 为有效 token 数。`L ≥ max(1,N)`。`Q` 是本次 DR 输出行容量，`M` 见第 4 章。`B8` 表示 owner 提供的连续一维 NPU uint8 视图。全部参与同一次调用的 Tensor 必须位于正确设备。维度相同不能代替存储位置、连续性、对齐和生命周期检查。

<a id="ds-v2"></a>
### 6.1 DS · afd_async_dispatch_send_arch35_v2

```text
afd_async_dispatch_send_arch35_v2(Tensor x,
    Tensor sf,
    Tensor topk_idx,
    Tensor topk_weights,
    Tensor(a!) buffer,
    Tensor(b!) workspace,
    Tensor(c!) context,
    Tensor(d!) control,
    Tensor(e!)? credit,
    int physical_ranks,
    int rank,
    int num_tokens,
    int generation,
    int model_layer,
    int pa_comm_round_tokens=0) -> (Tensor, Tensor)
```

| 输入 | 类型或形状 | 来源、语义与限制 |
|---|---|---|
| `x` | BF16 或 float8_e4m3fn [L,4096] | A 的连续激活。MX 模式先量化，DS 不再对已量化数据做一次相同量化。 |
| `sf` | INT16 [L,64] 或 [1,1] | 对应 MX scale 的打包视图。BF16 传二维单元素占位，不能省略参数。 |
| `topk_idx` | INT64 [L,6] | 连续，通信命名空间内的专家 ID。无效位置 -1。会话已平移时不要重复加偏移。 |
| `topk_weights` | FP32 [L,6] | 原 k 上的权重，与 ID 一一对应。不要先按目标 rank 重新排序后丢掉 k。 |
| `buffer` | B8，可写 | A 注册区的本地数据视图，在角色窗中容纳回程。远端写入目标由 owner 上下文给出。 |
| `workspace` | B8，可写 | 当前 owner 的工作空间。单个未完成的发送不得被另一事务无条件复用。 |
| `context` | B8，可写 | owner 的设备通信上下文，含 peer 和队列资源。不同于框架层的请求上下文。 |
| `control` | B8，可写 | 对应 Dispatch 控制区，参与计数和 Ready 的寻址。 |
| `credit` | B8 或 None，可写 | PA 设备分轮要求同一注册布局的 slot credit。紧凑 DA 传 None。 |
| `physical_ranks` | int | 所有 A 加所有 F 的数量。不要只传 EP 大小。 |
| `rank` | int | 当前物理 A，范围 [0,A)。 |
| `num_tokens` | int | 本次有效输入 N。紧凑 DA 不超过 512，PA 设备轮不超过 32,768。N=0 仍保留占位行。 |
| `generation` | int | 当前非零票据。设备分轮传基础代际，后续保留足够不回绕的序号空间。 |
| `model_layer` | int | 会话根据实际模型层查得的层槽。非负且在双方注册的层表中有效。 |
| `pa_comm_round_tokens` | int，默认 0 | 非零启用设备 PA 轮。DA 和非 PA 设备轮路径用 0。框架 PA 默认给 32,768。 |

**返回**　`dst_slot` 和 `dst_gsge` 均为 INT32 [L,6]。它们是设备发送使用的定位及描述信息。框架保留与这笔发送关联的临时存储，直到对应回程安全退休。它们不是 DR 的 Python 输入。F 收到的是远端注册区中的数据与控制。

**典型错误**　只保留原 BF16 x，却提前释放量化后的 x 和 sf；传入上一轮的 topk；将有效行数作为物理存储长度随意裁剪；把来自两个 owner 的 credit 与 control 拼在一起。这些问题都可能只在连续微批时暴露。

<a id="dr-v2"></a>
### 6.2 DR · afd_async_dispatch_recv_arch35_v2

```text
afd_async_dispatch_recv_arch35_v2(Tensor buffer,
    Tensor(a!) workspace,
    Tensor(b!) rank_prefix,
    Tensor(c!) expert_prefix,
    Tensor(d!) context,
    Tensor control,
    Tensor(e!)? group_list,
    int physical_ranks,
    int rank,
    int rows,
    bool fp8,
    int mode,
    int expected_sources=0,
    int generation=0) -> (Tensor, Tensor, Tensor, Tensor)
```

| 输入 | 类型或形状 | 来源、语义与限制 |
|---|---|---|
| `buffer` | B8 | F 本地接收区。包含已发布的数据，布局由当前角色、源数、格式决定。 |
| `workspace` | B8，可写 | F 活跃事务和计划所在区域。与接收数据、前缀独立。 |
| `rank_prefix` | INT32 [Pworld]，可写 | 调用者分配。DR 写来源记录边界，CS 复用同一笔前缀。有效部分按当前模式解释。 |
| `expert_prefix` | INT32 [E]，可写 | 第 e 个专家有效行的结束位置，已含前面专家的 padding。并非每专家独立计数。 |
| `context` | B8，可写 | F 设备上下文，必须与 buffer 所属 owner 一致。 |
| `control` | B8 | 逐源计数和发布信息。读取前先确定选择与代际。 |
| `group_list` | INT64 [E]，可写，可选 | 向 GMM 提供逐专家对齐后的物理行数。模式 2 必传，紧凑 DA 可传，接受 None 的旧调用保留。不能与其他输入重叠。 |
| `physical_ranks` | int | 等于当前通信 world。 |
| `rank` | int | 物理 F，范围 [A,Pworld)。 |
| `rows` | int | 输出容量 Q。分片模式要求正数、32 行对齐并受编译上界限制。不是收到的去重记录数。 |
| `fp8` | bool | 按实际协商结果解释接收记录。错误选择会同时改变行跨度、输出类型和 scale 解码。 |
| `mode` | int | 来源的确定方式。正式 PA 使用 2，DA 使用 3。 |
| `expected_sources` | int，默认 0 | 显式模式的来源位图，非来源总数。冻结模式必须为 0。 |
| `generation` | int，默认 0 | 显式路径的期望代际。冻结模式填 0，实际代际从已绑定事务读取。 |

| 按返回次序 | 类型及容量 | 用法 |
|---|---|---|
| `recv_x` | BF16 或 E4M3FN [Q,4096] | 分专家的计算输入，只按有效专家布局访问 |
| `recv_sf` | INT16 [Q,64] 或 [1,1] | MX 模式按展开行对应，BF16 为占位 |
| `recv_weights` | FP32 [Q] | 每个有效展开行对应一个原 k 权重 |
| `recv_metadata` | INT32 [M,8] | 每个去重记录保留来源信息和 K 个路由行映射，供 CS 找回各路线。容量 M 与 Q 不能互换 |

前缀与组表通过原地参数返回。若只保存返回的四个 Tensor 而未保留对应的 `rank_prefix`，回程会缺失来源分段。DR 只对已物化的当前片负责，未使用的容量尾部不构成有效计算行。

<a id="cs-v2"></a>
### 6.3 CS · afd_async_combine_send_arch35_v2

```text
afd_async_combine_send_arch35_v2(Tensor x,
    Tensor weights,
    Tensor metadata,
    Tensor rank_prefix,
    Tensor(a!) buffer,
    Tensor(b!) workspace,
    Tensor(c!) context,
    Tensor return_control,
    int physical_ranks,
    int rank,
    int mode,
    int expected_sources=0,
    int generation=0) -> Tensor
```

| 输入 | 类型或形状 | 来源、语义与限制 |
|---|---|---|
| `x` | BF16 [Q,4096] | 输入为乘完一次权重并舍入的本片专家结果。GMM2 的原始输出不能直接当作这个参数。 |
| `weights` | FP32 [Q] | DR 保留的原权重附带数据。保留此参数不表示 CS 再乘一次。 |
| `metadata` | INT32 [至少 M,8] | DR 反向映射。包含返回定位与每个有效 k 的行位置。 |
| `rank_prefix` | INT32 [Pworld] | 同一次 DR 产生的源记录前缀。 |
| `buffer` | B8，可写 | 当前 F 的注册视图。结合对端信息定位 A 的回程区。 |
| `workspace` | B8，可写 | 读取冻结状态、来源范围与当前片，推进续片或最终退役。 |
| `context` | B8，可写 | 设备发送路径、目标 peer 及提交完成资源。 |
| `return_control` | B8 | 回程控制视图，参与定位目标完成信号。PA 使用扩展布局。 |
| `physical_ranks`、`rank` | int | 与当前 F 的 DR 完全一致。 |
| `mode` | int | 对应同一笔 DR 的来源模式。 |
| `expected_sources` | int，默认 0 | 显式模式使用来源位图；冻结模式保持 0。 |
| `generation` | int，默认 0 | 显式发送需有效代际；冻结模式使用绑定的逐窗值，参数为 0。 |

**返回**　`send_buffer` 为 UINT8 [M,8224] 的设备发送暂存。它不代表 A 的最终输出。不要另做一遍由 Python 向 A 的发送。复用或释放必须遵守实际执行流和数据传输完成条件。

<a id="cr-v2"></a>
### 6.4 CR · afd_async_combine_recv_arch35_v2

```text
afd_async_combine_recv_arch35_v2(Tensor topk_idx,
    Tensor buffer,
    Tensor(a!) context,
    Tensor(b!) return_control,
    Tensor(c!)? credit,
    int physical_ranks,
    int rank,
    int num_tokens,
    int expected_f,
    int generation,
    int pa_comm_round_tokens=0) -> (Tensor, Tensor)
```

| 输入 | 类型或形状 | 来源、语义与限制 |
|---|---|---|
| `topk_idx` | INT64 [L,6] | 与发送时相同的通信路由，保持原 k 顺序及生命周期。PA 账本还保留原路由地址。 |
| `buffer` | B8 | 当前 A 对应窗口的回程数据。PA 覆盖整个微批，DA 按独立窗取。 |
| `context` | B8，可写 | 同一 owner 的设备上下文。 |
| `return_control` | B8，可写 | 每个期望 F 的完成代际及 PA 轮次记录。 |
| `credit` | B8 或 None，可写 | PA 对照同一窗信用信息，紧凑 DA 为 None。 |
| `physical_ranks`、`rank` | int | 与对应 DS 的物理 world、A rank 一致。 |
| `num_tokens` | int | 原始微批有效行数，不能只取最后一轮的长度。 |
| `expected_f` | int | 以相对 F 编号构造的位图。全参与时取 `(1 << F) - 1`，四张 F 是 15。 |
| `generation` | int | 与当前 DS 对应的代际，PA 设备轮对应基础代际。 |
| `pa_comm_round_tokens` | int，默认 0 | 与 DS 一致。DA 用 0，PA 按原轮长解释数据和账本。 |

**返回**　BF16 [L,4096] 的合并结果和 FP32 [L,6] 的权重附带输出。模型消费前 N 行。第二个返回值不能再次用于给合并后的激活乘权。L>N 时，调用方负责恢复掩码或补齐约定。

### 6.5 DR 和 CS 共享的模式编码

| mode | binding 内名称 | 应用 |
|---:|---|---|
| 0 | Explicit | 显式传源掩码与代际的兼容路径 |
| 1 | Scheduled | 从冻结信息拿成员的路径 |
| 2 | Prefill | 正式 PA 自动规划当前片。DR 提供组表，CS 推进续片 |
| 3 | Decode | 正式 DA 选择独立窗口，按每个窗口自己的代际返回 |
| 4 | ComputePiece | 消费已经准备好的片描述，用于分步或专项路径 |

模式 1–4 统一要求 `expected_sources=0` 且 `generation=0`。这些值表明从冻结描述取真实信息，不能用它们表示一个真实的零代际业务。不同模式各有可接受的 buffer 规模，不保证一个模式下初始化的资源能直接传给另一模式。

<a id="poll-v2"></a>
### 6.6 时间戳 Poll 和设备参考 Scheduler

```text
cam_afd_ffn_poll_timestamp_v2(Tensor pa_control,
    Tensor pa_workspace,
    Tensor da_control,
    Tensor da_workspace,
    Tensor(a!) timestamps,
    int physical_ranks,
    int pa_mask,
    int da_mask,
    int model_layers) -> Tensor
```

```text
cam_afd_ffn_reference_scheduler_v2(Tensor(a!) pa_workspace,
    Tensor(b!) da_workspace,
    Tensor poll,
    int physical_ranks,
    int pa_mask,
    int da_mask,
    int model_layers,
    int da_capacity) -> (Tensor, Tensor)
```

| 参数 | 含义 |
|---|---|
| `pa_control`、`da_control` | 对应角色接收控制面。只观察允许参与的源。禁用角色时由会话提供合法占位视图并清空掩码。 |
| `pa_workspace`、`da_workspace` | 对应角色 owner 工作区。Poll 获取观察依据，Scheduler 写入所选事务的冻结状态。 |
| `timestamps` | 固定 INT64 状态向量，最大 16 个观察位置，每个 8 个 64 位字。保留同一代际首次观察状态。 |
| `physical_ranks` | 4 或 8。决定物理源数及 DA 位图分组宽度。 |
| `pa_mask` | PA 的物理 A 源位图，低 A 位有效。 |
| `da_mask` | 每一窗一组 A 位。源 s 的第 w 窗使用位 `w × A + s`。 |
| `model_layers` | 已注册模型层槽数，当前参考入口检查 1…64。 |
| `poll` | 同次 Poll 返回的定长快照，不可与其他配置或上一轮的掩码拼接。 |
| `da_capacity` | DA 可用的展开行容量。当前计划使用物理对齐后的约束。 |

Poll 同时观察 Ready、记录首次时间戳并按专家统计生成有序候选。它不领取或消费事务。参考 Scheduler 校验快照并决定本次选择。数据结构参见 [Poll ABI](../../../csrc/npu/ascend_kernels/utils/op_kernel/cam_v2_mq_poll_abi.h)。

| 数据 | 固定布局 | 读取重点 |
|---|---|---|
| 观察项 | 64 B，8 个 64 位字段 | 代际、首次周期、层槽、token 数、PA 基础代际、轮号、微批长度和轮长 |
| 候选 | 每行 112 B，最多 1,024 行 | 专家、来源、层、到达时间、窗口及数量。输入地址字段不能被当作可信指针 |
| 已选行 | 每行 56 B，最多 512 行 | 由调度器写出，核对选中数再消费 |
| pick | 5 个 INT64 | 依次为代际、选择位图、状态、层槽、DA 选择信息。Idle=0、Picked=1、坏快照=-2、容量错误=-3 |

同一代际轮询多次，不能不断改写首次观察时间来重置排队先后。对 PA 保持冻结的来源和续片位置；对 DA 按选择的每个成员独立核对其窗口。选择记录中代表事务的序号，不得用来覆盖所有成员自己的代际。

### 6.7 为什么仓库里还有其他算子

| 入口 | 用途与判断 |
|---|---|
| `afd_ffn_poll_v2`、`afd_ffn_scheduler_v2` 及 layered、DA 变体 | 既有/兼容控制路径。按会话配置判断。启用时间戳参考路径后不需要先走一遍旧 Poll。 |
| `afd_ffn_piece_plan_v2` | 单独生成或检查计算片计划。正式 PA 的 mode=2 DR 内部已经负责规划。 |
| `afd_ffn_queue_audit_v2` | 诊断队列资源和状态。不是每层计算的固定节点。 |
| `afd_dispatch_recv_*`、`afd_combine_send_*` 等分支入口 | 兼容、分步验证及专项测试。外部集成优先按四主入口和对应会话使用。 |
| `grouped_matmul_layered`、`gmm_swiglu_quant_v2_layered` | 属于计算算子。后者的 v2 是已有计算命名的一部分，和通信四入口各自独立。 |

判断一条路径是否真正执行，有三层证据。schema 存在说明注册成功。实际进程加载正确动态库说明具备调用条件。调用栈、设备任务、匹配的输入输出及完成回执才能证明本次实际执行。


<a id="s7"></a>
## 7. 从 topk_idx 手算一遍 DS、DR、CS、CR

下面先用 4 个 token、8 个业务专家、2 张 F、K=3 解释索引。F0 拥有 e0…e3，F1 拥有 e4…e7。为便于读表省略物理专家偏移。它是教学例子；已交付的算子仍要求 H4096、K6 和 256 个活跃专家。

| token | k0 | k1 | k2 | 权重 | 目标 F 列表 |
|---|---:|---:|---:|---|---|
| t0 | 0 | 2 | 5 | 0.2, 0.3, 0.5 | F0, F0, F1 |
| t1 | 4 | 1 | 6 | 0.5, 0.25, 0.25 | F1, F0, F1 |
| t2 | 3 | 7 | -1 | 0.4, 0.6, 0 | F0, F1, 无 |
| t3 | 0 | 1 | 2 | 0.25, 0.25, 0.5 | F0, F0, F0 |

### 7.1 DS 计算谁收几条记录

逐个有效 k 可以得到本地专家计数。再对同一 token 的目标 F 去重，得到每个目标的接收记录数。两种计数的用途不同。

| 目标 | 实际收到的激活 | 专家计数 | 有效展开行 |
|---|---|---|---:|
| F0 | t0、t1、t2、t3 | e0=2, e1=2, e2=2, e3=1 | 7 |
| F1 | t0、t1、t2 | e4=1, e5=1, e6=1, e7=1 | 4 |

共 11 个有效 k，跨卡只需 7 条去程激活记录。t0 给 F0 的激活只有一份，仍携带区分 e0 和 e2 的路由信息。t3 在 F1 完全无路由。协议还需要对应的计数和控制发布，不能把 7 条记录直接当作全部网络流量。

```mermaid
flowchart LR
  X["t0 的 x 和 3 条路由"] --> A["F0 收 1 份 x"]
  X --> B["F1 收 1 份 x"]
  A --> E0["e0 · k0"]
  A --> E2["e2 · k1"]
  B --> E5["e5 · k2"]
  E0 --> U["F0 本地归并"]
  E2 --> U
  E5 --> V["F1 单路返回"]
  U --> R["A 上 t0 的最终结果"]
  V --> R
```

### 7.2 DR 确定最终计算行

设 `n[e]` 是此次被选择的所有成员在本 F 专家 e 上的路线数。定义专家的起始位置、有效结束位置和下一专家起点。

```text
begin[0]   = 0
end[e]     = begin[e] + n[e]
begin[e+1] = up(end[e], 32)
group[e]   = begin[e+1] - begin[e]
```

F0 的一种合法展开顺序如下。同一专家内部的具体顺序应按原始 token 和元数据核对，不能依赖下表碰巧使用的物理位置。

| 专家 | 有效行及其来源 | expert_prefix | group_list |
|---|---|---:|---:|
| e0 | 0=t0/k0，1=t3/k0 | 2 | 32 |
| e1 | 32=t1/k1，33=t3/k1 | 34 | 32 |
| e2 | 64=t0/k1，65=t3/k2 | 66 | 32 |
| e3 | 96=t2/k0 | 97 | 32 |

于是 4 条去重接收记录变成 7 条有效行，物理上占 128 行。若只从 `expert_prefix[-1]` 读到 97 就分配 97 行，会漏掉最后一个专家的对齐尾部。若用组表求和得到 128，再把 128 当作有效路线数算带宽，也会高估业务工作量。

DR 为什么不能直接使用某个 A 发过来的最终前缀？DS 知道的是本源发往某一 F 的分布。F 要到确定本次参与源、窗口、代际和本片范围后，才知道最终直方图。DR 复用源端统计做能否整批装下的判断，必要时再按完整 token 边界规划。此处计算的是被选成员的布局。

### 7.3 CS 如何找到 t0 的行

继续看 F0。DR 已经生成从去重记录到专家行的映射。对 t0，它能找到 k0 的第 0 行和 k1 的第 64 行。k2 在另一张卡。CS 按记录访问这些已经乘权的行，形成本卡的结果。它还需要源记录边界、该轮起点及原 token 位置，才能写回正确的 A 与正确的窗口。

```text
逻辑记录位置 = 本轮起点 + 原始 token 在本轮中的相对位置
回程行号     = 本 F 的回程组号 × 该模式的 token 跨度 + 逻辑记录位置
数据地址     = 目标窗 payload 基址 + 回程行号 × R_return
```

在当前紧凑拓扑，组号可由物理 F rank 减去 A 数得到。PA 的整批回程要加上轮次起点。DA 由所选成员决定目标窗口，不能把第 1 窗的记录写进第 0 窗。以上是逻辑公式，实际地址还须使用对端注册视图、合法边界和随 WQE 提交的传输信息。

### 7.4 CR 用什么顺序合并

t0 中 F0 最后出现于 k1，F1 最后出现于 k2，先 F0 后 F1。t1 的 F0 最后出现于 k1，F1 最后出现于 k2，尽管首个专家在 F1，最后仍是 F0、F1。对于三张及以上 F，顺序在某些输入中会改变舍入结果。CR 使用原路由恢复这个顺序。每个有效 token 仅取命中的组，不能将未写的回程槽作为零初始化的可信输入。

<a id="s8"></a>
## 8. PA 的两层分轮

通信轮决定 F 接收窗何时能复写，计算片决定一次能交给专家计算多少物理行。一次 DS 可能只有一轮但需要很多计算片，也可能有多轮、每轮却只需一片。两个开关必须分别记录。

### 8.1 第一层发生在 DS 内

设有效输入 N，单轮上限 C。正数 token 的轮数为 `ceil(N/C)`。设备协议对零 token 仍保留一次控制轮。示例 N=257、C=128。

| 轮号 r | 原始 token 下标 | 有效条数 | F 接收窗 | A 回程位置 |
|---:|---|---:|---|---|
| 0 | 0…127 | 128 | 本源段起点开始 | 每个 F 组的 0…127 |
| 1 | 128…255 | 128 | 上轮释放后从本源段起点复写 | 每个 F 组的 128…255 |
| 2 | 256 | 1 | 再次复写同一段 | 每个 F 组的 256 |

```mermaid
sequenceDiagram
  participant A as 一次 DS
  participant F as F 的 PA 输入窗
  participant W as A 的整批回程窗
  participant R as 一次 CR
  A->>F: r0 · 128
  F->>W: 结果写到 0 至 127
  F-->>A: r0 完成，可覆盖输入
  A->>F: r1 · 128
  F->>W: 结果写到 128 至 255
  F-->>A: r1 完成，可覆盖输入
  A->>F: r2 · 1
  F->>W: 结果写到 256
  W-->>R: 保留完整的 257 个 token
```

在串行 DS→CR 的组织中，如果 A 只留一轮回程，又要求先由 CR 消费旧结果才能发下一轮，DS 会在首轮阻塞，CR 还排在它后面。整批回程空间解除了这个环。F 仍只需要一份对应源的输入窗。

每笔 PA 给基础代际保留 `span = ceil(32768 / C)` 个编号。会话可按 `1 + sequence × span` 生成下一笔起点。即使实际只发一轮也不要用本次短批的实际轮数随意覆盖后续的保留区间。通信双方必须对 C 一致，非零基础代际加保留跨度不能溢出。完整检查见 [容量和代际函数](../../../csrc/npu/ascend_kernels/utils/op_kernel/afd_native_capacity.h)。

### 8.2 第二层发生在冻结后的 F 端

每 token 在本 F 可能命中 0 至 K 个专家。设本次规划的源数 p，单轮容量 C，FFN 大小 F，容量倍数 α，后端提供的可用上限为 Qmax，按当前 32 行对齐。参考会话使用如下估算。

```text
Qbalance = up(ceil(p × C × K × α / F), 32)
Qdefault = min(Qmax, max(K × 32, Qbalance))
Qused    = 显式设置的 PA_QALLOC，或 Qdefault
```

最小 192 行允许单个 token 的六条路线各落到一个未启动的专家。配置仍要满足对齐、后端容量和参数校验。Qmax 由后端可用行数和编译支持的最大展开范围共同决定。配置值基于容量而非某轮最后只收到一个 token 的实际长度。参考实现用十进制数的精确比值计算，避免浮点边界多出一个对齐块。

两源 PA、C=128、K=6、F=4、α=1.2 时，均值为 384 行，乘倍数后为 460.8，向上对齐得到 480 行，假设 Qmax 足够。若 64 个活跃本地专家各只有 6 条路线，实际物理行达 2,048，仅按 384 条有效路线判断会溢出。这也是小批均匀路由仍可能触发多片的原因。

**独立 DP 的细节。** 在该合入点，DP2/TP1 将 PA 事务按独立来源冻结。显式传入容量倍数时，参考会话按 p=1 计算；未显式设置倍数时，为兼容已有分配仍按 PA 掩码所含源数预算。故在这一部署下，省略变量与显式写 1.2 可能得到不同的预留值。见 [会话初始化和 _reference_capacity](../../../afd_plugin/connectors/npu/async_cam_runtime/cam_v2_a5_pd_session.py)。

### 8.3 怎样选择一个安全的计算片

计算某个候选集合的成本为 `Σₑ up(n[e],32)`。计数为零的专家成本为零。如果整轮在 Q 内可一次完成，避免额外拆开。如果超限，规划必须在完整 token 边界停下。把一个 token 对本 F 各专家的增量记为 Δ，加入它带来的额外容量是：

```text
增量 = Σₑ ( up(n[e] + Δ[e],32) - up(n[e],32) )
可纳入条件 = 目前物理行数 + 增量 ≤ Qused
```

例如一个专家当前已有 31 行，再增加 1 行不会改变物理分配；从 32 增至 33 却要新增 32 行。正在选择的 token 还可能同时命中另一位此前为空的专家。只判断当前有效 token 数，无法覆盖这两个条件。

```mermaid
flowchart TD
  S["冻结本轮来源、层和代际"] --> H["统计剩余范围和对齐成本"]
  H --> B{"整轮剩余能放下吗"}
  B -->|是| All["本片覆盖全部剩余记录"]
  B -->|否| Part["选择可装下的完整 token 范围"]
  Part --> Check{"是否有进展"}
  Check -->|否| Fail["报告错误，禁止假完成"]
  Check -->|是| DR["展开并发布实际行表"]
  All --> DR
  DR --> FF["计算、乘权、CS"]
  FF --> Last{"是否末片"}
  Last -->|否| Next["保存下一片游标和代际"]
  Next --> H
  Last -->|是| End["回传收尾并允许该轮退役"]
```

不能把同一个 token 在同一 F 上的路线拆到两个独立舍入的部分和中。各 F 的局部路线分布不同，允许有不同的切点。语义约束针对每个 (token,F) 的完整性，不要求不同 F 逐片同步。

### 8.4 怎样用一个具体路由检查第二层

取真实 K=6、4 张 F。只观察 F0。设 Q=192，本地有足够多个不同专家，t0 的六条有效路由均指向本地 e0…e5，t1 指向 e6…e11，t2 又指向 e6…e11。其他来源在该 F 上均无有效贡献。三个 token 可以在同一通信轮。

| 扫描到 | 若纳入当前片会占多少行 | 处理 |
|---|---:|---|
| t0 | 6 × 32 = 192 | 可以纳入第 1 片 |
| t1 | 12 × 32 = 384 | 超出，不能只纳入其中部分 k。第 1 片结束 |
| 从 t1 继续 | 6 × 32 = 192 | 纳入第 2 片 |
| t2 | 仍为 6 × 32 = 192 | 同样的六个专家各从 1 行增到 2 行，物理容量不增加 |

有效路线只有 18 条，但两张组表各占 192 行。第一次 CS 结束后要保持同一输入窗，第二次 CS 结束后才退休这一轮。这个例子说明第二层的片数不能用 `ceil(有效路线数/Q)` 推出。实际多源的选择顺序还须遵循冻结计划。复现时要记录每片的源范围和组表，不能只对照最终计数。

### 8.5 配置实际从哪里生效

| 配置入口 | 约束 | 谁读取 | 沿途如何生效 |
|---|---|---|---|
| `AFD_CAM_V2_A5_PA_ROUND_TOKENS` | 默认 32768，范围 1…32768 | 会话 | 写入协商，DS/CR 的 `pa_comm_round_tokens`，设备按真实 N 推进 |
| `AFD_CAM_V2_A5_PA_COMPUTE_CAPACITY_FACTOR` | 默认 1.2，有限值 [1,K] | 会话 | 换算为物理行容量，影响 DR 的 `rows` 和相关输出分配。它不是一个传给 DR 的浮点形参 |
| `AFD_CAM_V2_A5_PA_QALLOC` | 显式整数，32 对齐，介于 192 和 Qmax | 会话 | 直接决定 PA 行数。不能同时设置倍数 |
| `rows`、`mode=2` | 当前片容量、冻结 PA 方式 | DR | 基于当前记录和冻结游标物化本片，实际处理范围由设备决定 |

**建议排查顺序。** 先读实际配置与启动协商，再看 N 和通信轮号，再看每 F 的 Q、有效行和对齐行，最后比对每片前后游标。若直接比较 DS 次数与 DR 次数，很容易把正确续片当成重复执行。减小 C 可以制造分轮测试；当前布局仍按 32K 预留 PA 物理区，单改环境变量不会缩小注册量。

<a id="s9"></a>
## 9. DA 多窗口及共享 FFN

### 9.1 为什么每个在途微批独占一个窗

DA 每个源每个微批最多 512 个 token，不走 PA 通信轮或 PA 计算续片。微批 i 的激活、逆映射和回程票据必须一直对应原窗口。两个微批尚未退役时，不能为了发第三个微批覆盖第一个。

当前紧凑配置支持 1、2 或 3 个独立窗。`AFD_CAM_V2_A5_DA_DUAL_WINDOW=1` 是这一套多窗路径的历史开关名，不把窗口数强制固定成 2。实际 DA 源若使用微批切分，上报 `parallel.num_ubatches`；否则上报 1。PA 和 F 不冒充 DA 源报数。各 DA 源的窗口配置应相符，F 按协商结果建立相应窗口，见 [Connector 的启动逻辑](../../../afd_plugin/connectors/npu/async_cam.py)。

```mermaid
sequenceDiagram
  participant D as 同一个 DA 源
  participant U as 窗 0
  participant V as 窗 1
  participant F as F 服务
  D->>U: 微批 a · 代际 g
  D->>V: 微批 b · 代际 h
  U->>F: a 被选中
  F-->>U: 返回并完成 g
  U-->>D: a 的 CR 取走结果
  D->>U: 后继任务 c · 新代际
  Note over V: b 仍持有 h
  V->>F: b 按原票据执行
  F-->>V: 返回并完成 h
```

这里的新代际只代表本索引在上一笔完整退休以后再次使用。若部署中有三个同时在途的微批，应协商三窗，不能依赖两个槽轮转去覆盖一个仍在使用的微批。

### 9.2 源位图怎么读

在 2PA + 2DA + 4F 下，A=4。PA 物理源 0 和 1 的 mask 为 0x3。DA 物理源 2 和 3 的基础 mask 为 0xC。启用双窗后为 `0xC | (0xC << 4) = 0xCC`，三窗则为 0xCCC。位图表示允许观察的候选，不代表全部窗口都已就绪或一定被同一次调度选走。

每个 DA 窗独立保留 generation。一笔选批可以包含不同来源的成员。事务摘要中的某个代表值不能代替每个成员原来的票据。验证时必须用来源、窗号、代际和层槽联合定位。如果只核对低 32 位，跨代迟到结果可能误匹配。

### 9.3 两个 Attention 部署方式

| 项目 | DP1 / TP2 | DP2 / TP1 |
|---|---|---|
| PA 物理 rank 0、1 | 一组的两个参与者 | 两个独立 DP |
| DA 物理 rank 2、3 | 一组的两个参与者 | 两个独立 DP |
| PA 选择 | 按必需成员合同等待 | 不能将两个独立 DP 的不同请求强拼成同一 PA 事务 |
| 适用范围 | 默认布局 `dp1` | `dp2_tp1` 仅在紧凑 2PA+2DA+4F 条件下适用 |

F 的 EP4 放置不随上述两种方式改变。PA 来源晚到时，另一个已完整就绪的 DA 工作可以先被调度。参考会话中，若已经保存了待续 PA 选择，下一次选择会优先沿用这笔事务。不能由“DA 在 PA 缺源时先返回”推出“运行中的 PA 可以在任意点被打断”。

<a id="s10"></a>
## 10. MXFP8、设备选层和数值语义

### 10.1 把三种精度选择分开

| 问题 | 选择位置 | 对系统的影响 |
|---|---|---|
| 如何传激活 | DS 之前的会话和 owner 协商 | 决定去程记录、F 接收窗、DR 输出及 scale |
| 专家权重如何存储 | 模型加载和计算后端 | 决定每层权重、scale、NZ 物理布局以及计算实现 |
| 用谁的权重计算 | 本次冻结事务的 layer slot | 决定 W13 和 W2 使用哪套指针，不能由到达顺序猜测 |

```mermaid
flowchart LR
  X["BF16 原激活"] --> M{"去程格式"}
  M -->|BF16| S1["DS / DR · BF16"]
  S1 --> Q["F 端准备量化输入"]
  M -->|MXFP8| QA["A 侧动态 MX 量化"]
  QA --> S2["DS / DR · E4M3FN 和 SF"]
  S2 --> W1["W13"]
  Q --> W1
  W1 --> SW["SwiGLU 和中间量化"]
  SW --> W2["W2 · 原始 BF16"]
  W2 --> P["FP32 逐路线乘权并舍入"]
  P --> C["CS / CR"]
```

MXFP8 去程的 A 仍从模型得到 BF16 激活。`npu_dynamic_mx_quant` 生成 E4M3FN 和 E8M0。每 32 个隐层元素对应 1 个比例字节，4096/32=128，按位视为 64 个 INT16。DR 同步搬运每条路由需要的 scale。W13 直接用它，避免先还原再做一轮同样的动态量化。该路径要求紧凑角色窗和设备选层。验证时要同时核对 DS、DR 和 W13 的真实 dtype、scale 排列以及实际运行节点。

### 10.2 层号怎样从 A 走到两次 GMM

启动时协商有序的专家层表。举例，真实模型层号为 [3, 5, 8]，模型层 5 对应槽 1。A 在 DS 传 1，F 观察并冻结 1，两个 GMM 都用 1 选择各自的第 2 套权重和 scale。不能拿 5 直接作为只有三项的权重数组索引。

```mermaid
flowchart TB
  LM["框架模型层 5"] --> Map["注册层表 3,5,8 → 槽 1"]
  Map --> D["DS · model_layer=1"]
  D --> S["Ready → Poll → Scheduler"]
  S --> I["设备上的 layer_index"]
  I --> G1["W13 的权重与 scale 槽 1"]
  I --> G2["W2 的权重与 scale 槽 1"]
  G1 --> Z["激活与量化"] --> G2
```

[计算后端](../../../afd_plugin/model_executor/ffn/npu/afd_async_mxfp.py) 的设备选层在两次矩阵乘中保留设备层号。参考服务循环仍会读取调度状态、物化结果和实际行数，检查退出等条件。真正需要验证的是选择层是否匹配、是否走到正确设备算子、是否绕回 host 选择权重。一次图回放的测试无法证明整个服务全程没有 CPU 参与。

### 10.3 两个计算接口和参数

```text
torch.ops.afd_ascend.grouped_matmul_layered(
    Tensor[] x, Tensor[] all_weight, Tensor[] all_bias, Tensor[] all_scale,
    Tensor layer_index, Tensor group_list, Tensor? per_token_scale=None,
    int group_list_type=1, int split_item=3, ScalarType? output_dtype=None) -> Tensor[]

torch.ops.afd_ascend.gmm_swiglu_quant_v2_layered(
    Tensor x, Tensor[] all_weight, Tensor[] all_weight_scale,
    Tensor[] all_weight_assist_matrix, Tensor x_scale, Tensor group_list,
    Tensor layer_index, int dequant_mode=0, int quant_mode=0,
    int group_list_type=0, int[]? tuning_config=None, float swiglu_limit=0.0) -> Tensor[]
```

| 字段 | 使用方式 |
|---|---|
| `x` | 计算输入。第一接口是 Tensor 列表，第二接口是一个 Tensor。已展开行和专家分组必须一致。 |
| `all_weight` | 各层在本 F 的权重列表。矩阵逻辑维度与打包存储要分别核对，FP4 一个字节可容纳两个元素。 |
| `all_bias`、`all_scale` | 分层 bias 和权重 scale。未启用的可选列表按该算子的调用规范传空。 |
| `all_weight_scale`、`all_weight_assist_matrix` | 融合 W13 的分层权重比例和辅助矩阵。按所选格式准备，不与激活比例互换。 |
| `layer_index` | 已冻结的设备层槽。与所有分层列表相同顺序。 |
| `group_list`、`group_list_type` | 本地专家的行描述及解释方式。当前分组 GMM 使用逐组大小 type 1。若另一接口要求前缀，须转换并匹配其 type；两接口默认值不同。 |
| `per_token_scale`、`x_scale` | 与本次激活及其行顺序匹配的输入 scale。不能按专家号随意广播。 |
| `split_item`、`output_dtype` | 分组矩阵的输入输出组织方式和目标 dtype，按计算后端支持的组合传递。 |
| `dequant_mode`、`quant_mode` | 融合路径的反量化和再量化模式，受计算格式、对应 CANN 模板限制。 |
| `tuning_config`、`swiglu_limit` | 前者为计算调优可选项，后者控制融合激活限幅。此版本 A5 融合路径要求 limit 为 0。 |

当前 Flash 的 W13 与 W2 都走 `grouped_matmul_layered`，中间另调 `npu_swiglu_group_quant`。融合 W13 的单算子结果用于验证 #736 的能力。它不能直接代表 Flash 实模中 W13 加中间节点的合计开销。

### 10.4 权重为什么只乘一次

设 y(t,k) 为 GMM2 给 token t 的第 k 条有效路线产生的原始 BF16 向量，w(t,k) 为原始 FP32 路由权重。记 B 为按最近偶数舍入到 BF16，F32 为转入 FP32 计算。逐元素执行：

```text
z(t,k) = B(F32(y(t,k)) × w(t,k))
K(t,f) = 本 token 命中 f 的全部有效原 k，按 k 升序排列
p(t,f) = 本 F 对 z(t,k) 的有序局部归并
order(t) = 按各个非空 K(t,f) 的最后一个 k 升序排列的 F
out(t) = B(按 order(t) 对 F32(p(t,f)) 依次累加)
```

单路线直接保留相应的 z。双路线遵循对应 BF16 加法路径，多路线使用既定顺序累加并形成 BF16 部分和。无效 k 和 padding 不参与归并。会话在 CS 前执行逐行 FP32 相乘、转回 BF16，CS 复用原权重作为随路信息。不要在 GMM2、自定义 CS 和 CR 三处中的另一处重复乘权。

一个浮点顺序例子是 FP32 累加 2²⁵、−2²⁵、1。先抵消再加 1 得到 1。先做 2²⁵ 加 1 时，小数值可能被舍去，最后抵消得到 0。若把同一 F 的路线拆到两个计算片分别生成 BF16 部分和，还会额外增加一次舍入边界。验收需要复原原 k、同 F 分组、乘权位置及舍入次序。只用全 1 权重配一个恒等 FFN 不能检出重复乘权。


<a id="s11"></a>
## 11. 怎样接入和启动 AFDPlugin

### 11.1 找到实际调用路径

```mermaid
flowchart TD
  T["vLLM 配置 · 角色和并行布局"] --> V["AFDPlugin 校验和拓扑映射"]
  V --> C["CAMAsyncAFDConnector"]
  C --> H["会话启动协商"]
  H --> S["CamV2A5PDSession"]
  S --> A["A · dispatch 和 combine"]
  S --> F["F · select、receive、send"]
  A --> OP["afd_async_op_lib"]
  F --> OP
  F --> G["选层计算后端"]
  OP --> E["_C_ascend → ACLNN → 独立 V2 OPP"]
```

| 开发问题 | 文件与重点 |
|---|---|
| 角色、DP/TP、world 是否合法 | [cam_v2_pd.py](../../../afd_plugin/distributed/cam_v2_pd.py) 中的 placement、role_source_masks、independent_pa_sources |
| 谁选择会话、如何向对端提报微批窗数 | [async_cam.py](../../../afd_plugin/connectors/npu/async_cam.py) 中 CAMAsyncAFDConnector |
| 哪些参数必须跨进程一致 | [async_cam_startup.py](../../../afd_plugin/connectors/npu/async_cam_runtime/async_cam_startup.py) 及会话 allocation_signature |
| DA dispatch、pending 以及 MX 量化在哪里 | [cam_v2_a5_session.py](../../../afd_plugin/connectors/npu/async_cam_runtime/cam_v2_a5_session.py) |
| PA 多轮、参考调度、两类 DR/CS 如何衔接 | [cam_v2_a5_pd_session.py](../../../afd_plugin/connectors/npu/async_cam_runtime/cam_v2_a5_pd_session.py) |
| 设备权重选择及计算 | [afd_async_mxfp.py](../../../afd_plugin/model_executor/ffn/npu/afd_async_mxfp.py)、[ffn_compute_backend.py](../../../afd_plugin/v1/worker/npu/ffn_compute_backend.py) |

A 侧保存从 DS 到 CR 的 pending，包括框架上下文、转换后的路由、有效行数及本次相关的张量。F 侧保存从 DR 到 CS 的状态。若连接器报告“没有匹配的上下文”，先定位上一次发送、选择和退休，不要新造一个相同大小的 context 试图绕过校验。

### 11.2 构建、安装与检查实际库

前提为已准备的 Ascend 950 环境及匹配的 vLLM、vLLM-Ascend、Torch 与 torch_npu。使用独立环境和相同源码版本构建两端。按 [NPU 构建说明](../../../csrc/npu/README.md) 准备工程依赖。若包含选层计算，按 [A5 源码说明](../../../csrc/npu/ascend_kernels/SOURCE_NOTES.md) 校验 CANN 9.2 MX 算子源码指纹。该组合使用 CANN 9.3 编译器与运行时。外部依赖自行取得并按各自的许可要求使用。

```bash
# 在 AFDPlugin 源码根运行。下列变量指向已核对的依赖树。
export AFD_CAM_V2_DEEPEP_SOURCE="${DEEPEP_FIXED_SOURCE:?set pinned DeepEP-Ascend source}"
export AFD_CANN_MX_SRC="${MX_SOURCE:?set matching CANN MX source}"
git -C "$AFD_CAM_V2_DEEPEP_SOURCE" rev-parse HEAD
# 期望 f5ea3045ba7f5c181b10f804f1eabd572db7b431
unset AFD_SKIP_ACLNN_BUILD
SOC_VERSION=ascend950 AFD_BUILD_ASCEND_OPS=1 AFD_CAM_V2_ENABLE=1 \
    python -m pip install -v --no-build-isolation --no-deps .
AFD_CAM_V2_ONLY=1 bash csrc/npu/build_aclnn.sh "$PWD" ascend950
v2_opp="$(realpath "$PWD/afd_plugin/_cann_ops_custom_v2/vendors/afd-plugin-v2")"
export ASCEND_CUSTOM_OPP_PATH="$v2_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export AFD_CAM_V2_OPAPI_LIB_PATH="$v2_opp/op_api/lib/libafd_async_opapi_v2.so"
test -f "$AFD_CAM_V2_OPAPI_LIB_PATH"
```

正常 wheel 保留 V1 vendor。V2 通过现有 `_C_ascend` 扩展注册，另用 `afd-plugin-v2` 目录和 `libafd_async_opapi_v2.so`。若运行目录与源码目录重名导致 Python 优先导入源码，请在独立工作目录检查安装包路径后再回仓库执行测试。所有工作进程必须继承一致的 provider 配置。

```python
import os
from pathlib import Path

import torch
import torch_npu
from afd_plugin import _C_ascend

print(_C_ascend.__file__)
expected = Path(os.environ["AFD_CAM_V2_OPAPI_LIB_PATH"]).resolve(strict=True)
providers = dict(_C_ascend.resolve_v2_operator_providers())
assert len(providers) == 8 and all(Path(p).resolve() == expected for p in providers.values())
for suffix in ("dispatch_send", "dispatch_recv", "combine_send", "combine_recv"):
    name = f"afd_async_{suffix}_arch35_v2"
    print(getattr(torch.ops.afd_async_op_lib, name).default._schema)
```

上述 8 个解析项用于核对四个入口的 launch 和 workspace 查询符号。正确注册不等同于设备数值通过。保留安装包、扩展和实际动态库的版本、哈希及进程加载信息。V1 vendor 漏打包、V2 软链接未解析、OPP 与扩展来自不同构建，都是运行前应排查的问题。

### 11.3 实模参数的分工

在现有 eager、异步 DP 和 `CAMAsyncAFDConnector` 配置上，通过 `connector_extra_config.cam_v2_pd_role` 为三类服务分别指定 `pa`、`da`、`shared_ffn`。三者是部署角色，不是在单个 A 上临时切换的请求标记。角色配置须与实际服务数、TP/DP 关系、KV 传递、专家并行和层表匹配。单独设置环境变量不构成完整的 vLLM 服务启动配置。

| 变量 | 本文参考配置 | 影响范围 |
|---|---|---|
| `EP_HCCL_NET_LAYER` | 1 | 数字网络层；检查实际注册而非只看环境 |
| `HCCL_OP_EXPANSION_MODE` | AIV | 本次验证使用的通信执行方式 |
| `AFD_CAM_V2_A5_FLASH` | 1 | 请求 A5 Flash 配套接入 |
| `AFD_CAM_V2_A5_ROLE_WINDOWS` | 1 | 按角色申请紧凑窗 |
| `AFD_CAM_V2_A5_PD_TOPOLOGY` | mixed | 另有 pa、da，单角色覆盖以通信专项为准 |
| `AFD_CAM_V2_A5_PD_ATTENTION_LAYOUT` | dp1 | 八卡混部也可选择 dp2_tp1 |
| `AFD_CAM_V2_A5_DA_DUAL_WINDOW` | 1 | 启用 DA 多窗协商。实际数量见第 9 章 |
| `AFD_CAM_V2_A5_REFERENCE_SCHEDULER` | 1 | 使用时间戳 Poll 和设备参考调度 |
| `AFD_CAM_V2_A5_DEVICE_LAYERED` | 1 | 设备层槽选择权重 |
| `AFD_CAM_V2_A5_DISPATCH_FP8` | 1 或 0 | 1 为 MXFP8 去程，0 为 BF16。传输双方一致 |

三类服务启动后，先核对 owner 记录的物理设备、网络层、窗口数、源 mask、实际步长和类型。再核对首笔业务 DS、FFN 层槽、计算组表及权重来源，最后检查模型返回。关于主机服务线程，曾见首次选层 W13 初始化失败。现有计算后端在服务线程第一次 Poll 前准备一次合法的小输入。该准备动作不应进入稳态性能样本，若仍出现 tiling 失败须保留首错和构建身份。

### 11.4 运行前的容量自检

下面的小程序只复算 32K 编译配置的紧凑通信窗。可以在分配设备之前运行，或将返回的每卡值与本次 owner 审计中的 `arena_bytes` 对照。F 同时启用两种角色时要先把相同物理 rank 的两个 owner 汇总。

```python
def registered_mib(pa_sources, da_sources, ffn_ranks, da_windows, mx=False):
    if ffn_ranks not in (2, 4) or pa_sources + da_sources != ffn_ranks:
        raise ValueError("use 2A2F or 4A4F")
    if pa_sources not in (0, ffn_ranks // 2, ffn_ranks):
        raise ValueError("use a supported role split")
    if da_sources and not 1 <= da_windows <= 3:
        raise ValueError("each DA source needs 1 to 3 windows")
    def window(payload):
        align = 2 * 1024**2
        return 12 + 2 * ((payload + align - 1) // align)
    row = 4320 if mx else 8288
    groups = min(6, ffn_ranks)
    pa = window(32768 * groups * 8224) if pa_sources else 0
    da = da_windows * window(512 * groups * 8224) if da_sources else 0
    f_pa = window(pa_sources * 32768 * row) if pa_sources else 0
    f_da = da_windows * window(da_sources * 512 * row) if da_sources else 0
    return pa, da, f_pa + f_da

assert registered_mib(2, 2, 4, 2) == (1040, 60, 574)
assert registered_mib(2, 2, 4, 2, mx=True) == (1040, 60, 318)
```

如果两端模型配置相同但注册容量不同，先检查计算时取的是物理源数还是 DP 数、是否按每窗分别对齐、F 是否有两类 owner，再核各自的激活格式。请同时保留 `window_stride_bytes`、`capacity` 和 `dispatch_fp8`。切换到更短的测试批次后，注册容量没有变化是预期现象。

### 11.5 最小的两端调用关系

以下为理解所有权的伪代码，省略了建链、空输入、事件、超时与析构。真实可运行例子见下一节。不要用同一进程顺序调用 A 和 F 来模拟真实通信。

```text
A 侧
  保存原始上下文并绑定窗口
  准备通信命名空间下的 ID、权重、激活和可选 scale
  DS(整批, 本次层槽, 基础代际, PA 轮长或 0)
  保持本笔输入与发送临时张量存活
  CR(同一路由, 同一窗口, 同一代际与轮长)
  校验后消费有效行，退役此窗口

F 侧服务循环
  有 PA 待续片时继续原选择，否则 Poll 并调用参考 Scheduler
  空闲则继续观察；错误则按服务异常退出流程处理
  DR(本次 owner 视图, mode, rows, group_list)
  按已发布行数和 layer_index 进行 W13、激活、W2
  对有效路线做一次 FP32 乘权并转为 BF16
  CS(本片结果, 原权重, 原映射, 原 rank_prefix, 同一模式)
  依据 CS 后状态继续或清除选择
```

<a id="s12"></a>
## 12. 如何复现、怎么看结果

以下区分候选版本的历史设备数据、合入代码具备的能力和本地复跑必须观察到的事实。记录日期为 2026-12-14。**编译成功、打印命令、主机回放、真实通信、模型输出是不同等级的证据。**

### 12.1 最短验证路线

```mermaid
flowchart LR
  A["主机合同"] --> B["安装和符号"]
  B --> C["2A2F 通信"]
  C --> D["4A4F 通信"]
  D --> E["设备选层和回放"]
  E --> F["八卡模型和退出"]
```

完整变更范围见 [回归矩阵](../../../tests/e2e/operators/CAM_V2_REGRESSION.zh.md)。各次运行使用不同的 session 和空输出目录。先确认物理设备、网络接口和对应 OPP 均可用。示例中的 shell 变量需要由实际环境提供。

```bash
t=tests/e2e/operators
python3 -B "$t/cam_v2_plan.py" comm capacity
python3 -B "$t/cam_v2_regression.py" --only communication
python3 -B "$t/cam_v2_regression.py" --only layout

# 下两行打印设备启动命令，后续必须按拓扑实际执行。
python3 -B "$t/cam_v2_device_plan.py" --extension "$CAM_V2_EXTENSION" --session q1
python3 -B "$t/cam_v2_device_plan.py" --compact --extension "$CAM_V2_EXTENSION" --session q2
```

四卡 MXFP8 传输会话使用 [cam_v2_transport_session.py](../../../tests/e2e/operators/cam_v2_transport_session.py)，以恒等 FFN 隔离通信。需配置已安装扩展、V2 vendor 和实际设备网络。此处特意把轮长调为 128，使 257 行输入真的跨越三轮。

```bash
export EP_HCCL_NET_LAYER=1 HCCL_OP_EXPANSION_MODE=AIV
export AFD_CAM_V2_A5_FLASH=1 AFD_CAM_V2_A5_ROLE_WINDOWS=1
export AFD_CAM_V2_A5_PD_TOPOLOGY=mixed AFD_CAM_V2_A5_DA_DUAL_WINDOW=1
export AFD_CAM_V2_A5_PD_ATTENTION_LAYOUT=dp1 AFD_CAM_V2_A5_REFERENCE_SCHEDULER=1
export AFD_CAM_V2_A5_DEVICE_LAYERED=1 AFD_CAM_V2_A5_DISPATCH_FP8=1
export AFD_CAM_V2_A5_PA_ROUND_TOKENS=128 AFD_CAM_V2_A5_PA_COMPUTE_CAPACITY_FACTOR=1.2
unset AFD_CAM_V2_A5_PA_QALLOC
export AFD_FIXTURE_STORE_PORT="${FREE_PORT:?provide a dedicated store port}"
python3 -B -m torch.distributed.run --standalone --nproc-per-node=4 \
  tests/e2e/operators/cam_v2_transport_session.py
```

检查四个 rank 正常退出，一笔 PA 和三笔 DA 的位型均符合参考。需要反向退休、错误上下文、跨代际等专项时，按回归矩阵逐项补证，不能由这一条命令推断所有边界都跑过。

### 12.2 功能证据

| 范围 | 当时取得的结果 | 证据边界 |
|---|---|---|
| 四卡 V1/V2 共存 | 10/10，含既有两种 FP8 scale 布局与 PA 续片 | 共存不意味着两套实现 ABI 可互换 |
| 紧凑角色窗 | 2A2F 21/21，4A4F 21/21。按拓扑覆盖两种格式及全 PA、全 DA、混部、零路由、多窗等 | 八卡按不同批次采得。单角色不等同于单角色完整模型服务 |
| 组合边界 | 每种拓扑 32 项，含分轮、物理容量、尾片、DA 组表 | 主机异常快照另行验证 |
| 框架主机测试 | 独立源码 583 项通过；组合版本 642 项通过 | 两组有重叠，不能直接相加 |
| 设备层选 | 独立安装和组合安装各 12/12、零跳过 | 同一套用例运行两次 |
| Flash 实模 | 八卡 2PA+2DA+4F，W4A8MXFP，DP1/TP2，FFN EP4/TP1。MXFP8 设备选层 6 轮冷启，每轮 4 个流式请求 | 每轮检查文本、KV 交接、8 个 owner 释放、3 个服务正常退出 |
| 扩展配置 | BF16 主机选层、DP2/TP1 设备选层、DA 两窗和同源三窗 | 每项见 [#730](https://github.com/vllm-project/afd-plugin/pull/730) 所列测试条件 |
| 联合压力 | 轮长 128、倍数 1.2、DA 三窗。每个 F 核对 559 个通信轮，单轮最多观察到 33 个计算片 | 增强记录构建的功能证据，不是稳态吞吐 |
| PA 上限 | 32,768 的通信及单层边界已验证 | 不代表完整模型已跑 32K 微批 |

验收实模时建议至少包含能核对的确定性文本、并发请求、跨层选择、PA 与 DA 交接及有工作时的关停。发现首个异常时保留出错前一笔成功代际、第一条错误、每个服务的退出码和实际占用。不要把重试成功覆盖掉第一次错误。

### 12.3 四个通信算子实测

以下为 [#729 的早期 BF16 配对测试](https://github.com/vllm-project/afd-plugin/pull/729)，附同套测量记录中的完整 rank 范围。测试早于最终的紧凑 MXFP8 更新。单位均为 µs。每格先给参与 rank 的 P50 范围，再给 P95 范围。

- H=4096、K=6、256 个活跃专家。每个拓扑的两组测试使用相同的物理设备、输入、路由与参考。首笔检查后预热 20 次，记录 100 个设备任务并复核末笔。
- DR 在源端 DS 完成后启动；CR 在所需 F 返回后启动。额外的阶段间主机同步、Poll / Scheduler 和合成 FFN 不计入本段。内核内部仍保留必要的控制校验、前缀和归并。
- V1 实际 Block Num=32，V2 为 64。V1 回传逐专家行，V2 回传每个 (token,F) 的部分和。比较的是这两条实际执行路径对相同业务输入的耗时。不能据此换算同核加速比、网络利用率或实模吞吐。

#### 每个 A 为 32 token

| 拓扑 | 算子 | V1 p50 / p95 | V2 p50 / p95 |
| --- | --- | --- | --- |
| 2A2F | DS | 130.77–130.85 / 131.95–132.28 | 17.91–18.00 / 19.18–19.21 |
| 2A2F | DR | 368.58–369.22 / 371.27–372.53 | 14.56–14.57 / 15.68–16.31 |
| 2A2F | CS | 145.13–145.34 / 147.46–147.84 | 14.40–14.44 / 15.75–15.85 |
| 2A2F | CR | 33.44–33.52 / 34.16–34.20 | 5.04–5.08 / 5.95–6.03 |
| 4A4F | DS | 160.79–162.62 / 162.38–164.87 | 18.35–18.62 / 19.55–20.93 |
| 4A4F | DR | 606.47–638.82 / 611.81–647.34 | 14.04–14.16 / 15.09–15.35 |
| 4A4F | CS | 189.86–196.32 / 193.92–199.57 | 14.29–14.40 / 15.39–15.46 |
| 4A4F | CR | 33.94–35.15 / 34.72–35.82 | 4.82–4.89 / 5.79–6.23 |

#### 每个 A 为 2,048 token

| 拓扑 | 算子 | V1 p50 / p95 | V2 p50 / p95 |
| --- | --- | --- | --- |
| 2A2F | DS | 468.30–468.62 / 474.33–474.94 | 189.36–190.51 / 235.42–235.65 |
| 2A2F | DR | 5107.07–5107.60 / 5129.83–5132.32 | 50.72–51.36 / 52.92–53.53 |
| 2A2F | CS | 1284.72–1285.52 / 1316.42–1318.89 | 161.27–164.34 / 166.31–167.23 |
| 2A2F | CR | 196.56–202.10 / 198.29–203.41 | 19.11–19.20 / 20.08–20.21 |
| 4A4F | DS | 577.75–618.85 / 632.39–656.65 | 141.04–141.88 / 144.63–211.93 |
| 4A4F | DR | 5403.74–5406.86 / 5424.72–5431.00 | 49.52–50.40 / 51.26–52.26 |
| 4A4F | CS | 1072.12–1241.18 / 1366.72–1438.52 | 159.54–160.78 / 163.11–166.54 |
| 4A4F | CR | 197.37–202.16 / 198.80–204.09 | 19.03–19.12 / 19.91–20.02 |

**复跑。** 按 [测试入口](../../../tests/e2e/operators/cam_v1_v2_performance.py) 在 msprof 下运行两组，rank 数与 `DEVICES` 中物理卡数一致。两组分别设置 `ARM`、唯一 session 和输出目录。

```bash
export EP_HCCL_NET_LAYER=1
t=tests/e2e/operators
case "$ARM" in
  v1) args=(--v1-cores 32) ;;
  v2) args=(--extension "$CAM_V2_EXTENSION") ;;
  *) exit 2 ;;
esac
cmd=(python3 -m torch.distributed.run --standalone "--nproc-per-node=$WORLD"
     "$t/cam_v1_v2_performance.py" --arm "$ARM" --tokens "$TOKENS"
     --devices "$DEVICES" --session "$RUN_ID" --warmup 20 --samples 100 "${args[@]}")
printf -v application '%q ' "${cmd[@]}"
mkdir -p "$OUT/prof"
rc=0
msprof --task-time=l0 --ai-core=on --output="$OUT/prof" --application="$application" \
  > "$OUT/runner.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$OUT/exit.rc"
test "$rc" -eq 0
# 两臂均结束且均已导出 op_summary*.csv 后，另行运行
python3 "$t/summarize_cam_v1_v2_performance.py" "$V1_DIR" "$V2_DIR" --output paired.json
```

### 12.4 Poll、参考 Scheduler 与 DR 之间的间隔

下面沿用 [Poll 性能说明和复跑命令](../../../tests/e2e/operators/cam_v2_poll_performance.md)。输入 BF16、单位权重、DA 第 0 窗、两个层槽轮换。hot 表示集中命中同六位本地专家，spread 表示轮转铺开。比较参考 Scheduler 的早期标量实现与并行验证实现。Ready 先满足。每格为各设备对应分位数的中位数，P50 / P95，单位 µs。

| Devices | Tokens/A | Routes | Scheduler original | Scheduler fast | Local original | Local fast | Span original | Span fast |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 4 | 32 | hot | 17.78 / 18.13 | 8.61 / 8.98 | 56.52 / 57.81 | 47.30 / 48.67 | 74.90 / 80.28 | 77.79 / 85.56 |
| 4 | 32 | spread | 227.03 / 228.28 | 28.39 / 28.75 | 276.29 / 278.34 | 77.49 / 78.99 | 279.15 / 283.53 | 83.95 / 89.10 |
| 4 | 512 | hot | 17.84 / 18.24 | 8.66 / 8.95 | 61.43 / 62.83 | 52.30 / 53.77 | 78.63 / 83.47 | 81.85 / 87.44 |
| 4 | 512 | spread | 303.42 / 304.00 | 35.91 / 36.23 | 355.42 / 356.92 | 87.93 / 89.07 | 357.64 / 362.72 | 91.11 / 95.88 |
| 8 | 32 | hot | 31.84 / 32.28 | 10.52 / 10.87 | 77.99 / 79.47 | 56.71 / 57.88 | 81.29 / 85.02 | 80.73 / 87.85 |
| 8 | 32 | spread | 228.06 / 229.26 | 29.80 / 30.12 | 282.16 / 284.70 | 84.17 / 85.45 | 283.04 / 286.98 | 85.53 / 93.95 |
| 8 | 512 | hot | 31.95 / 32.40 | 10.55 / 10.88 | 83.03 / 84.44 | 61.65 / 62.92 | 86.70 / 90.60 | 85.35 / 93.50 |
| 8 | 512 | spread | 304.43 / 304.94 | 37.30 / 37.63 | 362.89 / 364.26 | 95.69 / 96.97 | 363.07 / 364.54 | 96.05 / 101.96 |

Local 是逐样本加总 Poll、Scheduler、DR 三个设备任务后再求分位数。Span 从 Poll 开始到 DR 结束，包含间隔。表中的 Scheduler 列只计 Scheduler。不能拿各列 P50 相减来还原某个单独算子的 P50。八卡 512 spread 的 Scheduler P50 从 304.43 降到 37.30，Span 从 363.07 降到 96.05。四卡 32 hot 的 Span 反而从 74.90 升至 77.79。必须按目标负载判断。

### 12.5 计算精度、图回放和设备选层成本

```bash
export SOC_VERSION=950 AFD_RUN_ASCEND_OP_RUNTIME=1
python3 -B -m pytest -q -rs tests/npu/test_gmm_layered_a5_quant.py
python3 tests/npu/gmm_layered_a5_performance.py \
  --rows 64 512 --warmup 20 --samples 100 --output layered-performance.json
```

四种变体为 mxa8w4、mxfp4、mxfp8_e4m3、mxfp8_e5m2。各测 W13、W2 和图回放。先核对 12 项全通过且没有跳过，再采同输入对照。标准 CANN 预先指定相应层的权重，设备路径使用层槽 1。图捕获与准备选层输入位于计时窗外。

<details>
<summary>展开 #736 对应的 32 组历史对照，含事件和同步主机时间</summary>

每格 P50 / P95，单位 µs。K、N 为该合成计算用例记录的矩阵维度，和通信的 TopK 无关。标准与选层使用同一组输入。两类计时边界独立，不将二者之差直接解释成某个单一模块的成本。

| 行数 | K | N | 格式 | 算子 | 模式 | CANN 事件 | 选层事件 | CANN 主机 | 选层主机 |
|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| 64 | 256 | 256 | mxa8w4 | W2 | eager | 59.303 / 69.251 | 91.263 / 101.525 | 140.385 / 156.390 | 173.210 / 185.540 |
| 64 | 256 | 256 | mxa8w4 | W2 | aclgraph | 62.952 / 68.431 | 31.063 / 35.086 | 157.000 / 170.980 | 91.405 / 99.860 |
| 64 | 256 | 256 | mxa8w4 | W13 | eager | 48.967 / 54.323 | 89.752 / 97.975 | 107.070 / 114.220 | 153.375 / 164.120 |
| 64 | 256 | 256 | mxa8w4 | W13 | aclgraph | 32.752 / 37.121 | 31.939 / 35.963 | 97.405 / 107.190 | 95.950 / 104.360 |
| 64 | 256 | 256 | mxfp4 | W2 | eager | 42.851 / 49.692 | 55.655 / 63.620 | 104.715 / 115.290 | 120.260 / 130.080 |
| 64 | 256 | 256 | mxfp4 | W2 | aclgraph | 31.198 / 36.638 | 31.418 / 35.175 | 94.865 / 101.850 | 93.735 / 105.640 |
| 64 | 256 | 256 | mxfp4 | W13 | eager | 43.070 / 51.304 | 83.733 / 91.109 | 105.050 / 114.400 | 151.020 / 160.300 |
| 64 | 256 | 256 | mxfp4 | W13 | aclgraph | 31.606 / 37.195 | 30.989 / 35.086 | 95.020 / 109.150 | 94.000 / 104.690 |
| 64 | 256 | 256 | mxfp8_e4m3 | W2 | eager | 41.632 / 45.286 | 54.143 / 60.310 | 101.970 / 112.280 | 111.995 / 122.910 |
| 64 | 256 | 256 | mxfp8_e4m3 | W2 | aclgraph | 31.108 / 34.200 | 31.210 / 34.357 | 89.605 / 96.400 | 90.745 / 99.540 |
| 64 | 256 | 256 | mxfp8_e4m3 | W13 | eager | 41.609 / 44.618 | 77.941 / 84.966 | 99.630 / 107.210 | 139.805 / 150.080 |
| 64 | 256 | 256 | mxfp8_e4m3 | W13 | aclgraph | 31.399 / 33.901 | 31.046 / 34.041 | 92.940 / 100.410 | 93.710 / 98.550 |
| 64 | 256 | 256 | mxfp8_e5m2 | W2 | eager | 40.572 / 42.722 | 54.031 / 61.899 | 101.820 / 105.690 | 117.990 / 126.090 |
| 64 | 256 | 256 | mxfp8_e5m2 | W2 | aclgraph | 30.840 / 33.768 | 30.869 / 35.041 | 93.430 / 103.640 | 92.555 / 99.060 |
| 64 | 256 | 256 | mxfp8_e5m2 | W13 | eager | 41.486 / 43.516 | 80.734 / 86.051 | 101.290 / 107.400 | 144.890 / 152.770 |
| 64 | 256 | 256 | mxfp8_e5m2 | W13 | aclgraph | 31.179 / 35.578 | 31.137 / 35.338 | 93.450 / 99.770 | 93.715 / 101.500 |
| 512 | 256 | 256 | mxa8w4 | W2 | eager | 48.130 / 54.862 | 57.919 / 65.073 | 109.860 / 123.510 | 116.275 / 124.570 |
| 512 | 256 | 256 | mxa8w4 | W2 | aclgraph | 31.156 / 33.794 | 31.174 / 34.102 | 90.140 / 95.770 | 89.615 / 95.380 |
| 512 | 256 | 256 | mxa8w4 | W13 | eager | 49.591 / 54.364 | 88.551 / 96.632 | 108.190 / 115.950 | 149.090 / 158.760 |
| 512 | 256 | 256 | mxa8w4 | W13 | aclgraph | 31.421 / 33.880 | 30.917 / 34.433 | 93.910 / 101.390 | 94.015 / 101.340 |
| 512 | 256 | 256 | mxfp4 | W2 | eager | 41.841 / 46.291 | 54.619 / 61.829 | 103.365 / 116.990 | 118.095 / 126.490 |
| 512 | 256 | 256 | mxfp4 | W2 | aclgraph | 31.169 / 34.120 | 30.667 / 32.234 | 93.875 / 106.800 | 92.925 / 98.200 |
| 512 | 256 | 256 | mxfp4 | W13 | eager | 42.361 / 45.382 | 81.908 / 89.310 | 103.675 / 109.080 | 147.315 / 154.870 |
| 512 | 256 | 256 | mxfp4 | W13 | aclgraph | 30.826 / 33.318 | 30.910 / 32.948 | 93.090 / 97.820 | 92.960 / 100.160 |
| 512 | 256 | 256 | mxfp8_e4m3 | W2 | eager | 40.183 / 43.066 | 53.087 / 61.122 | 101.860 / 109.630 | 114.040 / 123.220 |
| 512 | 256 | 256 | mxfp8_e4m3 | W2 | aclgraph | 31.189 / 33.797 | 30.932 / 34.321 | 90.420 / 97.460 | 89.170 / 96.700 |
| 512 | 256 | 256 | mxfp8_e4m3 | W13 | eager | 42.092 / 48.057 | 82.095 / 93.662 | 98.820 / 110.120 | 142.850 / 160.710 |
| 512 | 256 | 256 | mxfp8_e4m3 | W13 | aclgraph | 30.910 / 34.226 | 30.811 / 34.159 | 91.200 / 97.040 | 93.320 / 101.390 |
| 512 | 256 | 256 | mxfp8_e5m2 | W2 | eager | 41.362 / 45.346 | 54.996 / 62.341 | 101.770 / 108.910 | 117.120 / 126.360 |
| 512 | 256 | 256 | mxfp8_e5m2 | W2 | aclgraph | 30.949 / 33.148 | 30.711 / 34.755 | 92.880 / 98.010 | 93.890 / 106.280 |
| 512 | 256 | 256 | mxfp8_e5m2 | W13 | eager | 41.432 / 45.855 | 82.300 / 89.166 | 102.735 / 113.310 | 147.040 / 161.440 |
| 512 | 256 | 256 | mxfp8_e5m2 | W13 | aclgraph | 31.063 / 32.959 | 30.666 / 34.067 | 92.355 / 99.450 | 91.920 / 98.350 |

</details>

以 512 行 MXA8W4 为例，W2 eager 的事件中位数为 48.130 与 57.919 µs，ACL Graph 为 31.156 与 31.174 µs。W13 eager 为 49.591 与 88.551 µs，回放为 31.421 与 30.917 µs。回放下差距缩小，说明值得分开检查逐次调用的准备和提交路径，单凭此表无法归因于某一项开销。见 [#736](https://github.com/vllm-project/afd-plugin/pull/736) 和 [测试程序](../../../tests/npu/gmm_layered_a5_performance.py)。

### 12.6 修改后选哪些回归

| 修改 | 最少要重新核对的行为 |
|---|---|
| Torch 绑定、注册和构建 | V1 与 V2 共存、真实加载路径、符号、schema、错误输入拒绝 |
| 记录、stride、owner 和控制 | 两种拓扑，两种格式，单角色与混部，空源、错窗、高位代际、窗口边界及退出 |
| DR、容量或前缀 | 精确装满、差一个对齐块、尾片、非零起点、跨轮、组表、原 k 和哨兵 |
| CS / CR、乘权与量化 | 同 F 多专家、带符号非单位权重、顺序敏感样例、无效路由、舍入点、传输回程 |
| Poll、调度或生命周期 | 首次时间戳、缺源、错误快照、三窗、续片、无业务关停及在途排空 |
| 计算或模型适配 | 四类计算格式、图回放、非零层、真实权重、并发文本、KV 与正常退出 |

<a id="s13"></a>
## 13. 当前边界与定位索引

1. **输入范围。** 本文几何适用于当前验证的 Flash 路径。单次 PA 超过 32,768、单个 DA 窗超过 512、任意更多窗口、16 卡等规模均不能由本次结果外推。
2. **有效路由。** 同一 F 上不同专家命中、多个 -1 都有用例。一个 token 在多个有效位置重复同一专家 ID 的合同仍待确定。调用者应提供互异的有效 ID。
3. **可靠性。** 错代、错误上下文、容量和负例各有特定检查。任意 rank 断联、网络故障后的无损恢复、极长压力和完整模型 32K 仍需专项。
4. **异步和图。** 参考 Scheduler 在设备上执行，服务循环仍有主机参与。单算子图回放不等同于完整服务图化。当前接口也不承诺同一事务内计算和网络完全重叠。
5. **性能。** 与 V1 的历史算子对照、与标准 CANN 的选层对照、普通 EP 的有效带宽、端到端首 token 和后续 token 延迟是不同指标。未完成同输入、同核预算和同字节定义的 EP 对照前，不宣称已达到某一带宽百分比。

| 现象 | 首先保留什么 | 检查位置 |
|---|---|---|
| 找不到 V2 入口或加载到错误库 | 扩展绝对路径、vendor、符号解析结果 | [pybind](../../../csrc/npu/pybind/torch_binding_cam_v2.cpp) |
| 初始化等待或窗口大小不匹配 | 角色、掩码、层表、格式、窗口数、Q 与真实 stride | [owner](../../../csrc/npu/pybind/cam_v2_owner/cam_v2_owner.cpp) |
| Poll 有数据但不出批 | 逐源 Ready、快照计数、层号、容量和 pick 状态 | [调度器目录](../../../csrc/npu/ascend_kernels/afd_ffn_scheduler_v2) |
| 只有第二片或尾片出错 | 来源起点、有效行、物理行、每个专家的前缀、阶段转换 | [DR 设备目录](../../../csrc/npu/ascend_kernels/afd_async_dispatch_recv_arch35_v2/op_kernel) |
| 文本偶发错误但通信都完成 | 真实的 W13 / W2 层槽、scale、逐路线和 F 部分和 | [路由参考](../../../tests/e2e/operators/cam_v2_route_oracle.py) |
| 多窗偶发错票或提前复用 | 每笔 source、slot、完整代际、上下文对象和退役顺序 | [紧凑窗测试](../../../tests/e2e/operators/cam_v2_role_windows.py) |

回报问题时，附上所用 commit、运行拓扑、每源有效 token、路由分布、激活格式、实际层号与层槽、C、Q、W、最先失败的步骤及每个 rank 的退出结果。输入摘要比单独一行性能数字更容易让后来者恢复同一条件。
