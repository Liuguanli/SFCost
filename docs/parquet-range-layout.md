# SQL range 查询怎样访问 Parquet，以及怎样计算 cost

**结论先说：layout 决定哪些记录被放进同一个 row group，从而影响统计信息能排除哪些组；SQL 引擎再根据过滤列、输出列、文件元数据和读取策略，决定读取哪些字节。曲线上的区间数、row group 数、读取字节数和执行时间，是四种不同的量。**

> **导读定位：** 本文对应 [`examples/parquet_range_layout/`](../examples/parquet_range_layout/README.md) 中的 **16 行微观字节偏移机制演示**（用于逐字节拆解 Parquet footer、column chunk 与 min/max 裁剪原理）。大规模冷盘物理 I/O（`1M–600M` 行 / `TPC-H SF1–SF100`、`NYC 14M–168.4M`）以及生产级 **Apache Hudi 1.2.1、Apache Iceberg 1.12.0、Delta Lake 4.4.1**（`16–128 MB` 字节切分行组）实测结果已完整收录于论文第 5–6 节与仓库主页 [`README.md`](../README.md) / [`exp_results/`](../exp_results/README.md)。

## 1. 从 SQL 到文件：中间每一层是什么

先看下面这个查询。所有区间都使用左闭右开形式；注意 SQL 的 `BETWEEN` 通常是两端闭合，不能直接替换。

```sql
CREATE VIEW readings AS
SELECT * FROM read_parquet('examples/parquet_range_layout/evidence/parquet/x_major.parquet');

SELECT id, value
FROM readings
WHERE x >= 1 AND x < 2
  AND y >= 1 AND y < 3
ORDER BY id;
```

这里的联系是：

```text
SQL: WHERE 指定记录条件，SELECT 指定输出列
  ↓ 名称解析、类型检查、优化
readings: 一个有 id/x/y/value/payload 列的逻辑关系
  ↓ 此处由 view 的定义确定数据源
x_major.parquet: 文件中的真实记录
  ↓ footer 提供 schema、row group 统计和 column chunk 位置
可能匹配的 row groups
  ↓ 读取过滤列，求满足条件的行位置；按需读取输出列
column chunks / pages
  ↓ seek/read
文件的若干 [offset, offset + length) 字节区间
```

**逻辑表不是一个 Parquet 文件的别名，也不必只对应一个文件。** 需要区分：

| SQL 所指对象 | 数据在哪里 | 本文的证据 |
|---|---|---|
| `VIEW ... AS SELECT ... read_parquet(...)` | 仍在外部 Parquet；view 保存查询定义 | 主实验直接读取这些文件；DuckDB 官方说明 [3][4] |
| `read_parquet(['a.parquet','b.parquet'])` 上的 view | 多个文件组成一个逻辑关系 | 第 7 节实际用两个文件返回同一查询结果 |
| `CREATE TABLE t AS SELECT ... read_parquet(...)` | 数据被导入 DuckDB 的表存储 | 第 7 节导入后再查询，Parquet 接口读数为 0 |
| Iceberg 等表格式管理的表 | 表元数据/快照确定有效的数据文件，并可能有删除信息 | Iceberg 规范明确区分表状态、快照、manifest 和数据文件 [8]；本文没有运行 Iceberg |

因此，生产系统中应先确认**查的是哪个表、哪个快照、哪份文件集合**。随意扫描目录下所有 `.parquet` 文件，不一定等于查询某个表的有效记录，可能把旧文件或未提交文件也算进去。Parquet 是文件格式，本身不提供完整的表事务/快照语义。

## 2. 用 16 条真实记录，把 layout 看清楚

主实验用一个完整的 `4 × 4` 整数网格，每个格子一条记录：

```text
id = 4*x + y
value = 100 + id
payload = 重复 id 对应字节 4096 次，共 4096 B
```

例如，`id=5` 对应 `(x,y)=(1,1)`、`value=105`；`id=6` 对应 `(1,2)`、`value=106`。上面的查询记为 **Q_strip**，恰好返回：

| id | value |
|---:|---:|
| 5 | 105 |
| 6 | 106 |

程序把**同一批完整记录**按五种顺序排列后写入五个 Parquet 文件，每个 row group 只有 4 行：

- `x_major`：先按 x，再按 y。
- `y_major`：先按 y，再按 x。
- `z_order`：2 bits/coordinate，x 位在交错键的偶数位。
- `hilbert`：复用本项目 `hilbert_index_2d(2,x,y)` 的方向约定。
- `mixed`：人为打乱，专门展示 min/max 的误判，不作为新的布局算法。

![相同记录在五种布局中的 row group 归属](../examples/parquet_range_layout/evidence/layouts.svg)

**图 1：同样的 16 条记录，每 4 行一组。** 格内标出 `id/组号`，粗框是 Q_strip 的两个命中点。颜色只辅助区分组，组号可独立阅读。布局改变组的空间形状，但不改变 SQL 应返回哪些记录。图由真实写入顺序生成。

这里的 layout 指**写入前实际重排完整记录，并让所有列保持同样的行顺序**，不是分别对每列排序，也不是查询结果末尾的 `ORDER BY`。PyArrow 的 `sorting_columns` 只是排序元数据，不会替你排序数据 [6]；本例在写入之前执行排序，没有依赖这个选项。

实验不压缩、不使用字典编码，只给四个整数列写统计信息，不给大 `payload` 写 min/max，不写 page index。这样能直接解释字节来源，但不代表生产环境的推荐配置。

## 3. 列存储到底怎样和 row group 对齐

`x_major.parquet` 的四组如下。表中的 min/max 是从实际文件元数据读出的。

| Row group | 存储的 id 顺序 | x 的 [min,max] | y 的 [min,max] |
|---|---|---|---|
| RG0 | 0, 1, 2, 3 | [0,0] | [0,3] |
| RG1 | 4, 5, 6, 7 | [1,1] | [0,3] |
| RG2 | 8, 9, 10, 11 | [2,2] | [0,3] |
| RG3 | 12, 13, 14, 15 | [3,3] | [0,3] |

一个 row group 是逻辑上的横向分组；在文件中，每一列有自己的 **column chunk**，chunk 里再分 page。规范保证单个 column chunk 连续，不能据此假设任意文件中的整个 row group 必然是一个连续物理块 [1]。本例的 writer 确实依次写出了各组的五个 chunk：

![实际 column chunk 偏移与大小](../examples/parquet_range_layout/evidence/column-chunks.svg)

**图 2：从真实 Parquet 元数据提取的字节区间。** 所有区间为 `[start,end)`，框宽是示意，不能用视觉宽度估算字节。读取 RG1 的 `id` 不要求把 RG1 的所有列都读出来。

展开 RG1，可以更直观地看见列与行的关系：

| Column chunk | 解码后的四个逻辑值 | 文件字节区间 | chunk 大小（B） |
|---|---|---|---:|
| id | `[4,5,6,7]` | [16799,16892) | 93 |
| x | `[1,1,1,1]` | [16892,16985) | 93 |
| y | `[0,1,2,3]` | [16985,17078) | 93 |
| value | `[104,105,106,107]` | [17078,17171) | 93 |
| payload | 四个各 4096 B 的 binary 值 | [17171,33594) | 16423 |

`x` 与 `y` 两列的**组内第 1、2 个位置，按 0 起算**满足条件，再取 `id` 和 `value` 的相同位置，得到 `(5,105)` 和 `(6,106)`。列之间通过逻辑行位置对齐，不是通过相同的文件字节偏移对齐。

以上列表是 PyArrow 解码后的值，不是声称磁盘上直接存放这些文本。即便关闭压缩，chunk 也有页头、编码等开销：四个 int64 的裸值只有 32 B，而这里一个整数列 chunk 是 93 B。binary 值还需要长度等信息。不能用“行数 × 数据类型宽度”冒充实际 Parquet 大小。

文件总长 **68,932 B**。footer 元数据为 **1,740 B**，位于 `[67184,68924)`；后面是 4 B 的小端 footer 长度和 `PAR1`。读者可以借助这个长度定位 footer，再利用其中记录的偏移找到列数据 [2]。

## 4. `WHERE range` 怎样排除 row groups

对非空整数区间 `[a,b)`，如果某组某列的可靠统计为 `[min,max]`，那么它**可能**匹配的必要条件是：

```text
min < b  AND  max >= a
```

本例是两个范围条件的 AND，因此保留组 g 的判定是：

```text
(min_x(g) < x_upper AND max_x(g) >= x_lower)
AND
(min_y(g) < y_upper AND max_y(g) >= y_lower)
```

对 Q_strip，RG0 的 `max_x=0 < 1`，可以排除；RG2、RG3 的 `min_x>=2`，也可以排除。只有 RG1 不能排除。之后还要读取过滤列检查真实记录，不能把整组四行直接当成答案。

这个简单判定的范围是：本例的非空、非 NULL、int64 列，直接范围比较，两个谓词用 AND 连接。缺少可用 min/max 时，本程序保守保留该组。一般 SQL 还涉及 NULL、NaN、类型转换、字符串排序、OR、函数表达式等；不能不看语义就套公式。例如 OR 条件不能要求两个分支同时可能匹配。

### min/max 说“可能有”，并不说明“真的有”

另一个查询 **Q_corner** 是：

```sql
SELECT id, value FROM readings
WHERE x >= 0 AND x < 1 AND y >= 3 AND y < 4
ORDER BY id;
```

它只匹配 `(0,3)`，即 `id=3`。但 `mixed.parquet` 中：

| 组 | 实际坐标 | x/y 统计能否排除 | 是否有答案 |
|---|---|---|---|
| RG0 | (0,0), (1,1), (2,2), (3,3) | 不能：两列都是 [0,3] | 没有 |
| RG1 | (0,3), (1,2), (2,1), (3,0) | 不能 | 有，id=3 |
| RG2 | (0,1), (0,2), (1,0), (1,3) | 不能：x=[0,1]，y=[0,3] | 没有 |
| RG3 | (2,0), (2,3), (3,1), (3,2) | 能：x 不匹配 | 没有 |

**两列独立的 min/max 丢失了 x 和 y 的对应关系。** RG0 分别有 `x=0` 和 `y=3`，却不是同一行。因此候选有 3 组，真正含答案只有 1 组。

还有一个实测细节：这次先读了三个候选组的 `x,y`，共 `3 × 186 = 558 B`，只继续读取真正有答案的 RG1 的 `id,value`，共 `186 B`。加上尾部读取，实际为 **17,128 B**，不是把三个候选组的四列全读一遍所预测的 `16,384 + 3 × 372 = 17,500 B`。读取可分阶段进行，候选组不等于最终所有输出列的读取集合。

## 5. SQL 引擎实际上读了哪些字节

DuckDB 官方文档说明支持 Parquet 的过滤下推和投影下推 [3]。本例保存的 `EXPLAIN` 中，`READ_PARQUET` 确实带有 `x/y` 范围过滤和 `id/value` 投影。不过，**执行计划能说明算子意图，不能单独证明实际读取了多少字节**。

为此，程序通过 DuckDB 官方支持的 fsspec 接口 [5] 注册只读文件系统。每次底层 `read()` 都记录文件、阶段、起始偏移、请求长度和返回长度。包裹的是无 Python 缓冲的本地文件；它不模拟过滤，也不代替 DuckDB 决定读哪些区间。

对 Q_strip + `x_major` + 窄投影 `id,value`，第一次 SELECT 的完整读取记录是：

| 顺序 | 实际文件区间 [start,end) | 返回字节（B） | 与真实 metadata 对照 |
|---:|---|---:|---|
| 1 | [52548,68932) | 16384 | 文件尾部窗口，含 footer，也含 RG3 的部分 payload |
| 2 | [16892,17078) | 186 | RG1 的 x 和 y，连续两块合并读取 |
| 3 | [16799,16892) | 93 | RG1 的 id |
| 4 | [17078,17171) | 93 | RG1 的 value |
| **合计** | | **16756** | 4 次 read，不是 1 次，也不是 5 次 |

![真实读取事件的文件偏移](../examples/parquet_range_layout/evidence/read-ranges.svg)

**图 3：同一个查询的全部实际读取事件，横轴为文件字节偏移。** 很小的过滤列读数与较大的文件尾部窗口同时存在。图不是行访问图，也不是 SSD 扇区访问图。

这次可以把读数精确分解为：

```text
16,756 B
= 372 B    RG1 的四个必要整数列 chunk
 + 1,748 B footer 元数据及其 8 B trailer
 + 14,636 B 尾部窗口顺带覆盖的 RG3 payload
```

所以，**投影下推不意味着文件接口绝不会返回其他列的字节**。这里没有请求 `payload`，但尾部窗口跨入了 payload。反过来，这也不证明引擎解码或使用了那些 payload 值。

再把 SQL 改成 `SELECT id,value,payload`，过滤不变，结果仍是两行，但新增一次 RG1 payload chunk 读取 **16,423 B**，总量成为 **33,179 B**。引擎没有仅从文件中拿出两个独立的 4 KB 值。真实访问粒度取决于 chunk/page、编码、索引和 reader 实现。

### 不能省略测量阶段

本程序的阶段顺序是：建立 view → 首次 SELECT → 同连接重复 SELECT → EXPLAIN。导入表对照另加 import 阶段。各阶段单独记录；EXPLAIN 放在最后，避免它先影响首次 SELECT。

在主例中，建立 view 已读取 **16,384 B**，首次 SELECT 又读取 **16,756 B**。如果研究对象是“从注册这个外部 view 开始完成第一个查询”，总返回量应是 **33,140 B**；如果 view 早已存在，只测 SELECT，则是 **16,756 B**。这两种口径都可以，但不能混用。

同连接重复执行，本次文件接口仍返回相同字节数。不能仅凭“第二遍”就宣称没有 I/O；也不能由接口仍读取推断发生了同样多的 SSD 访问。

## 6. 同样的数据，layout 的影响是否真的可观察

再增加一个左上方 `2 × 2` 查询 **Q_tile**：

```sql
WHERE x >= 0 AND x < 2 AND y >= 2 AND y < 4
```

它返回 `id=2,3,6,7`。下面全部使用相同 16 条记录、4 行/组、相同写入配置和 DuckDB 设置；窄投影为 `id,value`，宽投影再加 `payload`。每个组合独立创建连接，完整取回结果，没有用 `COUNT(*)` 或 `LIMIT` 替代查询。

**表 1：候选组与实测 SELECT 文件接口返回字节。** 字节数为逐次读取长度之和，包含重复覆盖，不是去重后的文件范围。这里较少字节代表较少接口数据传输，不直接代表更低延迟。两种查询都保留，避免只挑有利于某种布局的结果。

<!-- evidence: layout-projection -->
| 查询 | Layout | min/max 候选组数 | 窄投影读取（B） | 宽投影读取（B） |
|---|---|---:|---:|---:|
| Q_strip | x_major | 1 | 16756 | 33179 |
| Q_strip | y_major | 2 | 17128 | 49974 |
| Q_strip | z_order | 2 | 17128 | 49974 |
| Q_strip | hilbert | 2 | 17128 | 49974 |
| Q_tile | x_major | 2 | 17128 | 49974 |
| Q_tile | y_major | 2 | 17128 | 49974 |
| Q_tile | z_order | 1 | 16756 | 33179 |
| Q_tile | hilbert | 1 | 16756 | 33179 |
<!-- /evidence: layout-projection -->

Q_strip 更适合 x-major；Q_tile 更适合本例的 Z-order/Hilbert 分组。这个小实验能证明**查询形状、布局和投影之间存在可观测联系**，不能证明 Hilbert 总是更好，更不能据此报告大规模系统加速比。

## 7. 几个不能忽略的对照

这些结果也来自实际 SQL；不是理论外推。

| 对照（均为 Q_strip 窄投影，除非注明） | 结果 | 说明 |
|---|---|---|
| row group 从 4 行改为 8 行 | 候选仍为 1 组；候选包含的行从 4 变 8；读数 16756 → 16892 B | 单看组数漏掉了组大小、页头和 footer 的变化 |
| 关闭统计信息 | 候选从 1 组变 4 组；读数为 16894 B | 需要读更多过滤列，但关闭统计也改变页头/文件大小，不能按组数乘原来的 chunk 大小 |
| payload 缩成每行 16 B | 文件仅 3606 B；读数 3978 B；去重覆盖为 3606 B | 首次尾部读取覆盖整文件，之后又读必要列；累计读取量可以超过文件长度 |
| 同一逻辑表拆成两个文件 | 结果相同；读数 33140 B | 两个文件各读一个 16 KB 尾部窗口，再读 372 B 必要列；文件数也有成本 |
| 先导入 DuckDB 表再查询 | 导入阶段 Parquet 返回 83564 B；后续查询返回 0 B Parquet 数据 | 这是存储位置改变，不是 Parquet 布局产生了“零成本查询” |
| 查询 `x>=4 AND x<5`，无匹配 | 0 行、0 候选组，但读取 16384 B | 判断“无结果”也可能需要读取 metadata |

双文件例子的关系定义是：

```sql
CREATE VIEW readings AS
SELECT * FROM read_parquet([
  'examples/parquet_range_layout/evidence/parquet/split_0.parquet',
  'examples/parquet_range_layout/evidence/parquet/split_1.parquet'
]);
```

没有实现分区裁剪或 Iceberg manifest 裁剪。第二个文件即便没有候选组，本次也先付出了尾部读取成本。不能把这个行为泛化为所有带 catalog 的系统都会打开所有文件。

## 8. 怎样计算一个 query 的“真实 cost”

**首先指定测量边界，再计算该边界上的真实量。不存在脱离引擎、存储和缓存状态的唯一 query cost。**

| 量 | 怎么得到 | 本文状态 |
|---|---|---|
| 输出行数 | 完整执行 SQL 并核对结果 | 实测，并与 Python 参考结果核对 |
| 真正含答案的 RG 数 | 在已知全部数据的 demo 中逐行核对组归属 | 精确 ground truth，不是可免费获得的线上指标 |
| min/max 候选 RG 数 | 根据实际统计和谓词保守判定 | metadata 推导；不是解码/读取计数 |
| 候选列 chunk 字节数 | 对候选组与必要列求 `total_compressed_size` 之和 | metadata 模型；不保证等于实际读取 |
| 文件接口返回字节、read 次数 | 对 trace 中每次真实 read 计数 | 实测，是本文主要物理访问指标 |
| 去重字节覆盖 | 同一文件内求所有读取区间的并集长度，再跨文件求和 | 由实测 trace 精确计算 |
| query wall time | `execute + fetchall` 的计时 | 已记录，但单次短查询及 Python tracing 不适合性能结论 |
| SSD 物理字节、网络传输、解码页数 | 分别需要存储层、网络层、reader 解码层的仪器 | **未测量**，不以其他字段代替 |

设一次 SELECT 的 trace 为 `(file_i, offset_i, returned_i)`：

```text
B_returned = sum_i returned_i
N_read     = trace 中 read 调用的次数
B_unique   = sum_文件 |union_i [offset_i, offset_i + returned_i)|
```

并集必须按文件分别计算：两个不同文件的同一偏移不是同一份数据。计返回长度而不是请求长度，可正确处理短读和 EOF。

一个容易实现的预估器是：

```text
B_hat = 预计 metadata 读取量
      + sum_{候选 RG} sum_{过滤列 ∪ 输出列} chunk_compressed_size
```

它适合作为起点，**不是对真实读取量的等式，也不是无条件上界或下界**：metadata 预读可能增加流量；过滤后的延迟取列可能减少流量；page skipping、缓存、读合并和重复读取都会改变结果。本例同时给出了低估和高估的原因。

若目标是实际 SSD I/O，必须在 OS/块设备层测量，并控制或标注页缓存、引擎缓存、并发进程以及预读。`FileIO` 无 Python 缓冲不等于绕过 OS page cache；本例刚生成的本地文件尤其不能称为冷盘。若目标是对象存储费用，应在客户端/服务端记录实际 range 请求、返回字节、重试及请求计费；一个 Python `read()` 不必对应一个 HTTP 请求。

对于时间，应在正常 reader 路径上另做多次运行，固定硬件、线程、查询投影、缓存状态，完整消费结果，报告中位数/分位数及波动；把 tracer 用于解释机制，不把它的微秒级差异当作生产性能。时间包含规划、读取、解压解码、过滤、排序和结果物化，存在并行/重叠，不能仅用字节数除以磁盘带宽得到精确答案。

### 不要直接把 profiler 字段当作物理事实

本次主例 DuckDB JSON profile 的根级 `total_bytes_read=16756` 与 trace 一致，这是可核对的支持证据，不是对所有版本和后端的保证。

但同一个查询的 `cumulative_rows_scanned=16`，而实际只有 RG1 的过滤/输出列被专门读取；另外还有尾部窗口覆盖的数据。这个字段不能直接解释成“解码了 16 行”或“访问了 4 个完整 row groups”。同样，`result_set_size` 不是 Parquet 读数，根级与子算子的字节字段也不一定相同。应先检查字段定义，再用独立 trace 校验所需口径。

## 9. 这和当前论文中的 SFC cost 怎样接起来

对论文而言，最重要的是不要从曲线直接跳到 SSD cost。中间至少有下面这些映射：

```text
空间范围 Q
  → 曲线键集合 / 多个连续键区间
  → 给定实际数据分布后的记录位置
  → 文件和 row group 的分组边界
  → 统计信息保留的候选组
  → 引擎所读的列、页和字节区间
  → 给定缓存/存储条件下的传输和时间
```

本例每个格子恰好一条记录，网格完整、无重复，所以曲线位置可以直接对应排序后的记录位置。生产数据可能稀疏、有热点、同坐标多条记录，**曲线键差不等于记录数差**。还需要数据在键序上的分布，以及文件切分、row group 划分和列大小。

即使已经知道答案在行序中的连续区间数，也还缺少分组对齐信息。例如按 4 行分组，位置 `[3,4]` 和 `[5,6]` 都是一个长度为 2 的连续段，前者跨 2 组，后者只落在 1 组。min/max 还可能像 Q_corner 那样额外保留没有答案的组。

主实验的 Q_strip 给出一个具体参照：

| Layout | 答案在完整行序中的连续段数 | 首尾位置跨度 | 候选 RG 数 |
|---|---:|---:|---:|
| x_major | 1 | 2 | 1 |
| y_major | 2 | 5 | 2 |
| z_order | 2 | 7 | 2 |
| hilbert | 2 | 6 | 2 |

在这个完整网格例子中，后两行的前两项可以对应论文的结构性 local/global cost；它们是扫描排序位置得到的精确 demo 值，不是磁盘读数。Hilbert 与 Z-order 的跨度不同，这个查询的实际读数却相同。第 6 节再改变投影，结构性指标不变，字节数发生明显变化。

还要注意：**普通 Parquet reader 不会因为文件按 Hilbert 排序，就自动把 SQL 的 x/y 范围转成 Hilbert 键区间。** 本例甚至没有保存 Hilbert key 列；引擎利用的是排序造成的 x/y 统计分布。如果提出键区间转换、额外索引或定制 reader，那是需要单独实现和验证的机制。

因此，本例支持写进论文的保守表述是：

> SFC 排序通过改变记录的分组和统计信息，影响 Parquet 范围查询的裁剪机会。结构性 cost 描述这种布局的几何/顺序特征，但要预测实际查询代价，还必须结合数据分布、物理分组、列投影以及 reader 行为。

不支持的表述是：“精确求出 Hilbert cluster 数，就精确求出了 Parquet I/O 或查询时间。”

## 10. 复现、证据位置与适用范围

程序与命令见 [demo README](../examples/parquet_range_layout/README.md)。仓库保留用于测试和文档的 JSON/CSV/SVG 快照；Parquet 二进制文件由程序在本地重新生成，不同步到 GitHub。

| 文件 | 可以核对什么 |
|---|---|
| `parquet/*.parquet`（[本地生成步骤](../examples/parquet_range_layout/README.md#recreate-local-parquet-files)） | 用独立 reader 读取实际记录及 metadata |
| [rows.csv](../examples/parquet_range_layout/evidence/rows.csv) | 每个文件的物理行序、坐标、value、payload 长度 |
| [summary.csv](../examples/parquet_range_layout/evidence/summary.csv) | 27 种 SQL/配置组合的模型与读取指标 |
| [report.json](../examples/parquet_range_layout/evidence/report.json) | 所有列的值/统计/偏移、SQL、结果、各阶段 read 事件、完整 profile、版本及 SHA-256 |
| [demo.py](../examples/parquet_range_layout/demo.py) | 文件生成、元数据分析、真实 read 包装和指标计算 |
| [test_demo.py](../examples/parquet_range_layout/test_demo.py) | 数据一致性、区间计数、模型保守性、快照与文档数值核对 |

例如，在 `report.json` 中查找 `cases["x_major.strip.narrow"]`，其 `first.events` 就是第 5 节的四条读取；`files["x_major.parquet"].row_groups[1].columns` 是对应列块的偏移。`model` 是 metadata 推导，`first/repeat/bind/import` 是各阶段实测，不应混为一谈。导入表 case 的 `model_scope` 明确说明模型只描述导入前的源 Parquet。

交付运行日期为 **2026-10-04（UTC）**，Python 3.9.6、DuckDB 1.4.5、PyArrow 21.0.0、fsspec 2025.10.0，单线程。每个 case 新连接，重复查询在同连接内；OS 缓存未清理。所有 27 个 case 都完整取得结果，与 Python 参考和 DuckDB 原生本地文件路径结果核对，宽投影比较完整 binary 内容而非只比较长度。

这里刻意使用小数据、极小 row group、无压缩、无 page index。page index 是可选的：`ColumnIndex` 提供页级范围，`OffsetIndex` 帮助按行位置定位其他列的页；是否写入和是否被 reader 利用必须分开确认 [7]。本例没有实验验证 page skipping、压缩率收益、远程对象存储、多线程性能，也没有证明某个布局普遍最优。

### 官方来源

以下页面在 2026-10-04 核对；“格式允许什么”与“本次 reader 实际做了什么”分开使用。

1. [Apache Parquet — Concepts](https://parquet.apache.org/docs/concepts/)：row group、column chunk、page 的定义与连续性。
2. [Apache Parquet — File Format](https://parquet.apache.org/docs/file-format/)：文件结构、尾部长度、metadata 和列块位置。
3. [DuckDB — Reading and Writing Parquet Files](https://duckdb.org/docs/current/data/parquet/overview#partial-reading)：过滤/投影下推；同页 “Inserts and Views” 区分导入表和外部 view。
4. [DuckDB — CREATE VIEW](https://duckdb.org/docs/current/sql/statements/create_view)：view 保存查询定义，不物化数据。
5. [DuckDB — Using fsspec Filesystems](https://duckdb.org/docs/current/guides/python/filesystems)：Python 文件系统注册；也提示该路径的性能不能直接等同原生 C++ 文件系统。
6. [PyArrow — parquet.write_table](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.write_table.html)：row group、统计、编码、压缩、page index 与 sorting metadata 参数。
7. [Apache Parquet — Page Index](https://parquet.apache.org/docs/file-format/pageindex/)：可选索引、ColumnIndex/OffsetIndex 的职责与页跳过机制。
8. [Apache Iceberg — Table Spec, Overview](https://iceberg.apache.org/spec/#overview)：表状态、快照、manifest 与数据文件集合的关系。
