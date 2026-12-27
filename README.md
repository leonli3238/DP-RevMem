# DP-RevMem：可修订的差分隐私偏好记忆

这里研究 Agent 在总隐私预算有限时如何写入、修订和读取偏好。首轮实验在两个时点联合发布；第二轮实验把未保护的记忆快照留在本地，按问题选公开槽位，首次发布加噪的偏好值，同一版本内复用。读取端只使用已经发布的值和公开输入。写入器可以判断**是否采纳新证据**，不能根据私有内容决定是否绕过隐私机制、改变外发时刻或选择要暴露的槽位。

这是实验室原型，记忆输出是有限类别和相应的公开行为指令。第二轮接入本地模型逐 token 回答问题。没有生成开放式私密摘要、运行在线工具代理或调用付费 API。结果是对 MemPABench 公开模拟交互的离线改编，不是官方任务得分。**目前的结果不支持宣称 RevMem 普遍优于同预算的分步基线。**

- [第二轮实验结果](results/snapshot/README.md)与[快照协议](docs/snapshot.md)：检索、按需发布、跨问题复用和逐 token 回答。可运行[本地问答示例](examples/snapshot.py)。
- [首轮结果与误差诊断](results/README.md)：主实验、附加抽取器、连续九窗与预算拆分。
- [机制、证明和评测口径](docs/protocol.md)：邻接、两版联合采样、稳定性约束及不适用范围。
- [最小在线示例](examples/online.py)：8 次调用、4 次定时发布、重复读同一版本。

## 复现

在 `DP-RevMem/` 目录执行。Python ≥ 3.11，CPU 即可。已在 Linux x86_64、CPython 3.14.6 上跑通。若要复用当前工作区的 `.venv` 和已校验的 `data/`，可直接从 `audit` 开始。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m dp_revmem audit
python -m unittest discover -s tests
```

同版本环境可将安装命令换成 `python -m pip install -c constraints-pilot.txt -e .`。`audit` 不下载数据，枚举 K=2/3 的 720 组配置，包括应当失败的非隐私反例。单元测试另覆盖 K=2…6、零预算和大预算边界。

```bash
# 最小复现：一个来源，四条 persona 时间线
python -m dp_revmem download
python -m dp_revmem replay --epsilon 2 --tau 0.15 --reads 10
python -m dp_revmem rolling
python examples/online.py
```

完整复现首轮实验使用以下命令；输出放在 `runs/`，不覆盖附带的 `results/` 快照。仅 `download` 联网，按固定版本校验 SHA-256。`replay` / `rolling` 对缺失或损坏的数据直接报错，不自动回退到在线接口或合成标签。

```bash
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
sources=(deepseek qwen openai tencent)
python -m dp_revmem download --sources "${sources[@]}" --nli
python -m dp_revmem replay --sources "${sources[@]}" --out runs/pilot
python -m dp_revmem replay --sources "${sources[@]}" --nli --out runs/exploratory-nli
python -m dp_revmem rolling --sources "${sources[@]}" --out runs/rolling
```

`--sources` 是**已公开轨迹的来源**，不指示调用这些模型。`--reads` 表示每版预定读取次数。`--epsilon` 与 `--tau` 控制主对比；`ideal.csv` 和 `sweep.csv` 另使用固定网格。`--nli` 只切换本地写入器。更换平台或 ONNX Runtime 版本时，临界相似度、量化输出可能略有差异。

### 第二轮：固定快照、按需发布与本地生成

**快速复核**：复用附带的逐 token 解码结果及已下载的公开轨迹和编码器，无需安装或加载生成模型。可以修改 `--epsilon` 重新计分。`one_question` 是逐题单独分配，`batch` 才是每位用户整套题共用一个预算。

```bash
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
sources=(deepseek qwen openai tencent)
python -m dp_revmem download --sources "${sources[@]}"  # 已有数据可跳过
python -m dp_revmem snapshot --sources "${sources[@]}" --epsilon 2 \
  --bank results/snapshot/answers.jsonl --check-bank results/snapshot/answers_1.5b.jsonl \
  --fp32-bank results/snapshot/answers_fp32.jsonl --out runs/snapshot
```

复现 `results/snapshot/epsilon8/` 时，将上一条命令改为 `--epsilon 8 --out runs/snapshot/epsilon8`，其余参数不变。两个预算的结果是互斥策略，使用相同的输入和解码表。

**重新生成**：本地 CPU 顺序运行，三套可选权重合计约 4.1 GB。`decode` 固定所有候选指令，不读取用户真值。两个复核版本只跑 16 道控制题；不需要时可去掉相应的下载开关、解码命令和评分参数。

```bash
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
sources=(deepseek qwen openai tencent)
python -m dp_revmem download --sources "${sources[@]}" --reader --check-reader --fp32-reader
python -m dp_revmem decode
python -m dp_revmem decode --check-reader
python -m dp_revmem decode --fp32-reader
python -m dp_revmem snapshot --sources "${sources[@]}" --epsilon 2 \
  --check-bank runs/snapshot/answers_1.5b.jsonl --fp32-bank runs/snapshot/answers_fp32.jsonl
python examples/snapshot.py --fp32-reader  # 也可去掉此参数，使用 INT8
```

## 代码入口

- `snapshot.py`：`freeze()` 构建仅可信侧可见的版本，`Router.rank()` 根据公开问题选键，`SnapshotStore.read()` 计费与缓存。`reader.py` 实现无跨请求状态的自回归解码，`questions.py`、`decode.py`、`snapshot_eval.py` 分别负责问题、候选答案和离线评分。
- `mechanisms.py`：`build_channel()`、完整联合分布 `pmf(a,b)`、因果采样 `begin(a)` 与一次性 `finish(b)`；`audit.py` 穷举有限通道。
- `writer.py`：`SlotMemory.advance()` 每个公开时钟都调用一次，包括空输入；`read()` 返回最近的不可变 `Release`。`cap_boundary=True` 是额外的跨窗保留消融。`Release.instruction()` 可作为偏好提示，**不能授予工具权限或替代用户确认**。
- `traces.py`、`vocabulary.py`、`extraction.py`、`nli.py`：归档白名单、固定候选域和本地文本抽取。`scoring.py` 仅在抽取完毕后读取评分标注。
- `policies.py`、`experiments.py`、`metrics.py`、`rolling.py`：对照、留一用户校准、指标、跨窗状态分布递推。`__main__.py` 提供 CLI。以上模块均在 `dp_revmem/` 下。

## 使用边界

只有已发布的 `Release` 可以跨越信任边界。不要把 `Hit`、`Pending`、原始输入、内部条件分支、未保护的检索键或审计用 PMF 交给外部读者。当前原型假定单写者、按顺序调用；没有持久化防重放账本、崩溃恢复、时序侧信道防护或生产安全认证。对同一个私有窗口重新抽样是新的发布。

单槽位、单窗口的 ε 不自动适用于所有记忆和用户终身历史。`profile`、`slot_timeline`、`profile_timeline` 展示基本组合下的保守拆分。附带结果只用于公开数据研究；每用户指标与参数文件本身没有另做 DP 处理。

## 来源

- Li, Jialin; Chen, Zhenhao; Luo, Hanjun; Salam, Hanan (2026). [Why Bother Me Again? Benchmarking Personal Agent Memory for Interaction Preferences](https://arxiv.org/abs/2610.30485)。[MemPABench traces，固定版本](https://huggingface.co/datasets/mempabench/mempabench-traces/tree/8512718161b8d7119221ee537a66efcebc15fb7c)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目改编了会话筛选、时间划分和计分方式；原始归档与模型均在 `data/`，不随代码分发。
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)（Apache-2.0）；可选 [DeBERTa v3 xsmall zero-shot](https://huggingface.co/MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33)（MIT）。具体版本和哈希见各输出目录 `metadata.json`。
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct)、[Qwen2.5-1.5B-Instruct](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct) 的 ONNX 导出。解码版本和权重哈希见第二轮 `metadata.json`。
- Mori et al., [Differentially Private Synthetic Text Generation for Retrieval-Augmented Generation (RAG)](https://aclanthology.org/2026.findings-acl.62.pdf)。借鉴构建阶段私有化的思路，本项目没有复现其文档聚类或逐 token 私有聚合，也不直接比较两个任务的 ε。与 DP-RAG、DP-MemView 的关系见[快照协议](docs/snapshot.md)。
