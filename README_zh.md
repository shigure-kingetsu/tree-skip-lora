# Tree-Skip LoRA

一种给“单次前向分类器”用的两阶段 LoRA 训练方式，拿来和等预算的平铺微调做对照。
第一阶段让适配器在标签集上的一棵小决策树上训练（Tree），第二阶段让同一个适配器接着训练普通的单步目标（Skip）。
推理时没有树：一个提示词，一个答案。

本仓库放的是：训练脚本、固定的数据子集、**公开基准上每一次运行的逐条预测**，以及一个能在笔记本电脑上从这些文件重算全部表格的脚本。

[English README](README.md) | [结论清单（每条一行）](CONCLUSIONS.md) | [怎么建树](DIMENSION_KEY_SOP.md) | [全部表格](tables/ALL_TABLES.md) | [预注册规程](prereg/) | [第三轮：按节点分配适配器](r3/README.md)

技术报告：*Tree-to-Skip LoRA versus Equal-Budget Flat Fine-Tuning: A Controlled Evaluation on Three Public Benchmarks*，见 [`report/main.pdf`](report/main.pdf)（源文件与编译脚本在 [`report/`](report/)）。

---

## 一句话结论

Tree-Skip **不是**平铺微调的通用替代品。我们的实验里：

- **只有一处得到重复验证的增益。** 低资源法律条款分类（UNFAIR-ToS，取 20% 训练条款，Saul-7B）上，Tree 对不公平条款的排序好于等预算的 Flat：Macro PR-AUC 87.93 对 85.18，+2.75 pp，5/5 份子集领先（运行级 p = 0.0062）。和“第一阶段做了同样类别再平衡的平铺对照”相比也领先 +1.95 pp（5/5 份子集，p = 0.0165），所以不能只用再平衡来解释。
- **但在同一工作点上没有可靠增益。** 把阈值调到 Flat 的干净特异度后，不公平条款召回 +1.98 pp（3/5 份子集，p = 0.3264）。硬判决的 F1 也没有可靠差别。
- **数据够多时看不出差别。** 用 100% 法律训练集，两个预注册指标没有差别：Macro PR-AUC +0.46 pp（p = 0.5506），Global Val-T Micro-F1 +0.05 pp（p = 0.9623），三个种子。几个次要的硬判决指标上 Tree 在 3/3 个种子里更低（Argmax Micro-F1 -1.21 pp，原始 p = 0.0282，未过其 Bonferroni 线）。
- **闭集意图路由上差别不显著。** CLINC150 5-shot、提示词里列出全部标签：预注册的重跑里 All accuracy +0.70 pp（3/3 份子集，p = 0.0664），而同一配置更早的一次运行是 -0.24 pp。预注册的对照臂没有达到判据。
- **不列标签时落后。** CLINC150 5-shot、开放词表提示词：All accuracy -2.82 pp，3/3 份子集落后（运行级 p = 0.0689；第一轮运行，未预注册）。
- **代码缺陷分类上略微落后。** DebugBench Static-12：Macro-F1 -2.15 pp，3/3 个种子落后（原始 p = 0.0473，未过该表的 Bonferroni 线；第一轮运行，未预注册）。
- **树的提示词更短时，第一阶段更省。** 四个设置里第一阶段的耗时比 Flat 少 26.7% 到 65.2%（两个阶段合计少 13.3% 到 32.6%）；平铺提示词反而更短的那个设置里多 34.0%。
- **第三轮给 Tree->Skip 添的都是无效果。** 中文任务四种数据量下 Tree 都没有可靠领先（N = 1,600 时严格正确率 -0.44 pp，1/5 个种子领先，p = 0.4141）；事先盖章的“Tree 校准更好”的预测反向落空（[r3/](r3/README.md)）。
- **树状适配器真正起作用的地方（第三轮，公开数据、小底座）。** 节点各配 LoRA 适配器时，和旧节点*相似*的新节点如果不带回放直接训进它们共用的适配器，会把旧节点冲垮（旧节点掉分比逻辑不同的节点多 +37.40 分，7/7 个种子，在第二个底座上复现）；数据少时，从共用适配器分叉出来学这种节点比从零开一个好，而且只对相似节点成立。见下面“第三轮”一节。

第一阶段的“门控”（树节点在验证集上的指标）对上面这些结果没有预测力：法律的每一次门控都不通过，包括那处增益背后的运行。本项目早先的版本主张过“门控阈值”和“分布外增益”，这两条都已撤回，见 [CONCLUSIONS.md](CONCLUSIONS.md)。

### 总览表

各设置主指标上 Tree->Skip 对等预算 Flat->Flat（取自 [`tables/summary.md`](tables/summary.md)）：

| 设置 | 运行数 | 指标 | Flat | Tree | Tree - Flat (pp) | Tree 领先的运行 | 运行级 p | 读法 |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| 法律 UNFAIR-ToS 20%（Saul-7B） | 5 份子集 | Macro PR-AUC | 85.18 | 87.93 | +2.75 | 5/5 | 0.0062 | Tree 领先；对再平衡平铺对照也领先 +1.95 pp（5/5，p = 0.0165）；预注册判据达成 |
| 法律 UNFAIR-ToS 20%（Saul-7B） | 5 份子集 | Flat 干净特异度下的不公平召回 | 81.05 | 83.02 | +1.98 | 3/5 | 0.3264 | 没有可靠差别（第二个预注册主指标） |
| 法律 UNFAIR-ToS 100%（Saul-7B） | 3 个种子 | Macro PR-AUC | 89.51 | 89.97 | +0.46 | 2/3 | 0.5506 | 没有差别 |
| 法律 UNFAIR-ToS 100%（Saul-7B） | 3 个种子 | Global Val-T Micro-F1 | 80.55 | 80.60 | +0.05 | 1/3 | 0.9623 | 没有差别 |
| CLINC150 5-shot 闭集提示词（Qwen3.5-4B） | 3 份子集 | All accuracy | 90.87 | 91.58 | +0.70 | 3/3 | 0.0664 | 3/3 领先，但 n = 3 时不显著；同一配置的 v4 存档运行是 -0.24 pp；预注册对照臂未达判据 |
| CLINC150 5-shot 闭集提示词（Qwen3.5-4B） | 3 份子集 | OOS F1 | 84.87 | 85.66 | +0.79 | 2/3 | 0.2878 | 没有可靠差别 |
| CLINC150 5-shot 开放提示词（Qwen3.5-4B） | 3 份子集 | All accuracy | 86.33 | 83.52 | -2.82 | 0/3 | 0.0689 | Tree 在 3/3 份上落后 |
| DebugBench Static-12（Qwen2.5-Coder-7B） | 3 个种子 | Macro-F1（12 类） | 80.88 | 78.73 | -2.15 | 0/3 | 0.0473 | Tree 在 3/3 个种子上落后：小幅、方向一致的负面（原始 p < 0.05，未过 Bonferroni 线） |
| DebugBench Static-12（Qwen2.5-Coder-7B） | 3 个种子 | Macro PR-AUC | 87.94 | 85.67 | -2.27 | 0/3 | 0.0305 | 同上 |
| DebugBench 19 类（Qwen3.5-4B） | 1 次运行 | Top-1 | 47.76 | 47.49 | -0.27 | n/a | n/a | 单次运行，没有差别（条目自助法 p = 0.8734） |
| 中文案例，数据不公开（Qwen3.5-4B） | 1 次运行 | Flat 随机干净特异度下检出的真实错例 | 30/45 | 33/45 | +3 条 | n/a | 精确 0.3750 | 同特异度下没有差别；不是单因素对照；测试集在开发过程中被反复使用 |

Flat、Tree 两列是各次运行的均值（%）。运行级 p 是把“一次训练运行”当作重复单位的双侧配对 t 检验。本表没有做多重比较校正；预注册检验的分族与各自的 Bonferroni 线见 [`tables/multiplicity.md`](tables/multiplicity.md)。

---

## 哪些地方有用、有用到什么程度

三轮实验合起来，有三处起了作用，每一处都有前提条件。

| 方面 | 证据 | 条件与限度 |
|:---|:---|:---|
| **少数据** | 法律 20% 数据：Tree 对不公平条款的排序好于 Flat（Macro PR-AUC +2.75 pp，5/5 份子集）。从共用适配器分叉学*相似*的新节点，40 步时好于从零开一个（Qwen +8.44 个 AUC 点，SmolLM2 +10.15；换了问法的旧节点 +16.05）。 | 只有一个数据集、只在排序指标上；中文任务 100 条、400 条都没有增益。分叉的优势到 400 条时消失（-0.16），对逻辑不同的节点不存在，也代替不了数据：分叉用 25 条仍比从零用 100 条低 10.35 分。 |
| **速度** | 训练成本：树的提示词比平铺短时，第一阶段快 26.7% 到 65.2%。学习速度：分叉学相似节点 40 步就到 98.38 AUC，从零开只有 89.95；到 150 步两者持平。 | 省时只是每步 token 更少；平铺提示词更短时第一阶段反而慢 34.0%。学得快只对相似节点成立。 |
| **发现坏数据** | 每组节点一个适配器时，某个节点的数据标错，这个节点的准确率掉 89.82 到 92.07 分，同一适配器里三个无关节点只变动 -0.36。 | 来自“逐个节点评测、逐个替换”，这是树结构天然带来的；我们没有和按类别拆开评测的平铺模型做对照。 |

没有帮助的：数据充足时的准确率、校准、开放词表提示词、细粒度代码缺陷分类。最需要防范的风险：相似节点不带回放训进共用适配器，会冲垮相邻节点（旧节点损失比逻辑不同的节点多 +37.40 分），带回放也会损失几分。

---

## 该不该用

| 你的情况 | 我们看到的 | 建议 |
|:---|:---|:---|
| 标注少、类别不平衡的多标签检测，而且在意排序（PR-AUC、人工复核队列） | 一个数据集、一个底座上 Macro PR-AUC +2.75 pp，5/5 份子集；同阈值下没有可靠增益 | 值得和 Flat 做一次 A/B。每臂至少准备三次运行，一次运行看不出这个量级的差别。 |
| 标注充足 | 预注册指标上没有差别 | 用 Flat；或者只为了第一阶段更省时间而用 Tree（前提是树的提示词短得多）。 |
| 最终提示词里列出合法标签（闭集），且树的提示词比平铺提示词短得多 | 准确率差别不显著；CLINC150 上两个阶段合计耗时少 32.6% | 在意训练时间时可以用；准确率请在自己的验证集上核对。 |
| 最终提示词不列标签（自由文本输出） | Tree 落后 2.82 pp，3/3 份子集 | 不要这样用。 |
| 细粒度的代码缺陷类别 | Tree 在 3/3 个种子上略差 | 用 Flat。 |
| 想靠第一阶段门控提前判断值不值得做 | 在任何一个基准上都没有预测力 | 把门控当作“树数据有没有做错”的自检，不要当作放行信号。 |
| 每组节点一个 LoRA 适配器，要加一个新节点 | 相似节点互相干扰；分叉只在数据少时有用；需要回放（第三轮，小底座） | 逻辑不同的节点单开适配器；相似节点先在分叉出的实验适配器里训到成熟，再带回放并入；每次改动后逐个节点评测。 |

---

## 第三轮：哪些节点该共用一个适配器

实际使用里，树常常落成“一棵适配器树”：语义相容的节点共用一个适配器，逻辑不同的单开，不成熟的节点先放在单独的实验适配器里，成熟后再并入。第三轮在公开数据上检验了这种分配（BLiMP 的语法节点，OLID 作为逻辑不同的节点；Qwen2.5-1.5B 与 SmolLM2-1.7B；7 个验证种子；三份计划都在各自的运行前盖了时间戳；细节与偏离见 [r3/README.md](r3/README.md)，数字见 [`tables/r3_nodes_prereg.md`](tables/r3_nodes_prereg.md)）。

| 预注册的论点 | 结果 |
|:---|:---|
| 相似的新节点不带回放训进共用适配器，旧节点掉分远多于逻辑不同的节点 | 成立：+37.40 分（Qwen），+34.24（SmolLM2），各 7/7 个种子 |
| 带回放时旧节点仍掉一点 | 成立：+3.53 与 +3.81 分，7/7 |
| 步数少时，从共用适配器分叉学相似节点好于从零开一个，且优势取决于相似程度 | 两个底座都成立（H2、H4）；换问法的旧节点也成立（+16.05）；只有 25 条数据时相对逻辑不同节点的优势也成立（+14.89） |
| 权重合并对相似节点的邻居伤害大于对逻辑不同节点的 | 成立：+7.07 |
| 回放 50 条比 400 条遗忘更多 | 成立：+6.84 |
| 冲突节点比同义换问法节点伤害大；合并比回放伤害大；25 条时分叉胜过从零；标错的同义数据会拖累它复述的旧节点 | 不成立（H5、H6、H9、H10、H12） |

次要、描述性的结果：数据到 400 条时分叉优势只剩 -0.16；分叉用 25 条比从零用 100 条低 10.35 分，所以分叉代替不了数据。某个节点的数据标错时，共用适配器里这个节点的准确率掉 92.07 分，而三个无关节点只变动 -0.36：逐节点评测（树天然提供）能看出坏数据落在哪里。我们没有把平铺模型按类别拆开评测作对照，所以不把这一点说成优于平铺训练。

---

## 方法是什么

```text
  Flat->Flat（对照）:  底座 --(S1 步, 平铺提示词)--> 适配器 --(S2 步, 平铺提示词)--> final
  Tree->Skip        :  底座 --(S1 步, 树提示词)----> 适配器 --(S2 步, 平铺提示词)--> final
```

- **树提示词**一次只问两层决策树里的一个节点（“这条条款属于 K1 这一组吗？”“在 K1 组里是哪一类？”）；**平铺提示词**直接问最终标签。
- 两臂的优化步数完全相同，两阶段学习率日程相同（预热、余弦衰减，第二阶段以第一阶段学习率的 0.4 到 0.5 倍重新起步），第二阶段的数据相同，种子相同。只评最终的第二阶段检查点。阈值只在验证集上定。
- 两臂部署出来的模型形态一样：一个 LoRA 适配器，对平铺提示词做一次前向。Tree-Skip 只改变训练过程。

怎么一步步构造树数据，见 [DIMENSION_KEY_SOP.md](DIMENSION_KEY_SOP.md)。

### 训练耗时

取自训练日志，单张 RTX 3090（[`tables/timing.md`](tables/timing.md)，表里同时列出第一阶段每条训练样本的平均 token 数）：

| 设置 | 第一阶段，Tree 对 Flat | 两个阶段合计 | 再加上可选的门控评估 | 原因 |
|:---|---:|---:|---:|:---|
| 法律 20%（Saul-7B） | -40.7% | -19.8% | -3.3% | 每条训练样本，树提示词平均约 120 个 token，平铺提示词约 256 个 |
| 法律 100%（Saul-7B） | -40.9% | -17.6% | -13.8% | 同上 |
| CLINC150 闭集（Qwen3.5-4B） | -65.2% | -32.6% | -28.5% | 平铺提示词要列出全部 151 个标签（551 个 token 对 111 个） |
| DebugBench Static-12（Coder-7B） | -26.7% | -13.3% | -12.4% | 树提示词更短（约 322 个 token 对 480 个） |
| CLINC150 开放提示词（Qwen3.5-4B） | +34.0% | +16.8% | +40.7% | 这里是平铺提示词更短（59 个 token 对 111 个） |

两臂的优化步数始终相同，省下来的只是每一步要处理的 token 数。

---

## 不用 GPU 重算全部表格

```bash
pip install -r requirements-tables.txt        # 只需要 numpy
python scripts/make_all_tables.py             # 笔记本电脑上约 4 分钟，写入 tables/
python scripts/make_all_tables.py --check     # 重新计算并核对 tables/ 没有变化
python scripts/check_docs.py                  # 文档里引用的每个数字都能在表里找到
```

`make_all_tables.py` 只读 `artifacts/`（逐条预测、每次运行的结果文件、数据清单、过滤后的训练日志）、`subsets/` 和 `recipes/clinc150_qwen4b/domains.json`。
对每一组对照，它给出：各次运行各自的差值、运行级配对 t 检验、10,000 次条目级配对自助法，以及检验的个数和对应的 Bonferroni 线；法律 20%、CLINC150、DebugBench 19 类和中文案例另给逐次运行的精确 McNemar 检验；有分数可用时给同特异度指标。
它还会把训练机当时写下的 89 个结果文件里的 1,987 个数值从预测文件重新推一遍，有一个对不上就停下。
输出在 Windows 和 Linux 上逐字节相同；`tables/INPUT_SHA256.txt` 列出每个输入文件的 SHA-256。

## 重跑训练（一张 24 GB 显卡）

```bash
pip install -r requirements.txt

# 法律 UNFAIR-ToS：5 份子集 x 3 臂、种子块、100% x 3 个种子、RebalFlat（R2-1、R2-2）
python recipes/unfair_tos_saul7b/build_r2_rebal.py --out_dir data/unfair_tos_r2 --subsets_dir subsets
MODE=r2_all MODEL_DIR=Equall/Saul-7B-Instruct-v1 DATA_DIR=data/unfair_tos_r2 bash recipes/unfair_tos_saul7b/run_r2_legal.sh

# CLINC150 闭集：Flat、Tree、TreeOOS625 x 3 份子集，带第一阶段门控评估（R2-3）
python recipes/clinc150_qwen4b/build_closed_datasets.py --out_dir data/clinc_closed --subsets_dir subsets \
    --domains_json recipes/clinc150_qwen4b/domains.json
RUN_MODE=all MODEL_DIR=Qwen/Qwen3.5-4B DATA_DIR=data/clinc_closed bash recipes/clinc150_qwen4b/run_closed.sh

# CLINC150 开放提示词（v4）
python recipes/clinc150_qwen4b/build_datasets.py --out_dir data/clinc150 --subsets_dir subsets \
    --domains_json recipes/clinc150_qwen4b/domains.json
MODEL_DIR=Qwen/Qwen3.5-4B DATA_DIR=data/clinc150 bash recipes/clinc150_qwen4b/run_all.sh

# DebugBench Static-12，三个种子（v4）
python recipes/debugbench_coder7b/build_static12.py --out_dir data/debugbench_static12 \
    --slug_splits_json subsets/debugbench_slug_splits.json
MODEL_DIR=Qwen/Qwen2.5-Coder-7B-Instruct DATA_DIR=data/debugbench_static12 bash recipes/debugbench_coder7b/run_static12.sh
```

只跑过一次的诊断性实验：

```bash
# Tree4（法律，把一个组拆成两个）：需要第一轮的法律数据
python recipes/unfair_tos_saul7b/build_datasets.py --out_dir data/unfair_tos --subsets_dir subsets
MODEL_DIR=Equall/Saul-7B-Instruct-v1 DATA_DIR=data/unfair_tos bash recipes/unfair_tos_saul7b/run_tree4_ablation.sh

# DebugBench Clean-16 门控探针（只有第一阶段；脚本自己建数据）
MODEL_DIR=Qwen/Qwen2.5-Coder-7B-Instruct bash recipes/debugbench_coder7b/run_clean16_probe.sh

# DebugBench 19 类
python recipes/debugbench_qwen4b/build_datasets.py --out_dir data/debugbench --subsets_dir subsets
MODEL_DIR=Qwen/Qwen3.5-4B DATA_DIR=data/debugbench bash recipes/debugbench_qwen4b/run_all.sh
```

Tree4 和 Clean-16 的运行脚本是在这两次运行之后补写的，用来记录当时的设置。脚本里的步数、学习率、种子与日志一致；Clean-16 脚本里的批大小与最大长度在当时的日志里没有打印，无法核对；两个脚本都没有按现在的样子从头到尾执行过。
原始运行的耗时见 [`tables/timing.md`](tables/timing.md) 和 [`tables/timeline.md`](tables/timeline.md)。

GPU 上重跑不会逐位相同。我们自己用同样的数据文件和种子（就日志能看到的范围，设置也相同）重跑一个 CLINC150 配置时，5,500 条测试预测里有 174 到 325 条变了，All accuracy 最多移动 0.95 pp（[`tables/clinc_closed_rerun.md`](tables/clinc_closed_rerun.md)）。请按这个幅度预期波动。

闭集 CLINC150 的提示词约 551 个 token。`run_closed.sh` 设了 `MAX_LEN=768`；训练脚本会打印被截断的行数，不为零时给出警告。

---

## 更细的结果

全部表格（带表注）在 [`tables/ALL_TABLES.md`](tables/ALL_TABLES.md)。主要的几张：

### 法律 UNFAIR-ToS，20% 训练条款（预注册，R2-1）

三个臂、五份固定子集、每臂 148 个优化步、1,607 条测试条款。

| 对照 | 指标 | 平均差 (pp) | 领先的子集 | 运行级 p | 条目自助法 95% 区间 | 条目自助法 p |
|:---|:---|---:|---:|---:|---:|---:|
| Tree - Flat | Macro PR-AUC | +2.75 | 5/5 | 0.0062 | [+0.93, +4.44] | 0.0026 |
| Tree - Flat | Flat 干净特异度下的不公平召回 | +1.98 | 3/5 | 0.3264 | [-0.35, +4.22] | 0.1020 |
| Tree - RebalFlat | Macro PR-AUC | +1.95 | 5/5 | 0.0165 | [+0.30, +3.30] | 0.0206 |
| Tree - RebalFlat | Flat 干净特异度下的不公平召回 | +1.98 | 4/5 | 0.1416 | [-0.53, +4.19] | 0.1318 |
| RebalFlat - Flat | Macro PR-AUC | +0.80 | 3/5 | 0.3803 | [-0.46, +2.10] | 0.2398 |
| RebalFlat - Flat | Flat 干净特异度下的不公平召回 | +0.00 | 3/5 | 1.0000 | [-1.88, +2.16] | 0.9454 |

共六项检验，Bonferroni 线是 0.0083，只有 Tree - Flat 的 Macro PR-AUC 低于这条线。预注册的判读规则（Tree 对 RebalFlat，两个指标，线 0.025）靠 Macro PR-AUC 一项达成。
逐子集的数值、只换种子的那一组、逐次运行的精确 McNemar 检验和整条特异度曲线，见
[`legal20_primary`](tables/legal20_primary.md)、[`legal20_tests`](tables/legal20_tests.md)、[`legal20_seeds`](tables/legal20_seeds.md)、[`legal20_mcnemar`](tables/legal20_mcnemar.md)、[`legal20_spec_curve`](tables/legal20_spec_curve.md)、[`legal20_secondary`](tables/legal20_secondary.md)。

第一阶段的数据：Tree 与 RebalFlat 的训练行有 61.6% 到 62.8% 来自不公平条款，Flat 是 17.7% 到 20.2%（[`legal_stage1_mix`](tables/legal_stage1_mix.md)）。五份子集两两共用 198 到 234 条条款，而且每份子集各用一个训练种子。法律的每一次 Tree 运行，第一阶段门控都不通过（[`legal_gates`](tables/legal_gates.md)）。

### 法律 UNFAIR-ToS，100%（预注册，R2-2）

三个种子、650 步：两个主指标都没有差别（[`legal100_primary`](tables/legal100_primary.md)、[`legal100_secondary`](tables/legal100_secondary.md)）。RebalFlat 和 Tree4 两个臂只跑了一个种子，属于诊断性观察（[`legal100_seed42_diag`](tables/legal100_seed42_diag.md)）。

### CLINC150 5-shot（151 类，Qwen3.5-4B）

- **闭集提示词，预注册重跑（R2-3）：** [`clinc_closed_runs`](tables/clinc_closed_runs.md)、[`clinc_closed_tests`](tables/clinc_closed_tests.md)。存档的第一次运行与重跑并排：[`clinc_closed_rerun`](tables/clinc_closed_rerun.md)。
- **开放提示词（v4）：** [`clinc_open_runs`](tables/clinc_open_runs.md)、[`clinc_open_tests`](tables/clinc_open_tests.md)。
- 门控与逐次运行的精确检验：[`clinc_gates`](tables/clinc_gates.md)、[`clinc_mcnemar`](tables/clinc_mcnemar.md)。

三份 5-shot 子集的域内训练行互不重叠；它们的 OOS 行取自同一个 100 条的池子，互相有重叠。

### DebugBench（代码缺陷类别）

- **Static-12，三个种子（v4）：** [`static12`](tables/static12.md)、[`static12_boot`](tables/static12_boot.md)、[`static12_runs`](tables/static12_runs.md)。
- **19 类只有一次运行；Clean-16 只做了第一阶段：** [`debug19`](tables/debug19.md)、[`debug_gates`](tables/debug_gates.md)。

### 中文案例（不能由本仓库复现）

本项目起因于一个中文文本上的实战式研究（Qwen3.5-4B）。它的测试条目和逐条预测带有原文，不公开；随仓只放汇总计数（`artifacts/zh_case/zh_case_summary.json`，对应表格 [`zh_case`](tables/zh_case.md)、[`zh_spec_curve`](tables/zh_spec_curve.md)、[`zh_checkpoints`](tables/zh_checkpoints.md)、[`zh_composition`](tables/zh_composition.md)）。
在 Flat 的特异度下，Tree 检出 33/45 条真实错例，Flat 检出 30/45 条（精确检验 p = 0.3750）。它不是单因素对照，测试集在开发过程中被反复使用，测试里的真实错例也不是分布外样本。请把它当作案例，不要当作证据。
标注口径声明：全部测试集标签及线上抽样真实错例（4 类 n=45、`huan` n=26）均由双中转模型交集标注（`gemini-4-neon` 与 `gemini-4-hydrogen-low` 的交集）生成，不含用户私密内容。

---

## 已知局限

- **运行次数少。** 每组对照只有三到五次运行。三次运行时配对 t 检验要 |t| > 4.30 才能到 p < 0.05：闭集 CLINC150 上的 +0.70 pp 三次运行全为正，也没有达到。
- **正面结果只有一处。** 唯一得到重复验证的增益来自一个数据集、一个底座、一种步数预算，而且是排序指标。
- **各次重复并不独立。** 法律子集之间有重叠，且每份子集各用一个种子；CLINC150 的子集共用部分 OOS 行。
- **只有一部分是预注册的。** 第二轮的规程是在看过第一轮结果之后写的。法律 20% 五份子集里的三份、以及 100% 的种子 42，其 Flat、Tree 运行早于规程。闭集 CLINC150 这个设置本身是在看到开放提示词的结果之后才加的。开放提示词的 CLINC150、DebugBench 和中文案例都没有预注册。第二轮第一个进程（CLINC150）的启动时间没有记录：它与规程的时间戳只差几分钟，日志无法说明谁先谁后（见 [`prereg/README.md`](prereg/README.md)）。
- **重跑的波动与部分效应同量级**（见上面的 CLINC150 重跑）。
- **没有机制层面的解释。** 这里没有任何实验说明法律上的增益为什么出现。
- **没跑完的运行：** [`tables/runs_incomplete.md`](tables/runs_incomplete.md)。
- **第三轮的节点实验**只用了二分类节点、两个公开数据集、15 亿到 17 亿参数的底座和很短的训练预算；只有 H1-H4 在第二个底座上复现；报告的 17 个检验没有做多重比较校正。OLID 的树与平铺对比被实验者提前停掉（[r3/README.md](r3/README.md)）。

## 仓库结构

```text
recipes/     各基准的训练、评估与评分代码（就是跑出这些结果的代码）
subsets/     固定子集的下标名单与题目划分（不含数据集原文）
artifacts/   每次运行的逐条预测、结果文件、数据清单与过滤后的日志
scripts/     make_all_tables.py、check_docs.py、filter_training_logs.py、zh_case_summarize.py
tables/      生成的表格（Markdown 与 LaTeX）、numbers.json、INPUT_SHA256.txt
prereg/      第二轮规程及其 RFC 3161 时间戳
r3/          第三轮：十份盖了时间戳的计划、脚本、事后分析和说明（预测在 artifacts/r3_*）
report/      技术报告（main.pdf、LaTeX 源文件与编译脚本；表格直接读 tables/）
proof/       本仓库的 SHA-256 清单、两份 RFC 3161 时间戳、VERIFY.sh 和 MAKE_PROOF.sh
```

## 数据、模型与许可

- 本仓库的代码：MIT（[LICENSE](LICENSE)）。许可覆盖代码和由代码生成的文件，不覆盖数据集、模型和技术报告。
- 技术报告（`report/main.tex`、`report/main.pdf`）：CC BY 4.0。
- 数据集由建数据脚本下载，本仓库不再分发：`coastalcph/lex_glue`（`unfair_tos`，CC-BY-4.0）、`clinc/clinc_oos`（`small`，CC-BY-3.0）、`Rtian/DebugBench`（Apache-2.0）。`subsets/` 里只有下标名单和题目标识。
- 底座模型：`Equall/Saul-7B-Instruct-v1`、`Qwen/Qwen3.5-4B`、`Qwen/Qwen2.5-Coder-7B-Instruct`，各按其自身许可。
- 第三轮：`nyu-mll/blimp`（CC BY 4.0）、`christophsonntag/OLID`、`Qwen/Qwen2.5-1.5B-Instruct`、`HuggingFaceTB/SmolLM2-1.7B-Instruct`（Apache-2.0），本仓库不再分发。
- `artifacts/` 里只有编号、标签、预测和概率，没有数据集原文（[artifacts/README.md](artifacts/README.md)）。

## 存证说明

`proof/` 保存本仓库每个文件的 SHA-256 清单，以及对该清单的两份相互独立的 RFC 3161 时间戳（DigiCert 与 Sectigo）。`bash proof/VERIFY.sh` 可在 Linux、macOS 和 Git Bash 上校验。
`prereg/` 保存第二轮规程及其时间戳（2026-12-11 17:03 UTC），取得时还没有任何第二轮结果；关于第二轮第一个进程的启动，日志能说明什么、不能说明什么，见 [`prereg/README.md`](prereg/README.md)。`r3/prereg/` 保存第三轮的十份计划，每份都在它管的运行开始前取得了 DigiCert 时间戳。

## 引用

```bibtex
@techreport{treeskip2026,
  title       = {Tree-to-Skip LoRA versus Equal-Budget Flat Fine-Tuning: A Controlled Evaluation on Three Public Benchmarks},
  author      = {Shigure Kingetsu},
  year        = {2026},
  type        = {Technical report},
  url         = {https://github.com/shigure-kingetsu/tree-skip-lora},
  note        = {Release v1.0.0; report/main.pdf of the repository}
}
```

问题与更正请在 `https://github.com/shigure-kingetsu/tree-skip-lora` 提 issue。
