# Domain LLM Post-Training & Verifiable Evaluation Toolkit

[![CI](https://github.com/fffufan/domain-llm-posttrain-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/fffufan/domain-llm-posttrain-eval/actions/workflows/ci.yml)

**垂直领域大模型后训练工程套件：锚定演化数据合成、四关质量清洗、防泄漏实体切分、SFT / DPO / GRPO (RLVR) 训练配方与客观评测复盘**

---

## 项目定位

这是一个用于展示算法与工程实践能力的独立作品集项目，聚焦垂直领域大模型后训练（Post-Training）的可复现流程设计，包括**能力点拆解、数据质检、防实体泄漏切分、偏好/可验证奖励对齐，以及离线评测与退化分析**。

仓库通过小型公开构造样例演示从候选数据到评测报告的端到端链路。样例指标和资源台账用于验证报告生成，不代表实际模型训练结果。主要实现包括：

1. **锚定原文演化合成（`synthesizer.py`）**：按 `考点分类 × 难度演化算子（Easy / Medium / Hard）× 边界反例/缺证拒答` 三维矩阵异步生成候选指令与 `<think>` 推理链，内置滑动间隔 RPM 限流、指数退避与断点续跑。
2. **四关数据质检漏斗与防泄漏切分（`quality_filter.py`）**：
   - **Gate 1（确定性规则硬过滤）**：Pydantic JSON Schema 校验、AI 套话剔除、n-gram 复读死循环检测、`<think>` 推理链与最终判罚结论自洽性校验；
   - **Gate 2（近似去重与长尾配额均衡）**：基于字符 Shingle 的 **MinHash + Jaccard** 近似重复剔除，配合单考点上限配额防止高频简单题淹没长尾难点；
   - **Gate 3（原文证据锚定防伪与交叉裁判）**：逐条核验 `evidence_quotes` 是否逐字命中给定送审原文（`证据不足拒答` 样本严禁伪造引文），结合异构裁判模型打分过滤幻觉样本；
   - **Gate 4（按业务实体分组切分）**：严格按 `entity_id`（合同/文档实体）分组切分 `train / val / test`，从源头杜绝同一合同不同条款跨集合引发的虚假高分。
3. **SFT / DPO / GRPO (RLVR) 训练配方与防作弊奖励（`formatters.py`, `rewards.py`, `scripts/train_*.sh`）**：
   - 一键导出适配 `ms-swift` / `LLaMA-Factory` 的 SFT、On-policy DPO（`messages + rejected_messages`）与 GRPO 数据集；
   - **防 Reward Hacking 可验证奖励函数**：仅解析 `</think>` 闭合标签后的结构化 JSON 字段判定三态准确性与原文引文真实性（防止模型在 `<think>` 内罗列全部候选标签骗分）；
   - **GRPO 零方差难度预筛**：基于示例基线采样通过率剔除 `pass_rate` 超出 `[0.125, 0.875]` 的样本；
   - **多 LoRA 动态热切换推理服务（`lora_server.py`）**：基于 `PeftModel.load_adapter / set_adapter / disable_adapter` 单底座零权重拷贝动态切换基座、SFT 与 DPO 适配器。
4. **多维量化评测与如实复盘报告生成（`evaluator.py`）**：
   - 同步输出分难度准确率、复杂 JSON 一次合格率、难负例抗干扰率、无依据诚实拒答率及随机采样一致性（**`pass@k` vs `pass^k`**）；
   - **自动检测并披露阶段退化案例（Regressions）**、残余 Bad Case 根因分类，以及演示成本台账（示例见 [`docs/sample_eval_report.md`](docs/sample_eval_report.md)）。

---

## 目录结构

```text
domain-llm-posttrain-eval/
├── configs/
│   └── ds_zero2.json                  # DeepSpeed ZeRO-2 分布式训练配置
├── docs/
│   └── sample_eval_report.md          # 自动生成的量化评测与退化复盘报告示例
├── examples/
│   ├── raw_synthetic_candidates.jsonl # 含正例、边界拒答及6类典型脏数据的脱敏候选集
│   ├── preference_pairs_raw.jsonl     # 基于 SFT 灰区错例构造的同分布 DPO 偏好对
│   ├── benchmark_predictions.jsonl    # 多阶段评测预测与随机采样记录
│   └── grpo_baseline_pass_rates.json  # GRPO 演示样例的基线采样通过率
├── scripts/
│   ├── run_pipeline_demo.py           # 零 GPU 依赖一键跑通清洗、防泄漏切分与评测报告生成
│   ├── train_sft_lora.sh              # 27B/32B 双卡 A800 BF16 LoRA SFT 启动脚本
│   ├── train_dpo_lora.sh              # 共享冻结底座 On-policy DPO 对齐脚本 (含 RPO NLL 稳定项)
│   └── train_grpo_rlvr.sh             # 挂载可验证奖励插件的 GRPO 强化学习脚本
├── src/posttrain_eval/
│   ├── schema.py                      # 核心数据契约与审查输出 Schema
│   ├── synthesizer.py                 # 锚定原文演化异步合成器 (RPM 限流 + 断点续跑)
│   ├── quality_filter.py              # 四关质检漏斗 + MinHash 去重 + 实体隔离切分
│   ├── formatters.py                  # SFT / DPO / GRPO 格式导出与难度方差过滤
│   ├── rewards.py                     # RLVR 可验证奖励函数与 ms-swift ORM 插件注册
│   ├── evaluator.py                   # 多维评测、pass^k 稳定性与退化检测报告引擎
│   └── lora_server.py                 # FastAPI 多 LoRA 适配器热切换对比推理服务
└── tests/                             # Pytest 单元测试套件
```

---

## 30 秒本地快速复现（无需 GPU / API Key）

```bash
# 1. 安装核心依赖与测试工具
pip install -e ".[dev]"

# 2. 运行全套单元测试（验证四关质检、零实体泄漏、防作弊奖励与退化检测）
pytest

# 3. 一键运行端到端清洗导出与评测报告生成流水线
python scripts/run_pipeline_demo.py
```

运行 `python scripts/run_pipeline_demo.py` 后，终端将打印四关淘汰率审计明细与零泄漏验证结果，并在 `docs/sample_eval_report.md` 生成完整的量化对比与问题复盘报告。

---

## 27B / 32B 模型训练启动参考（双卡 80GB A800/H800）

训练脚本基于 `ms-swift` 与 `DeepSpeed ZeRO-2` 编写。SFT 使用 `--dataset` 接收领域和通用 JSONL 两个数据集，并按样本数近似混合为 80/20。准备通用指令数据后，通过 `GENERAL_DATASET` 指定其路径；脚本按领域样本数计算通用样本数。`TRAIN_DATASET`、`DOMAIN_SAMPLE_COUNT` 等变量可覆盖默认值：

```bash
# 阶段一：领域 LoRA SFT（建议混入 20% 通用高质量指令数据防灾难性遗忘）
MODEL_ID="Qwen/Qwen3-32B" GENERAL_DATASET="<general-instructions.jsonl path>" bash scripts/train_sft_lora.sh

# 阶段二：针对灰区摇摆与无依据强答的轻量 On-policy DPO（LoRA 共享冻结底座省显存）
SFT_MERGED_MODEL="output/checkpoints/qwen_domain_sft_merged" bash scripts/train_dpo_lora.sh

# 阶段三（可选）：具备确定性规则判分器的推理任务执行 GRPO + RLVR
SFT_MERGED_MODEL="output/checkpoints/qwen_domain_sft_merged" bash scripts/train_grpo_rlvr.sh
```

上述训练配置是可供适配的启动参考。仓库的快速演示只运行数据和评测流程，不启动大模型训练。

---

## 核心工程经验小结

- **淘汰率优先于盲目扩量**：30B 级基座模型对低质同质化合成数据极敏感；未做去重与引文防伪校验直接全量微调极易引发句式僵化与边界反例幻觉反扑。
- **按实体切分严防数据泄漏**：同一份长合同或规章拆出的多条样本若随机散落进训练集与测试集，会导致评测分数严重虚高。
- **如实追踪跨阶段退化**：DPO 在压制无依据强答幻觉的同时，可能使部分简短合规条款的判断趋于过度保守；每次迭代必须结合单题退化表（Regression Table）定向补齐正反例配比。
