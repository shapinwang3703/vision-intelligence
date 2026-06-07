# Hermes Vision Intelligence Pipeline

> 通用文件识别管道 — PDF / 图片 → 场景分类 → 提取 → 验证 → 存储

## 一键使用

```python
from config.pipeline import RecognitionPipeline

pipeline = RecognitionPipeline()
result = pipeline.process_file("/path/to/file.pdf")

print(result.scene.scene.value)   # chinese_invoice / circuit_invoice / ...
print(result.status.value)        # success / verify_failed / gate_blocked
print(result.verification.level)  # AUTO_WRITE / FLAGGED / BLOCKED
```

## 安装

### 1. 复制目录到目标机器

```bash
cp -r vision_intelligence/ ~/.hermes/brain/
```

### 2. 安装依赖

```bash
# Python 包
pip install Pillow numpy opencv-python-headless paddlepaddle paddleocr

# 系统工具
apt-get install tesseract-ocr tesseract-ocr-chi-sim poppler-utils
```

### 3. 配置飞书 (可选 — 仅结构化存储需要)

在 `~/.hermes/.env` 中设置：

```env
FEISHU_APP_ID=cli_your_app_id
FEISHU_APP_SECRET=your_app_secret
```

飞书应用需要权限：`bitable:app`, `base:app:create`, `drive:permission`

## 支持的场景

| 场景 | 说明 | 示例 |
|------|------|------|
| `chinese_invoice` | 中国电子普通发票 | 餐饮/办公用品/服务费 |
| `circuit_invoice` | PCCW/Console Connect 专线发票 | 国际电路月费 |
| `vat_invoice` | 增值税专用发票 | 进项抵扣用专票 |
| `identity_document` | 身份证/营业执照/护照 | 自动脱敏 |
| `network_incident` | 网络运维事件 | MAC flapping / 故障报告 |
| `brand_logo` | 品牌 Logo 识别 | 颜色 → 品牌名 |
| `topology_diagram` | 网络拓扑图 | 节点 + 连线检测 |
| `general_document` | 通用文档 | 纯文本提取 |
| `unknown` | 未知 | 尽力提取 |

## 管道流程

```
文件 → Stage 0(OCR预览) → Stage 1(场景分类) → Stage 2(智能路由)
    → Stage 3(专用提取器) → Stage 4(四层验证) → Stage 5(置信度闸门)
    → 存储(飞书多维表格+本地JSON) → Stage 6(写入后验证) → Stage 7(学习记录)
```

## 目录结构

```
vision_intelligence/
├── config/
│   ├── pipeline.py          # 总调度器 (唯一公开入口)
│   └── scene_taxonomy.md    # 场景词典
├── extractors/
│   ├── chinese_invoice.py   # 中国电子发票
│   ├── circuit_invoice.py   # 国际专线发票
│   ├── vat_invoice.py       # 增值税专用发票
│   ├── identity_document.py # 身份证件 (含脱敏)
│   └── bank_extractor.py    # 银行信息提取
├── validators/
│   ├── invoice_verifier.py  # L1/L2/L3 发票验证
│   ├── semantic_validator.py # L4 语义一致性
│   ├── confidence_gate.py   # 5规则视觉门控
│   ├── classification_verifier.py # 分类自验证
│   └── judge_engine.py      # 通用Judge框架
├── vision/
│   ├── color_pipeline.py    # 品牌色提取+SSOT
│   ├── topology_detector.py # 拓扑检测 (10图元)
│   └── pdf_intelligence.py  # PDF通用管道
├── storage/
│   └── post_write_verifier.py # 写入后真实比对+回滚
├── learning/
│   ├── generate.py          # 学习日志自动生成
│   └── learning_log.md      # 自动生成的学习日志
├── utils.py                 # 共享工具 (pdftotext)
├── ARCHITECTURE.md          # 完整架构文档
└── README.md                # 本文件
```

## 验证层级

| 层 | 检查内容 | 示例 |
|----|----------|------|
| L1 结构 | 必填字段、金额对账、字段污染 | `总金额 ≠ Σ明细 → 阻断` |
| L2 规则 | 税号格式、税率匹配、大写一致 | `餐饮→6%税率 但提取到13% → 告警` |
| L3 评分 | L1+L2+L4 加权 | 综合置信度 |
| L4 语义 | 角色归属、上下文一致、行业常识 | `付款方 ≠ 收款方 → 阻断` |

## 门控阈值

| 场景 | AUTO | FLAG | 说明 |
|------|------|------|------|
| 电子发票 | 0.95 | 0.80 | 金额/税号必须精确 |
| 专线发票 | 0.95 | 0.80 | 同上 |
| 专票 | 0.95 | 0.80 | 同上 |
| 证件 | 0.90 | 0.75 | PII脱敏后验证 |
| 运维事件 | 0.85 | 0.65 | 文本可容错 |
| 拓扑图 | 0.80 | 0.60 | 节点检测可容错 |
| Logo | 0.75 | 0.55 | 颜色可容错 |

## 扩展新场景

1. 在 `config/pipeline.py` 的 `Scene` 枚举中添加值
2. 在 `SCENE_REGISTRY` 中注册路由
3. 在 `extractors/` 中创建提取器 (实现 `extract_xxx(pdf_path) -> list[dict]`)
4. 可选：在 `validators/semantic_validator.py` 中添加语义规则
5. 更新 `config/scene_taxonomy.md`

## 注意事项

- 银行信息对发票场景是**强制**的 — 缺少银行信息 → BLOCKED
- 身份证件**自动脱敏** — 姓名/身份证号/地址在提取时就模糊化
- PostWrite验证只在**结构化场景**运行 (发票/证件)，文本类文档跳过
- Bitable写入带**3次重试** (指数退避)