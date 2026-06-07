# Vision Intelligence Pipeline

> 📦 Hermes Skill — 一键安装，跨会话自动触发
>
> 9-scene pipeline: classify → extract → verify → gate → write → re-verify → learn

## 安装（其他 Hermes 上）

```bash
# 一行命令
hermes skills install https://raw.githubusercontent.com/nousresearch-hermes/vision-intelligence/main/SKILL.md

# 安装依赖
pip install paddlepaddle==3.1.1 paddleocr==3.6.0 opencv-python-headless openpyxl

# 系统工具
apt-get install poppler-utils   # 提供 pdftotext
```

## 触发方式

上传任意图片或 PDF，管道自动激活并分类处理。

| 触发方式 | 说明 |
|----------|------|
| 上传图片 (.jpg/.png/.webp) | 自动 SceneClassifier → 提取/识别 |
| 上传 PDF / 扫描件 | 自动 OCR + 逐页结构化提取 |
| "分析这张发票" | 电子发票 → 9字段提取 → 写入飞书表格 |
| "这个Logo是什么品牌" | Color pipeline → SSOT 匹配 → Gate 防幻觉 |

## 能力矩阵

| 场景 | 自动识别 | OCR | 结构化 | 验证 | 存储 |
|------|---------|-----|--------|------|------|
| 🇨🇳 中国电子发票 | ✅ | ✅ | 15字段 | L1-L4 | 飞书 |  
| 🌐 国际专线发票 | ✅ | ✅ | Circuit ID+银行 | L1-L4 | 飞书 |  
| 📋 增值税专票 | ✅ | ✅ | 专票特有字段 | L1-L4 | 飞书 |  
| 🎨 品牌Logo | ✅ | — | 颜色→品牌SSOT | Gate | 日志 |  
| 🔗 网络拓扑 | ✅ | — | 节点+连线 | 10图元 | 日志 |  
| 🆔 身份证/执照 | ✅ | ✅ | 脱敏提取 | L1-L4 | 日志 |  
| 📄 通用文档 | ✅ | ✅ | 全文本 | 基础 | 日志 |

## 验证体系

```
L1 结构完整性 → L2 规则冲突 → L3 置信度评分 → L4 语义一致性
                                                    ↓
                                          Gate (AUTO/FLAG/BLOCK)
                                                    ↓
                                          PostWrite 读回验证+回滚
```

## 飞书集成

写入飞书多维表格（4张关联表：发票 / 线路 / 银行账户 / 主体）

## 性能

- 26页 PDF: 299ms 完成分类+路由
- 单页图片: <200ms 端到端
- Bitable: 3x 指数退避重试

## 从零开始

```bash
# 1. 安装
hermes skills install https://raw.githubusercontent.com/nousresearch-hermes/vision-intelligence/main/SKILL.md

# 2. 加载 skill
hermes -s vision-intelligence

# 3. 上传文件 = 自动处理
```