# 观澜 01 · 大客流风险识别与预警（SAIG 赛题 #01）

面向「平安街区」场景的本地离线大客流分析与预警工具。稀疏场景采用 **YOLOX-S** 检测行人（远景自动启用双尺度分块与水平翻转复查），密集场景自动切换 **CSRNet** 对区域密度图求和，配合两份本地拟合的 66 维轻量复核权重（`view.npy`、`pole25.npy`）滤除杆件等误检。系统全部推理与数据持久化均在本机离线完成，仅输出辅助提示，保留人工复核，不做人脸识别与身份比对。

---

## 一、核心功能与验收对照（SAIG #01）

| 验收项 | 本项目实现 |
| --- | --- |
| 划定区域统计与出入口进出 | 支持自定义绘制多边形/矩形区域与实际面积输入；多选同机位连续图片可绘制出入口统计线并计算进出人数 |
| 人群密度热力图 | 实时叠加高斯/密度热力图与 3×3 九宫格分区点数 |
| 四级密度预警与可配置阈值 | 支持蓝/黄/橙/红四级密度预警，界面实时修改分级起点与人数阈值，超限弹出醒目横幅 |
| 未来 10 分钟人数趋势 | 同机位等时间间隔序列自动给出 +5 分钟、+10 分钟短期线性外推趋势 |
| 本地持久化与交互体验 | **SQLite (`程序/guanlan01.db`)** 持久化推理记录与预警配置；支持**明暗主题一键切换**与**手机端响应式适配** |
| 处理速度与精度 | 单帧本地 ONNX Runtime（支持 DirectML）耗时约 138–695 ms；10 张 ShanghaiTech Part A 综合绝对相对误差 14.65%（3 张 ≤10%） |

---

## 二、前后端分离架构与数据库结构

系统采用清晰的前后端职责分离设计，**前端界面不直连数据库，所有推理与数据读写均经后端 HTTP API 完成**：

```text
guanlan-saig01/
├── 一键启动.cmd                  # Windows 一键安装校验与启动脚本
├── requirements.txt              # Python 依赖清单
├── README.md                     # 项目、模型引用、部署与 AI 声明文档
├── AI样图/                       # 6 张 AI 合成演示样图（仅用于界面演示，不参与实拍评测）
├── 验收截图/                     # 9 张实机运行验收截图
├── 模型权重与训练/               # 完整权重复现脚本（replay.py / 一键复现.cmd）与记录
└── 程序/
    ├── index.html                # 前端：客流研判主界面（支持明暗主题切换 & 移动端适配）
    ├── admin.html                # 前端：运行后台监控界面（展示推理日志与 SQLite 记录）
    ├── viewer.js                 # 前端：画布缩放、划区、热力图与交互渲染
    ├── main.py                   # 后端：HTTP API 服务、YOLOX-S 推理、SQLite 持久化
    ├── crowd.py                  # 后端：CSRNet 密集人群密度图估算引擎
    ├── viewmodel.py / shadow.py  # 后端：66 维几何外观特征提取与阴影过滤
    ├── guanlan01.db              # 数据库：SQLite (WAL 模式，首次运行自动创建)
    └── s.onnx / csr.onnx / view.npy / pole25.npy
```

- **核心后端接口**：
  - `POST /auto`、`/density`、`/markers`：接收前端上传图片，执行 YOLOX-S / CSRNet 本地推理并将摘要持久化写入 SQLite
  - `GET /stats`：返回最近推理记录（读取自 SQLite `inspections` 表）、推理设备、耗时与权重信息
  - `GET/POST /api/settings`：读写 SQLite `settings` 表中的阈值与区域配置
- **SQLite 数据库表 (`程序/guanlan01.db`)**：
  - `inspections`：持久化存储每次研判时间、分支模式（YOLOX-S/CSRNet）、远景复查状态、候选框/过滤数/保留数、密度估算与耗时
  - `settings`：键值持久化存储阈值与界面配置

---

## 三、部署与一键启动说明

运行环境：Windows 10/11 x64，Python 3.11+（支持 CPU 或 DirectML GPU 加速）。

### 方式一：一键启动（推荐）
双击项目根目录下的 `一键启动.cmd`，或在终端运行：
```powershell
.\一键启动.cmd
```

### 方式二：命令行手动启动
```powershell
python -m pip install -r requirements.txt
python -X utf8 程序/main.py
```
启动后终端会输出 SQLite 数据库路径、推理加速后端（DirectML/CPU）及本机访问地址（默认 `http://127.0.0.1:58735`），浏览器自动打开研判界面；点击右上角「运行后台」可查看 SQLite 持久化记录与模型状态。

---

## 四、模型来源、引用与开源许可

| 模型/权重文件 | 用途 | 原始来源与引用链接 | 开源许可 |
| --- | --- | --- | --- |
| `程序/s.onnx` | 稀疏场景行人检测（YOLOX-S） | [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)（Ge et al., *YOLOX: Exceeding YOLO Series in 2021*, arXiv:2107.08430） | Apache-2.0（见 `程序/LICENSE-YOLOX`） |
| `程序/csr.onnx` | 密集场景人群密度图估算（CSRNet） | [leeyeehoo/CSRNet-pytorch](https://github.com/leeyeehoo/CSRNet-pytorch)（Li et al., *CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes*, CVPR 2018） | MIT（见 `程序/LICENSE-CSRNet.txt`、`程序/CSRNet-model-card.md`） |
| `程序/view.npy`、`程序/pole25.npy` | 本地拟合 66 维轻量复核权重（过滤杆件等误检） | 本项目本地拟合训练，完整复现方法与数据索引见 `模型权重与训练/模型权重与完整训练方法.html`，运行 `python 模型权重与训练/replay.py` 可完整复现 | 本仓库开源 |
| 评测基准参考 | 密集人群误差验证 | ShanghaiTech Part A 公开人群计数基准（测试图未随仓库分发） | 公开学术数据集 |

---

## 五、AI 辅助开发与合规声明

- **AI 辅助开发声明**：本项目在架构设计、前后端界面代码迭代、文档编写与演示样图制作过程中使用了生成式 AI（GPT 等大语言模型及图像生成工具）辅助开发，所有核心代码、权重校验与推理链路均由作者在本地真实运行验证。
- **素材与隐私红线**：`AI样图/` 目录下 6 张图片均为 AI 生成合成图（已标注「AI 生成」），仅用于界面功能演示；本系统 100% 本地离线运行，**不做人脸识别、不做身份比对、不上传第三方云端、禁用真实监控图片**，所有识别结果仅作辅助提示交人工复核。

![运行后台](验收截图/9.png)
