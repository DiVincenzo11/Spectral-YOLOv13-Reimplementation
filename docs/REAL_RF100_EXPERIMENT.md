# RF100 珊瑚生长形态检测实验预览

**当前状态为实验预览。正式训练已暂停，尚无完整的九组结果。** 本分支提供数据准备、模型、评估脚本和测试。

实验使用真实照片和人工边界框，检验重建检测器在公开数据上的行为。**任务是珊瑚生长形态检测，不是原论文的四类健康状态评估，也没有时序预测结果。** 原论文 CR-Mix++、原权重和训练日志仍未恢复。

## 数据来源与任务边界

- 原始数据创建者：Nikita Manolis；由 Roboflow 100 发布为 [`coral-lwptl`](https://universe.roboflow.com/roboflow-100/coral-lwptl)。
- 本次固定下载 [LibreYOLO 的公开镜像](https://huggingface.co/datasets/LibreYOLO/coral-lwptl)，revision `83f0a33679b0c845a8370cc2541d745157820fe1`，每个文件按固定 Git blob / LFS 内容哈希与尺寸验证，再记录 SHA-256。
- 镜像导出包含 594 张 640×640 图片、14 类生长形态，CC BY 4.0。原图已做自动定向和 640-square stretch；随附说明表示没有离线增广。下载、准备脚本不生成伪造框或把整图当作目标框。
- 保留该镜像给出的图像级 train/val/test：**427 / 93 / 74**。它不是原论文划分，不与其他镜像或 RF100 报告的数字直接比较。
- 14 类名保持原样；**Columnar 在训练集中没有样本，在验证集中只有一个框，在测试集中没有 GT**。因此这是 14 类标签空间、13 类有训练实例的受限实验；逐类结果和 COCO 实际参与平均的类别数会同时给出。不能声称所有 14 类均已学会。
- 保留真实背景图和全部失败预测。按原图文件标识与解码 RGB 哈希检查，跨划分冲突为 0；pHash 汉明距离≤4 的跨划分候选为 0。pHash 只是筛查，不能证明不存在近重复，也没有建立站点、视频或摄影者独立划分。

准备后的 `manifest.jsonl` 记录每张图片来源、划分、标签、框、文件/像素哈希。若后续数据版本出现同源或完全重复，准备器会将其作为一组，只保留 test 优先、再 val、再 train 的一个代表并写出排除清单。本次未排除图片、未截断框。

## 三组模型

1. **native**：固定 vendor 提交的原生 YOLOv13n，保留 HyperACE / FullPAD neck 与普通 Detect head；其分类/框/DFL 损失使用上游实现。
2. **control**：本仓库的五尺度 FPN 检测器，关闭 WIO 与原型分类，使用线性分类头；用于比较新增模块组合。
3. **spectral**：本仓库的 WIO-Neck＋CP-Head 检测器。使用五尺度、neck width 64、embedding dim 64、nano 主干；Bio-Mamba 关闭。

三个模型共享**完全相同的 COCO 预训练主干第 0–8 层张量**，所有 neck 和目标任务 head 重新初始化；主干也参与训练。原生对照仅加载主干，并不是保留整个 COCO neck 的完整微调配方。固定官方资产 URL 和 SHA-256 见 `scripts/fetch_yolov13_backbone.py`。显式转换器仅在哈希匹配后加载上游 Python 模型对象；之后训练与推理均加载仅含 tensor/基本类型的安全检查点。

原生对照和重建方法的 head、loss、参数量与计算量不同；此比较不能单独证明 WIO 或 CP 各自的贡献。若需分离两者效应，需额外的单模块消融。control 对照的其他公共层同样按种子初始化，不声称每个非主干张量都相同。

## 固定训练和选模协议

- 每组 **80 epoch × 3 个种子（42、43、44）**，共 9 次训练；batch 16，检测输入 320，4 个 DataLoader worker。
- AdamW，学习率 0.001、weight decay 0.0005；3 epoch 线性预热后 cosine 降至初始值的 1%；梯度裁剪 1；无模型 EMA。
- 相同数据顺序种子和 YOLO 默认空间/颜色增广；mosaic、mixup、copy-paste 关闭。为保持架构对照的公共增广，本轮关闭方法专用频域增广。具体配置与上游默认版本共同构成实际配方。
- AMP 训练；DWT/IDWT 子树保持 FP32，解决第三方小波自定义反向在 fp16 中的类型不匹配，其余网络可使用 AMP。GradScaler 初始 scale=1024，标准溢出跳步/缩放行为计数写入历史。
- 每轮在验证集执行 **FP32 COCO bbox AP**，仅按验证 mAP@0.50:0.95 选择最佳权重；默认配置下所有 9 次训练结束后才执行各自测试评测。
- 共同评测：置信度下限 0.001、类别感知 NMS IoU 0.7、每图最多 100 框；预测与 GT 还原至 640×640 数据坐标；使用 `pycocotools==2.0.11`。
- 数据和资源导致的改动均与论文 L/640/300 epoch 配方不同；结果只适用于本轮 RF100 形态检测协议。

同一框仅保留得分最高类别，再执行类别感知 NMS。原型 head 的分数是重建定义的相对原型距离边际乘前景分数，未经校准；不能把显示分数当作识别正确率。

运行环境为 Windows、Python 3.12、PyTorch 2.7.1+cu128、torchvision 0.22.1+cu128、RTX 5070 Ti Laptop 12GB。FlashAttention 扩展未安装，使用 PyTorch SDPA 回退。种子与环境均记录，不保证跨硬件逐 bit 一致。

## 可执行复现入口

从仓库根目录执行，先按官方说明安装适配显卡的 torch/torchvision，然后：

```shell
python -m pip install -r requirements.txt
python -m pytest -q tests
python scripts/download_rf100.py --out data/rf100-source
python scripts/prepare_rf100.py --source data/rf100-source --out data/rf100-prepared
python scripts/fetch_yolov13_backbone.py --out data/yolov13n-coco-backbone.pt
python scripts/run_real_benchmark.py --data-root data/rf100-prepared --backbone data/yolov13n-coco-backbone.pt --out runs/rf100 --epochs 80 --batch 16 --workers 4 --seeds 42,43,44 --device cuda:0
```

输出目录必须不存在。原始官方权重转换过程需要联网下载约 10.6MB；数据约 47.8MB。`data/`、`runs/`、缓存与二进制权重不入 Git。三个种子同样完整训练，不能根据测试集挑选“最好种子”只报一组。

开发阶段另有 seed 0、每组 2 epoch 的 train/val 诊断，并保留最早失败的 AMP 检查；不读取测试图，不作为本轮正式结果。软件诊断及单元测试中的合成数据也不纳入真实数据指标。

## 发布与解读

训练完整结束后，才能汇总训练曲线、逐种子及逐类 COCO 指标和测试预测。报告均值与种子标准差，不把三次运行当作三份独立测试数据；74 张测试图且稀有类样本很少，不能由此推出跨站点泛化或统计显著性。

脚本保存的 checkpoint 只包含模型状态、配置、选模记录及来源信息，不包含恢复训练所需的完整优化器/RNG 状态。本轮没有承诺 resume、Jetson/TensorRT 性能、健康等级性能或 Bio-Mamba 生态预测精度。负结果与失败样例同样保留。

数据来自第三方 CC BY 4.0 研究发布，权利和标注可信度以原来源为准。示例及派生标注图应保留创建者、RF100、镜像和原文件标识，不能把数据集照片署为仓库作者原创。
