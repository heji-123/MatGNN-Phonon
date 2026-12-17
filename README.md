# MatGNN：晶体图神经网络预测声子性质

用 PyTorch Geometric 做晶体图神经网络，预测材料最后一个声子态密度峰位。数据来自 MatBench 的 `matbench_phonons`，目标列是 `last phdos peak`（cm⁻¹）。

## 数据

- 1,265 个晶体结构；
- 目标：最高声子态密度峰位，单位 cm⁻¹；
- 数据下载地址：`https://ml.materialsproject.org/projects/matbench_phonons.json.gz`；
- 5 折随机划分，随机种子 42。

## 做法

- 用 pymatgen 读取结构，按 5 Å 截断构建晶体图；
- 节点特征：元素 one-hot + 原子序数、族、周期、电负性、原子半径、原子量；
- 边特征：原子间距离的高斯 RBF，40 维；
- 模型：3 层 CGCNN 风格的 CGConv，隐藏维度 64，节点均值 + 最大值池化；
- 目标标准化后训练，Adam，batch size 32，最多 20 个 epoch；
- 每折从训练集再分 10% 做验证，按验证 MAE 选模型；
- 评估指标：MAE、RMSE、R²，并与训练集均值基线比较。

## 结果

5 折测试集平均结果：

| 指标 | 结果 |
|---|---:|
| MAE | 85.8 cm⁻¹ |
| R² | 0.907 |
| 均值基线 MAE | 326.0 cm⁻¹ |

各折 MAE 在 73.9–95.3 cm⁻¹，R² 在 0.887–0.926。

## 文件

- `matgnn/data.py`：下载数据、构建晶体图；
- `matgnn/model.py`：CrystalGNN；
- `scripts/train.py`：5 折训练和评估；
- `scripts/analyze.py`：误差分析、散点图和残差图；
- `scripts/predict.py`：用训练好的模型预测单个 CIF；
- `results/metrics.json`：各折指标；
- `results/predictions.csv`：测试集预测；
- `results/figures/`：预测结果图。

## 运行

```bash
python -m pip install -r requirements.txt
python scripts/train.py --folds 5 --epochs 20 --batch-size 32
python scripts/analyze.py
python -m pytest -q
```

单结构预测：

```bash
python scripts/predict.py --cif path/to/structure.cif
```

## 说明

- 这是 5 折随机交叉验证，不是 MatBench 官方划分；
- 模型是简单的 CGCNN 风格实现，没有做 DFT/MD 计算；
- 结果主要用于材料性质预测和误差分析流程验证。
