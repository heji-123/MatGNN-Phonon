# MatGNN：晶体图神经网络预测声子性质

用 PyTorch Geometric 做晶体图神经网络，对比 CGCNN 风格图卷积和 Graph Transformer，预测材料最后一个声子态密度峰位。数据来自 MatBench 的 `matbench_phonons`，目标列是 `last phdos peak`（cm⁻¹）。

## 数据

- 1,265 个晶体结构；
- 目标：last phonon DOS peak，单位 cm⁻¹；
- 数据下载地址：`https://ml.materialsproject.org/projects/matbench_phonons.json.gz`；
- 5 折固定划分，split seed 42。

## 模型

- 图：pymatgen 读取结构，5 Å 截断；节点是元素 one-hot + 6 个原子描述符，边是 40 维距离 RBF；
- CGCNN：3 层 CGConv，hidden 64，节点均值 + 最大值池化；
- Transformer：3 层 TransformerConv，4 heads，hidden 64；
- 训练：目标标准化，Adam，batch size 32，最多 12 个 epoch，验证集 MAE 早停；
- 每个模型跑 3 个随机种子（42/43/44）× 5 折，共 15 次训练。

## 结果

5 折 × 3 seed 的测试结果：

| 模型 | MAE (cm⁻¹) | R² | 3-seed ensemble MAE | ensemble R² | 95% interval coverage |
|---|---:|---:|---:|---:|---:|
| CGCNN | 108.4 ± 14.7 | 0.855 ± 0.033 | 88.7 | 0.887 | 84.9% |
| Transformer | 80.6 ± 8.2 | 0.913 ± 0.028 | 73.7 | 0.928 | 65.5% |
| 均值基线 | 326.0 | — | — | — | — |

Transformer 在 5 折、3 个种子下都比 CGCNN 好，3-seed ensemble 的 MAE 进一步降到 73.7 cm⁻¹。95% 区间覆盖是直接用 ensemble 的 `mean ± 1.96 × std` 算的，没有做 conformal 校准，所以覆盖率不等于 95%。

## 文件

- `matgnn/data.py`：下载数据、构建晶体图；
- `matgnn/model.py`：CGCNN 和 Graph Transformer；
- `scripts/benchmark.py`：多模型、多随机种子、5 折 benchmark；
- `scripts/train_deploy.py`：训练部署模型；
- `scripts/train.py`：单模型训练脚本；
- `scripts/predict.py`：单 CIF 预测；
- `scripts/analyze.py`：误差分析；
- `app/main.py`：FastAPI 推理接口；
- `Dockerfile`：API 容器；
- `results/benchmark_metrics.json`：模型对比和 ensemble 指标；
- `results/benchmark_folds.csv`：每次训练的指标；
- `results/benchmark_predictions.csv`：OOF 预测；
- `results/ensemble_transformer.csv`：Transformer 的 ensemble 预测和区间；
- `results/figures/`：预测结果图。

## 运行

```bash
python -m pip install -r requirements.txt
python scripts/train.py --folds 5 --epochs 20 --batch-size 32
python scripts/benchmark.py --models cgcnn transformer --seeds 42 43 44 --epochs 12 --folds 5
python scripts/train_deploy.py --model transformer --epochs 12
python scripts/analyze.py
python -m pytest -q
```

单结构预测：

```bash
python scripts/predict.py --cif path/to/structure.cif
```

API：

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

请求示例：

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"cif": "data_NaCl\n_cell_length_a 5.64\n..."}'
```

## 说明

- 这是 5 折随机交叉验证，不是 MatBench 官方划分；split seed 固定为 42，模型 seed 变化；
- 模型是 CGCNN 风格实现和 Graph Transformer，没有做 DFT/MD 计算；
- 结果用于材料性质预测、模型对比、误差分析和不确定性分析流程；
- 部署模型用 Transformer，在全部数据上训练 12 个 epoch，保存为 `models/deploy.pt`。
