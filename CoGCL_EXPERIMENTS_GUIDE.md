# CoGCL实验完整指南

## 概述

本指南提供了CoGCL模型深度分析实验的完整说明，包括复现实验、消融实验、超参数实验、t-SNE可视化和对比实验的详细步骤。所有实验脚本都位于ReChorus项目根目录下。

## 实验类型总览

### 1. 复现实验 (`run_reproduce.py`)
**目标**: 验证CoGCL在Amazon-Office数据集上的原始论文结果

**功能**:
- 运行BPRMF、LightGCN和CoGCL三个模型
- 使用论文原始超参数配置
- 计算CoGCL相对于LightGCN的提升百分比
- 生成基准性能结果

**使用方法**:
```bash
cd /root/autodl-tmp/.autodl/ReChorus
conda activate rechorus_env
python run_reproduce.py
```

**输出**:
- `results/reproduction_results.csv`: 完整实验结果
- 控制台输出: 各模型HR@10和NDCG@10指标及CoGCL提升

### 2. 消融实验 (`run_ablation_experiment.py` & `run_ablation_experiments.py`)
**目标**: 量化CoGCL各组件的贡献

**消融配置**:
- **Full Model**: 完整CoGCL模型
- **w/o VQ**: 移除向量量化模块
- **w/o CL**: 移除对比学习模块
- **w/o Virtual Neighbors**: 移除虚拟邻居增强（使用随机边丢弃）

**使用方法**:
```bash
python run_ablation_experiment.py
```

**输出**:
- `results/ablation_experiment_results.csv`: 消融实验结果
- 自动生成柱状图: `results/ablation_study.png`

### 3. 超参数实验 (`run_hyperparameter_experiment.py` & `run_stable_hyperparameter_experiment.py`)
**目标**: 分析超参数敏感度

**测试参数**:
- **λ敏感度**: cl_weight ∈ [0.01, 0.05, 0.1, 0.2, 1.0] (固定K=512)
- **K敏感度**: codebook_size ∈ [128, 256, 512, 1024, 2048] (固定λ=0.1)

**版本区别**:
- `run_hyperparameter_experiment.py`: 标准版本 (warm-up=20 epochs)
- `run_stable_hyperparameter_experiment.py`: 稳定性版本 (warm-up=40 epochs)

**推荐使用**: `run_stable_hyperparameter_experiment.py` (解决warm-up问题)

**使用方法**:
```bash
python run_stable_hyperparameter_experiment.py
```

**输出**:
- `results/stable_lambda_results.csv`: 超参数实验结果
- 折线图: `results/stable_lambda_hyperparameter_analysis.png`
- 对比图: `results/training_stability_analysis.png`

### 4. t-SNE可视化 (`tsne_visualization.py`)
**目标**: 可视化用户嵌入空间分布，对比CoGCL与LightGCN

**功能**:
- 从训练好的模型中提取用户嵌入
- 使用t-SNE降维到2维
- 并排对比LightGCN和CoGCL的嵌入分布
- 可选计算Alignment和Uniformity指标

**使用方法**:
```bash
python tsne_visualization.py
```

**输出**:
- `results/embedding_comparison_tsne.png`: 并排对比图
- 控制台输出: 对称性和均匀性指标

### 5. 对比实验 (`run_contrast_experiment.py`)
**目标**: 全面对比BPRMF、LightGCN和CoGCL在多个数据集上的性能

**数据集**: MovieLens-1M, Grocery

**模型**: BPRMF, LightGCN, CoGCL

**统一配置**: warm_up_epochs=40, cl_weight=0.1, codebook_size=512

**功能**:
- 跨数据集性能对比
- Loss曲线分析
- 稀疏度趋势分析
- CoGCL提升计算

**使用方法**:
```bash
python run_contrast_experiment.py
```

**输出**:
- 模型对比柱状图（各数据集）
- Loss曲线图（各模型）
- 稀疏度趋势图
- 汇总表和提升分析

## 脚本功能分析

### 核心实验脚本（推荐使用）

| 脚本名称 | 功能 | 状态 | 推荐度 | 依赖关系 |
|----------|------|------|--------|----------|
| `run_reproduce.py` | 论文复现实验 | ✅ 唯一版本 | ⭐⭐⭐ | 无依赖 |
| `run_ablation_experiment.py` | 消融实验（Office版） | ✅ 唯一版本  | ⭐⭐⭐ | 无依赖
|
| `run_stable_hyperparameter_experiment.py` | 超参数实验（稳定性版） | ✅ 推荐版本 | ⭐⭐⭐ | 无依赖 |
| `tsne_visualization.py` | t-SNE可视化 | ✅ 唯一版本 | ⭐⭐⭐ | 无依赖 |
| `run_contrast_experiment.py` | 最终对比实验 | ✅ 唯一版本 | ⭐⭐⭐ | 无依赖 |

### 当前保留辅助脚本

| 脚本名称 | 功能 | 状态 | 用途 |
|----------|------|------|------|
 `run_hyperparameter_experiment.py` | 超参数实验（标准版） | ⚠️ 保留但不推荐 | 仅用于对比warm-up效果 |
| `log_visualizer.py` | 日志可视化工具 | ✅ 辅助工具 | 可选，用于日志分析 |
| `test_extended_warmup.py` | warm-up测试 | ✅ 调试工具 | 仅用于开发调试 |

##  推荐实验执行顺序

### 完整实验流程（推荐）:

1. **环境准备**:
   ```bash
   conda activate rechorus_env
   cd /root/autodl-tmp/.autodl/ReChorus
   ```

2. **基准复现**:
   ```bash
   python run_reproduce.py
   # 归档结果到 archive/reproduce_results/
   ```

3. **消融实验**:
   ```bash
   python run_ablation_experiment.py
   # 归档结果到 archive/ablation_results/
   ```

4. **超参数调优**:
   ```bash
   python run_stable_hyperparameter_experiment.py
   # 归档结果到 archive/stable_hyperparameter_study/
   ```

5. **嵌入可视化**:
   ```bash
   python tsne_visualization.py
   # 归档结果到 archive/tsne_visualization/
   ```

6. **对比实验**:
   ```bash
   python run_contrast_experiment.py
   # 归档结果到 archive/final_contrast_experiment/
   ```

## 实验结果解读

### 关键指标
- **HR@10**: Hit Rate @ 10 - 用户前10个推荐中包含正确项的概率
- **NDCG@10**: Normalized Discounted Cumulative Gain @ 10 - 考虑位置偏好的排序质量

### CoGCL性能特征
- **稀疏数据优势**: 在稀疏数据集上提升更明显（Grocery: ~22-46%）
- **训练稳定性**: warm-up时长对CL性能至关重要
- **组件贡献**: 对比学习提供主要性能提升，VQ提供辅助增强
- **超参数敏感性**: λ=0.1在延长warm-up后性能显著提升

### 科学洞察
1. **warm-up机制**: CL训练需要充分的初始化阶段
2. **组件协同**: VQ和CL协同工作，单一移除会降低性能
3. **数据依赖性**: CoGCL在稀疏数据上的优势更明显
4. **嵌入质量**: t-SNE可视化显示CoGCL嵌入更均匀

## 故障排除

### 常见问题
1. **pandas版本兼容性**: 使用`regenerate=1`重新生成.pkl文件
2. **GPU内存不足**: 降低batch_size或使用CPU
3. **训练不稳定**: 检查warm-up设置和learning rate
4. **模型加载失败**: 确保`load=0`进行独立训练

### 调试技巧
- 查看`log/`目录下的详细训练日志
- 使用`log_visualizer.py`分析训练过程
- 检查`results/*.csv`文件的数据完整性

## 技术参考

### CoGCL架构组件
- **Vector Quantization (VQ)**: 离散码本学习
- **Contrastive Learning (CL)**: 对比损失优化嵌入均匀性
- **Virtual Neighbors**: 图增强技术
- **Warm-up Training**: 分阶段训练策略

### 超参数说明
- `cl_weight (λ)`: 对比损失权重，控制CL强度
- `codebook_size (K)`: VQ码本大小
- `cl_tau`: 对比学习温度参数
- `warm_up_epochs`: CL介入前的预热轮数

---

## 脚本依赖关系说明

当前保留的所有脚本都是完全独立的entry points，删除任意一个都不会影响其他脚本：
- `run_reproduce.py`
- `run_stable_hyperparameter_experiment.py`
- `tsne_visualization.py`
- `run_contrast_experiment.py`
- `run_ablation_experiment.py`
- `run_hyperparameter_experiment.py`
- `log_visualizer.py`
- `test_extended_warmup.py`

### 脚本关系总结
所有脚本都通过 `subprocess` 调用 `src/main.py` 执行实际的模型训练，**没有任何依赖关系**。每个脚本都是独立的实验工具，可以单独运行或删除。

