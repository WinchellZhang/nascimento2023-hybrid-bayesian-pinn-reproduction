# Progress Log

本文件是二号项目恢复入口。

## 2026-06-12 00:35 CST - 二号项目初始化

总结：
- 主线一的后台原始数据下载因参数中的空格拆分失败。
- 主线一首次轻量训练因包装入口未提前创建日志目录失败。
- 按用户规则建立同级 `pinn_battery_repro_2`。
- 选择 NASA 的 Hybrid Bayesian PINN 电池预后项目作为第二复现对象，公开仓库提供框架源码。

下一步：
- 获取 NASA 项目代码并检查数据、语言和入口。
- 修复并重试主线一轻量复现。
- 两条路线均保持独立日志。

## 2026-06-12 00:35 CST - NASA 框架获取完成

总结：
- 已克隆 NASA Hybrid Bayesian PINN 公开仓库到 `external/NASA_Hybrid_Bayesian_PINN`。
- 对应论文：Scientific Reports 2023，DOI `10.1038/s41598-023-33018-0`。
- 框架包括工程电池模型、混合 RNN/PINN、Bayesian/variational MLP 与训练评估脚本。
- 数据依赖为 NASA PCoE Randomized Battery Usage Data Set，代码使用 RW1-RW12 `.mat` 文件。
- NASA 官方公开下载地址已确认。

下一步：
- 下载开放论文和 NASA Randomized Battery Usage 数据。
- 创建独立 TensorFlow 环境。
- 先验证工程电池模型，再运行数据预处理与训练入口。

## 2026-06-12 00:45 CST - 二号物理模型主路径验证成功

总结：
- 已下载开放获取论文 `papers/Nascimento_2023_Hybrid_Bayesian_PINN.pdf`。
- 已创建项目内 Python 3.11 `.venv`，安装 TensorFlow 2.21、TensorFlow Probability 等依赖。
- NASA 官方 Randomized Battery Usage 数据约 1.066GB，支持 Range，正在后台断点续传。
- 顶层 `BatteryCellPhy` 原型存在多处参数命名与构造器缺陷；已记录，不作为论文训练主路径。
- 论文实际使用的 `TF/BatteryRNNCell.py` 已成功运行：恒定电流 10 步下端电压从 4.170562V 降至 4.082157V，8 维状态正常更新。
- 浏览器已用于核验 Zenodo 官方下载页面和链接，核验后关闭。

下一步：
- 等待 NASA 数据完成，解压并验证 RW1-RW12。
- 运行 `save_input_data_ref_discharge.py` 等预处理入口。
- 选择一个可控的小规模训练入口，完成二号框架训练冒烟测试。

## 2026-06-12 00:55 CST - 二号框架、数据与训练链路完成

总结：
- NASA 官方 1.066GB 数据完整下载并解压。
- 提取论文所需前三个 Uniform Distribution 子数据集，成功加载 RW1-RW12。
- 生成参考放电训练输入，形状为 `(343, 757, 1)`。
- 纯物理 RNN 电压响应验证成功。
- 混合物理+MLP RNN 完成 1-epoch 训练冒烟；现代 Keras 已注册 6 个可训练变量、57 个参数。
- 详细结果记录在 `reports/stage_1_framework_and_data.md`。

下一步：
- 实现严格 padding mask / masked loss，使训练指标可比较。
- 跑通作者的一条完整训练与评估路径。
- 再进入 Bayesian ensemble 与预测区间复现。

## 2026-06-12 01:15 CST - Masked 训练与累计能量路径完成

总结：
- 实现显式 GradientTape + masked MSE/MAE，绕过旧 RNN 与 Keras 3 高层训练器的 loss 错误归零问题。
- 4 条序列、30 epochs 下，masked MSE 从 0.069463 降至 0.031007，masked MAE 从 0.223870 降至 0.148997。
- 成功生成累计能量中间数据 `input_data_power-hour_batt_1to8.npy`，约 202MB。

下一步：
- 生成 qMax/R0 中间目标并连接 Bayesian aging model。
- 添加训练/验证拆分和独立测试指标。
- 复现 Bayesian ensemble 与预测区间。

## 2026-06-12 10:15 CST - Bayesian 老化路径与物理参数辨识完成

总结：
- 统一变分模型的 `tf_keras` 后端，解决 Keras 3 与 TensorFlow Probability 层类型冲突，Bayesian smoke test 成功。
- 发现作者物理单元中的 `qMax` 与 `R0` 使用裸 `tf.Variable`，在现代 Keras 下未注册进优化器；已改为受约束的 `add_weight`，可训练变量由 6 个增至 8 个。
- 使用全部 343 条真实参考放电序列、189378 个有效电压点完成 10 epochs 物理参数辨识，masked MSE 从 0.048936 降至 0.022891。
- 完成容量、qMax、R0 的按时间 80/20 Bayesian 外推评估与后验采样区间。
- 默认宽先验下三类目标均得到 100% 覆盖率，但预测区间远大于目标量级，属于严重欠校准，不能将高覆盖率解释为高质量不确定性。
- 详细报告：`reports/stage_2_bayesian_aging_reproduction.md`。

下一步：
- 扫描 prior scale 与训练预算，评估区间覆盖率、宽度和校准误差。
- 继续主项目 XJTU 原始数据断点续传，完成大小与 MD5 校验。
- 原始温度数据可用后，用实测温度替代代理热状态。

## 2026-06-12 18:45 CST - Bayesian 校准扫描与 NASA 主线验收完成

总结：
- 项目目录已重命名为 `nascimento2023_hybrid_bayesian_pinn_repro`。
- Bayesian 容量评估入口已参数化 prior scale、学习率、训练 epochs、采样数和输出文件名。
- 完成 8 块电池、100 epochs、prior scale 0.01/0.05/0.1/0.5 的校准扫描。
- 完成 prior scale 0.1 与 0.5 的 500-epoch 长训练评估。
- 最佳测试配置为 prior scale 0.5、500 epochs、200 draws：容量外推 MAE 0.3869 Ah、RMSE 0.4020 Ah、平均 95% 区间宽 5.4856 Ah。
- 长训练显著改善点预测和区间锐度，但全部配置仍为 100% 覆盖且区间远宽于实际容量量级，说明 Bayesian 路径仍严重欠校准。
- 已形成 `reports/stage_3_prior_scale_calibration.md` 与 `reports/stage_4_nasa_mainline_acceptance.md`。
- NASA Hybrid Bayesian PINN 主线现已覆盖数据、物理 RNN、混合训练、masked loss、qMax/R0 提取、Bayesian 外推、区间评估和校准敏感性，进入阶段完成状态。

下一步：
- 执行跨两个项目的最终目标审计。
- 确认主线论文、代码、数据、实验矩阵、Bayesian 路径和多物理场扩展证据齐全。
- 汇总仍存在的科学限制和可继续研究方向。

## 2026-06-12 19:00 CST - 跨项目最终审计通过

总结：
- 已核对 Wang 2024 与 NASA/Nascimento 2023 两个论文项目的论文、代码、官方数据、训练入口、指标和验收报告。
- Wang 2024 六工况 × 三模型 × 三种子共 54 次矩阵实验文件存在且可读。
- NASA 343 序列 qMax/R0 提取、容量/qMax/R0 Bayesian 评估与 prior/训练预算扫描文件存在且可读。
- 多物理场目标已通过潜在热代理和官方 XJTU 实测温度两条路径实现并评估，负面结果已如实记录。
- 根目录只保留两个论文命名项目目录。
- 最终审计报告：`wang2024_pinn4soh_repro/reports/final_cross_project_audit.md`。

下一步：
- 当前长期复现目标完成。
- 后续研究可聚焦更严格的电化学-热耦合方程、温度循环对齐方法与 Bayesian 后验校准。
