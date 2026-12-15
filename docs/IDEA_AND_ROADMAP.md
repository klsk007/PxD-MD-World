# MD World Model · 基于 PxD-World 的潜空间分子动力学与跨界面电声子传热

> 来源讨论记录：`conversation://60da7173-d5f9-4e6c-ba11-188797f90be9`（及参考 `PxD-TransJEPA`: `conversation://3a4a6cb2-e3b6-4309-abba-d07af97f50b5`）

## 1. 核心物理洞察与边界

1. **实空间 MD 步进本身几乎零成本**：传统 Born–Oppenheimer MD 99.99% 的耗时在每步调用重型势函数（如每步双宇称 7 层 `EquiformerV3` + 邻接图重建），而非 Velocity Verlet 坐标更新。
2. **纯黑箱 JEPA 式全潜空间自回归不适用于高精度热输运**：脱离显式标量能量泛函与实空间距离的自回归推进会迅速积累误差、破坏能量/动量守恒和微观热流 $\mathbf{J}_Q$，尤其会导致界面传热（Kapitza 热导 / 谱热流分解 SHC）高频声子失真。
3. **在 `PxD-World` (`v0.3.0`) 上做“潜空间 MD”的正确范式**：
   - `PxD-World` 已通过 `variational_scf.py` 将电子状态表示为 $147N$ 维多极矩空间中的**严格强凸变分泛函** $\mathcal{E}_{\mathrm{tot}}(\mathbf{R}, \mathbf{c})$，满足精确 Hellmann–Feynman 定理。
   - **一次锚定 + 潜空间变分动力学（Zero-Reimport Latent Variational MD）**：只在初始参考构型（或大位移触发自适应重锚定时）跑一次重型 `EqV3` 主干提取基底参数与潜锚点；常规晶格振动期间直接在潜空间以相对参考位点位移 $\mathbf{u}_t = \mathbf{R}_t - \boldsymbol{\tau}$ 与电子多极矩偏移 $\boldsymbol{\delta}_t$ 演化显式变分泛函 $\mathcal{E}_{\mathrm{lat}}(\mathbf{u}, \boldsymbol{\delta})$，由 $-\nabla_{\mathbf{u}} \mathcal{E}_{\mathrm{lat}}$ 做严格辛积分并每步直接输出精确三维坐标 $\mathbf{R}_t = \boldsymbol{\tau} + \mathbf{u}_t$。

---

## 2. 两条核心技术主线

### 主线 A：一次锚定 + 潜空间变分 MD 引擎（原型加速与守恒验证）
- **目标**：消除每步 ASE 重建邻接图与每步重跑 7 层双宇称 `EqV3` 的开销，实现 20–100× 加速，同时保持严格能量守恒与声子谱保真度。
- **核心机制**：
  - 一次性调用 `FrozenPxDOracle` / `PxDWorldModel` 提取参考几何基底与 `SCFFunctional` 锚点；
  - 将电子多极矩 $\boldsymbol{\delta}(t)$ 用上一步解热启动（1 步 PCG 或潜空间 XL-BOMD / Car–Parrinello 扩展拉格朗日演化）；
  - 改造 `PxD-TransJEPA` 的 4 槽 Clebsch–Gordan 等变耦合器（将终点意图槽替换为速度 $\mathbf{v}_t$ / 相对位移 $\mathbf{u}_t$ 与可选电子温度 $T_e$），输出标量有效势能残差 $\Delta \mathcal{E}_{\mathrm{lat}}(\mathbf{u}, \boldsymbol{\delta})$；
  - 加入自适应重锚定保险丝（例如 $\max_I \|\mathbf{u}_I(t)\| > 0.25\ \text{Å}$ 时自动刷新 `EqV3` 锚点）。

### 主线 B：金属/半导体异质界面跨界电子–声子传热（双通道 NEMD）
- **物理目标**：在同一闭环模型中定量拆解金属/半导体（如 `Al/GaN`、`Ti/AlN`、`Al/Si`、`Au/Si`）界面的三条传热通道：
  1. 串联通道（金属热电子 $\to$ 金属声子 $\to$ 半导体声子）；
  2. MIGS 金属诱导隙态直接跨界电声子通道；
  3. 镜像库仑拖拽（半导体极性光学声子 Born 有效电荷 $\mathbf{Z}_I^*$ $\leftrightarrow$ 金属屏蔽自由电子）。
- **关键架构升级**：
  1. **空间非均匀金属–介质静电层**：将 `screening.py`（全胞标量 $k_{\mathrm{TF}}$）与 `dielectric.py`（全胞绝缘体 $E_{\mathrm{LR}}^{\mathrm{sc}}$）打通，由逐原子 `FermiDOSHead` 局域态密度 $N_I(E_F)$ 与极化率 $\boldsymbol{\alpha}_I$ 共同驱动空间非均匀屏蔽；
  2. **沿界面法向逐层分辨 `PxD-EPW`**：利用 `wannier_epw.py` 计算层分辨电声子耦合谱 $\alpha^2 F(z, \omega)$ 与界面电子热导；
  3. **混合空间非绝热 NEMD**：体相区跑快速闭环晶格 MD + 一维电子热扩散 $T_e(z, t)$，界面核心 `2–3 nm` 窗口直接演化潜空间 Wannier 密度矩阵 / 有限电子温度 Mermin 自由能。
- **衍生协同**：可直接复用 `upstream/PxD-TransJEPA` 计算界面缺陷迁移能垒与互扩散路径，对比高温退化前后的界面 Kapitza 热导。

---

## 3. 已复制的上游资产清单

| 路径 | 来源 | 核心复用价值 |
| :--- | :--- | :--- |
| `upstream/PxD-World/src/pxd_epc/variational_scf.py` | `PxD-World v0.3.0` | `SCFFunctional`、`PxDSCFModel` / `PxDWorldModel` 强凸变分 SCF 泛函 |
| `upstream/PxD-World/src/pxd_epc/screening.py` | `PxD-World v0.3.0` | `ScreenedHartreeLayer` 倒空间 Yukawa/TF 屏蔽静电层（待升级空间非均匀版） |
| `upstream/PxD-World/src/pxd_epc/dielectric.py` | `PxD-World v0.3.0` | `PxDUniResponseModel`、`BornChargeHead`、`EpsInfHead`、长程偶极静电 |
| `upstream/PxD-World/src/pxd_epc/wannier_epw.py` | `PxD-World v0.3.0` | $O(3)$ 等变 Wannier 哈密顿量 $H(\mathbf{R})$ 与解析导数 $\partial H/\partial \mathbf{R}$ |
| `upstream/PxD-World/src/pxd_epc/backbone.py` | `PxD-World v0.3.0` | `EqV3DifferentiableBackbone` 与轻量蒸馏主干 `StandaloneDualParityBackbone` |
| `upstream/PxD-World/checkpoints/*.pt` | `PxD-World v0.3.0` | `PxD-SCF-Hyd81-SADL.pt`、`PxD-ERC-Wannier-Hyd81.pt` 等 4 个预训练权重 |
| `upstream/PxD-TransJEPA/src/pxd_trans_jepa/oracle.py` | `PxD-TransJEPA v0.2.0` | `FrozenPxDOracle`、`ElectroAtomicState` 冻结封装与隐式微分接口 |
| `upstream/PxD-TransJEPA/src/pxd_trans_jepa/alignment.py` | `PxD-TransJEPA v0.2.0` | LLL 最小镜像、质心零动量投影、`0e + 2e` 晶胞应变分解 |
| `upstream/PxD-TransJEPA/src/pxd_trans_jepa/intent_operator.py` | `PxD-TransJEPA v0.2.0` | 4 槽 Clebsch–Gordan $O(3)$ 等变耦合器参考实现 |
