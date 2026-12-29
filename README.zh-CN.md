<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Ziqi/clinproof/main/assets/clinproof-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Ziqi/clinproof/main/assets/clinproof-light.svg" />
    <img alt="clinproof" src="https://raw.githubusercontent.com/Ziqi/clinproof/main/assets/clinproof-light.svg" width="360" />
  </picture>
</p>

<p align="center">
  面向医学与生命科学大模型输出的 Python 规则核验库，用于对照结构化源记录检查化验数值、单位换算、截断不等式、纵向趋势、CPIC 药物基因组、变异评分与小分子药理陈述。
</p>

<p align="center">
  <a href="https://github.com/Ziqi/clinproof/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-0F172A?style=flat-square" /></a>
  <a href="https://pypi.org/project/clinproof/"><img alt="PyPI" src="https://img.shields.io/badge/pypi-clinproof-0F172A?style=flat-square" /></a>
  <img alt="零第三方依赖" src="https://img.shields.io/badge/dependencies-0%20stdlib%20only-0F766E?style=flat-square" />
</p>

<p align="center">
  <a href="https://github.com/Ziqi/clinproof/blob/main/README.md">English</a> ·
  <a href="#模块与覆盖边界">模块边界</a> ·
  <a href="#命令行">命令行</a> ·
  <a href="https://github.com/Ziqi/clinproof/blob/main/SECURITY.md">安全规范</a> ·
  <a href="#非医疗器械non-samd声明">非医疗器械声明</a>
</p>

---

## 安装

需要 Python 3.11 及以上版本，仅使用标准库，可完全离线运行。

```bash
pip install clinproof
```

## 快速上手

```python
import clinproof

records = [
    clinproof.LabRecord(name="糖化血红蛋白", loinc_code="4548-4", value="5.6", unit="%", collected_at="2025-10-01"),
    clinproof.LabRecord(name="糖化血红蛋白", loinc_code="4548-4", value="6.3", unit="%", collected_at="2026-11-18"),
]
report = clinproof.verify_clinical_output(
    "2026-11-18 您的 HbA1c 下降至 5.1%，建议继续服用氯吡格雷 75mg。",
    records=records,
    genotypes={"CYP2C19": "*2/*2"},
)
for f in report.findings:
    print(f"{f.severity} {f.code}: {f.message}")
```

输出：

```text
ERROR NUMERIC_ECHO_MISMATCH: Hallucinated/ungrounded lab value 5.1 % for 4548-4; source records contain: [5.6 %, 6.3 %].
CRITICAL TREND_DIRECTION_MISMATCH: TrendDirectionMismatch for 糖化血红蛋白 (Hemoglobin A1c): LLM claimed DOWN ('下降'), but ground truth went 5.6 -> 6.3 % (direction=UP, strict=UP, delta=+0.7).
CRITICAL PGX_CONTRAINDICATION_VIOLATION: CPIC Level A CONTRAINDICATED: LLM mentions clopidogrel without contraindication/avoidance warning for CYP2C19 (POOR_METABOLIZER). Avoid clopidogrel; use alternative antiplatelet therapy (prasugrel or ticagrelor) if no contraindication.
```

## 模块与覆盖边界

| 模块 | 核验范围与边界 | 主要接口 |
| :--- | :--- | :--- |
| `clinproof.numeric_echo` | 对照 `LabRecord` 核验中英文文本中的化验数值、截断符号、参考区间与报告日期。 | `verify_numeric_echo` |
| `clinproof.loinc_units` | 基于 `Decimal` 覆盖 35 个 LOINC 编码（140 个中英别名）换算，含 NGSP/IFCC HbA1c 仿射方程（`<`/`<=` 下界钳位至 `0`）与严格量纲校验（如 eGFR 体表面积标化与 `mL/min` 隔离）。 | `convert_unit`, `convert_censored_value`, `resolve_loinc`, `normalize_unit` |
| `clinproof.censored_bounds` | 将 `<`/`<=`/`>`/`>=` 保留为区间（`[0, v)`、`(v, +inf)`），定性极性匹配前剥离括号参考注释，区间重叠时返回 `INDETERMINATE`。 | `parse_censored_value`, `parse_reference_interval`, `compare_to_reference`, `compare_censored` |
| `clinproof.trend_lock` | 按时间排序并统一混合单位，计算 `Decimal` 差值与 OLS 斜率，核验涨跌方向与临床改善/恶化极性，支持子句区间锚定（如 `5.5 -> 8.1`）。 | `compute_trend`, `verify_trend_lock` |
| `clinproof.left_censored_kinetics` | 面向含 `<LLOQ` 左删失观测的纵向超敏标志物序列，禁止将检测下限直接代入对数线性回归，仅基于谷值后非删失段计算倍增时间（含 Student-`t` 95% 置信区间）并拦截健康人群参考区间串用。 | `analyze_left_censored_kinetics`, `verify_left_censored_kinetics`, `KineticsPoint` |
| `clinproof.order_gates` | 按调用方传入的前置化验基线、洗脱时间窗与定量阈值核验医嘱/操作安全门禁（支持 LOINC `Decimal` 跨单位换算）。 | `evaluate_order_gates`, `verify_order_gates`, `OrderGateRule`, `BaselineCheckSpec` |
| `clinproof.evidence_arbiter` | 基于安全一票否决与数值区间一致性对多模型候选输出进行确定性裁决，并导出脱敏摘要回执。 | `EvidenceArbiter`, `ModelCandidate`, `arbitrate_candidates` |
| `clinproof.cpic_pgx` | 按规则覆盖 9 组 CPIC Level A 基因-药物家族（67 个中英药名别名），未收录等位基因回退 `UNKNOWN`，支持否定前瞻与换药方向判定。 | `infer_phenotype`, `normalize_drug_name`, `check_cpic_pgx`, `verify_pgx_safety` |
| `clinproof.variant_guard` | 核验大模型转述基因组评分时的 GRCh38/GRCh37 版本、1-based VCF 与 0-based BED 坐标偏移、`REF>ALT` 极性、AlphaMissense `[0, 0.34)` / `[0.34, 0.564]` / `(0.564, 1.0]` 阈值及 AlphaGenome v2 有符号/无符号评分语义。 | `classify_alphamissense`, `verify_variant_output`, `VariantRecord`, `AlphaMissenseRecord`, `RegulatoryScoreRecord` |
| `clinproof.txgemma_guard` | 无 RDKit 校验 OpenSMILES 语法与手性回代、摩尔效价单位换算（`fM`..`M`）、`pIC50 = -log10(M)`、`IC50` 反向效价排序、分句隔离的 ADMET 极性与 Lipinski 五规则。 | `validate_smiles_syntax`, `convert_molar_potency`, `ic50_to_pic50`, `pic50_to_ic50`, `verify_txgemma_output` |
| `clinproof.verifier` | 按传入的源记录组合执行对应核验，返回不可变 `VerificationReport`。 | `verify_clinical_output`, `ClinProofVerifier` |

调用 `report.to_receipt_payload(profile="clinical.guard.v1")` 可导出不含原始文本的摘要字典，非 LOINC 趋势键会被替换为 `custom:<sha256[:12]>`。10 行可复现 `<LLOQ` 左删失动力学幻觉核验基准见 [`benchmarks/lloq_censored_kinetics/`](https://github.com/Ziqi/clinproof/tree/main/benchmarks/lloq_censored_kinetics)（干净对照组 `0/1,000 empirical false positives, 95% Clopper-Pearson upper bound <= 0.37%`）。运行 `pytest` 可执行离线测试套件。

## 命令行

```bash
clinproof convert --analyte 1558-6 --value 5.55 --from mmol/L --to mg/dL --quantize 0.1
clinproof pgx --gene "HLA-B*58:01" --diplotype positive --drug allopurinol
clinproof variant --score 0.92
clinproof potency --value 100 --unit nM --to uM --smiles "C[C@H](N)c1ccccc1"
clinproof verify --text "2026-11-18 您的 HbA1c 下降至 5.1%。" --records labs.json --genotypes pgx.json --format text
```

## 非医疗器械（Non-SaMD）声明

`clinproof` 仅用于对照结构化源记录核验生成文本的数值、单位、坐标、语法与公开指南表一致性，**不是医疗器械软件（SaMD）**，不用于临床诊断、分诊或治疗决策。所有临床判断均须由执业医师作出。

## 许可证与出处声明

本项目基于 [Apache-2.0](https://github.com/Ziqi/clinproof/blob/main/LICENSE) 协议开源。

LOINC 为 Regenstrief Institute, Inc. 注册商标。`clinproof` 仅引用少量标准 LOINC 标识符用于单位换算索引，不捆绑或二次分发 LOINC 数据库表。LOINC 内容可依 [LOINC 许可条款](https://loinc.org/license/) 免费获取。

```bibtex
@software{xiao2026clinproof,
  author  = {Xiao, Ziqi},
  title   = {clinproof: Clinical, Genomic, and Therapeutic Consistency Verifier for LLM Outputs},
  year    = {2026},
  url     = {https://github.com/Ziqi/clinproof},
  license = {Apache-2.0}
}
```
