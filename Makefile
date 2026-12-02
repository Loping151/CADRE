# CADRE 实验入口 — 从仓库根目录运行，固定环境变量以减少跨机浮点/哈希漂移
# 用法: make residual   (或 make discovery / make noise_calib / ...)
# 单独跑: python -m cadre.experiments.residual ctfm 8

# 可复现钉死: 父进程BLAS线程数+hash seed,防跨机浮点累加顺序/dict序差异
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export PYTHONHASHSEED := 0

PY = python -m
ENC ?= ctfm

.PHONY: help discovery residual confirm increment_ci multidim decode patient \
        noise_calib structure_fpr sim_estimand_power agg

help:
	@echo "CADRE 实验入口 (在仓库根目录运行 make <target>):"
	@echo "  discovery          - LLM 自动发现(seed模式): cadre.discovery.run"
	@echo "  residual           - 实验A 增量(NPERM 主结果用2000)"
	@echo "  confirm            - 增量确认实验"
	@echo "  increment_ci       - 增量置信区间"
	@echo "  multidim           - 实验B 多维vs标量"
	@echo "  decode             - 实验H 器官归因"
	@echo "  patient            - 实验F 病人级"
	@echo "  noise_calib        - 纯噪声校准(NSEED=300)"
	@echo "  structure_fpr      - 实验K 剂量反应(NSEED=100)"
	@echo "  sim_estimand_power - 估计量匹配效能模拟"
	@echo "  agg                - 聚合"
	@echo "直接调用: python -m cadre.experiments.<name> <encoder> [args]"

discovery:
	$(PY) cadre.discovery.run $(ENC)

residual:
	NPERM=2000 $(PY) cadre.experiments.residual $(ENC) 8

confirm:
	NPERM=199 $(PY) cadre.experiments.confirm $(ENC) 8

increment_ci:
	NBOOT=500 $(PY) cadre.experiments.increment_ci $(ENC) 8

multidim:
	$(PY) cadre.experiments.multidim $(ENC)

decode:
	NPERM=199 $(PY) cadre.experiments.decode $(ENC) 8

patient:
	NPERM=499 NBOOT=200 $(PY) cadre.experiments.patient $(ENC) 8

noise_calib:
	NSEED=300 NPERM=199 $(PY) cadre.experiments.noise_calib $(ENC)

structure_fpr:
	NSEED=100 NPERM=199 $(PY) cadre.experiments.structure_fpr $(ENC)

sim_estimand_power:
	$(PY) cadre.experiments.sim_estimand_power

agg:
	$(PY) cadre.agg_residual $(ENC) && $(PY) cadre.agg_stability
