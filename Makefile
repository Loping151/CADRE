# CADRE 实验入口 — 统一从 discovery/ 跑,env 钉死保证可复现
# 用法: cd discovery && make residual   (或 make discovery / make calib / ...)
# 单独跑: cd discovery && python -m cadre.experiments.residual ctfm 8

# 可复现钉死(glm终检): 父进程BLAS线程数+hash seed,防跨机浮点累加顺序/dict序差异
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export PYTHONHASHSEED := 0

PY = python -m
ENC ?= ctfm

.PHONY: help discovery residual confirm increment_ci multidim decode patient \
        valueofrigor synthetic noise_calib structure_fpr agg

help:
	@echo "CADRE 实验入口(cd discovery 后 make <target>):"
	@echo "  discovery     - LLM 自动发现(seed模式): cadre.discovery.run"
	@echo "  residual      - 实验A 增量(NPERM 主结果用2000)"
	@echo "  multidim      - 实验B 多维vs标量"
	@echo "  decode        - 实验H 器官归因"
	@echo "  patient       - 实验F 病人级"
	@echo "  valueofrigor  - 实验I 零分布消融"
	@echo "  synthetic     - 实验J 合成验证"
	@echo "  noise_calib   - 校准(NSEED=300)"
	@echo "  structure_fpr - 实验K 剂量反应(NSEED=100)"
	@echo "  agg           - 聚合"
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

valueofrigor:
	NPERM=199 $(PY) cadre.experiments.valueofrigor $(ENC)

synthetic:
	NPERM=199 $(PY) cadre.experiments.synthetic $(ENC)

noise_calib:
	NSEED=300 NPERM=199 $(PY) cadre.experiments.noise_calib $(ENC)

structure_fpr:
	NSEED=100 NPERM=199 $(PY) cadre.experiments.structure_fpr $(ENC)

agg:
	$(PY) cadre.agg_residual $(ENC); $(PY) cadre.agg_stability
