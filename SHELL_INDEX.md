# .sh 脚本说明(2026-12-01 清理后)

**唯一保留:`quantize_dsv4_final.sh`** —— 五项要求的最终落地:

| 要求 | 落地方式 |
|---|---|
| Hessian 采集子命令带可吸收旋转 | **直接采集带旋转**:collect 加 `--wrap-rotation`,钩子内输入先旋转 x@wrap_rotation(dim),落盘即 RᵀHR(层文件 `__rotation__` 标记);量化侧 `--wrap-rotation` 只管 W@R,H 读入时按标记跳过变换;`rebuild_bf16 --wrap-rotation` 把 Rᵀ 折回 —— 旋转完全吸收进部署权重 |
| out-dim 归一化 | `--row-fp8`(每行=out 维峰对齐 448,FP8 域,重建折回 row_scale) |
| VPTQ 32×32 块 | `--row-tile 32 --col-tile 32`(ct32 统一 tile 几何) |
| 热点专家采集机制默认配置 | 采集用基线机制:全组 hook、无 `--token-floor`、无 topup 轮;样本参数沿用 calibR9 基线 128×4096 |
| 不使用列置换 perm | 量化器无 perm 旗标;`export.py` 硬编码 `enable_perm=False / perm=None` |

> 注:「热点专家采集机制」在仓库中无同名实现,按语义取采集默认路径(基线机制)。
> 若指的是 token-floor/topup 补采,在 collect 子命令加 `--token-floor N` 即可。

用法:`bash quantize_dsv4_final.sh {prepare|collect|quantize|deploy|all|status|stop}`,
阶段状态落盘 `/tmp/dsv4_final_state/*.done`,被 killer 杀后重启从断点续跑。
**量化产物不重建 BF16**:`all` = prepare → collect → quantize → deploy 直通
vllm-ascend。**prepare(S0)**:源 0731 原生发布(FP4/FP8 块量化)→ `regen_bf16.py`
重生成稠密 BF16(仅供 Hessian 采集 / fallback 专家 / rest 张量取材;逐 shard
幂等,单 shard 实测通过)。**deploy(S3)**:`export_vq2a8.py` 直接消费 `.parts`
的 QuantizedWeight → 源 v3(packed_indices/codebooks/out_dim_scale + MXFP4
回退,布局自检内建)→ `repack_vq2a8_non_routed.py --quantize-fp8`(非路由 W8A8,
最终格式)→ `serve_dsv4_vq2a8.sh` 启动(复用 eplb 仓库预编译 gs32 运行时)。
所有路径 2026-12-01 对照本机核实。

## 已删除的历史脚本(2026-12-01 清理)

删除前确认:无运行中管线、crontab 为空、全部文件 git 跟踪。
**历史版本可恢复**:`git checkout <commit> -- <脚本名>`(清理发生在 w2a8 分支工作区)。

- **量化谱系**:`quantize_dsv4_experts.sh`(ROW_TILE=256/group-num)→ `..._tile16{,_rot,_dualnorm,_wrap,_calibR9}.sh` → `..._t32x32_calibR9.sh` → `..._rf32wfb{,_fb4,ct32}.sh`、`..._nores.sh`、`quantize_qwen36_experts.sh`
- **采集类**:`calib_collect.sh`、`calib_collect_par.sh`、`topup_rpmix.sh`(其逻辑已并入 final 的 collect 子命令)
- **全管线编排**:`pipeline_{calibR9,t32x32,t32x32fb,rf16fb,rf32fb,rf32wfb,rowfp8}.sh`、`day_chain_{ct32,fb4}_base.sh`、`night_pipeline_fb4_base.sh`
- **看门狗/评测辅助**:`day_watchdog{,_ct32}.sh`、`night_watchdog.sh`、`watchdog_check.sh`、`reset_and_rerun_fb4.sh`、`batch_eval_extra7.sh`

保留未动:`.github/workflows/scripts/*.sh`(CI 构建)、`analysis/fb4_mse_watchdog.sh`(分析目录)。
