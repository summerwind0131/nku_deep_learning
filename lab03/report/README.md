# 实验三报告

正式报告为 [2412526-史峰源-实验3-提交版.pdf](output/pdf/2412526-史峰源-实验3-提交版.pdf)，共 19 页，沿用 Lab01 与 Lab02 的 LaTeX 版式、字体和学生信息，首页附 GitHub 仓库链接。包含 29 组实验（18 组必做 + 11 组附加，合计 1,130 轮记录）、11 张矢量图、16 张表格、优化器推导、按目标精度比较的训练耗时、最佳轮与末轮对照、结论与参考文献。

## 编译现有报告

在本目录执行（需要带有 ctex 和 Fandol 字体的 XeLaTeX）：

```powershell
xelatex -interaction=nonstopmode -halt-on-error -jobname="2412526-史峰源-实验3-提交版" -output-directory=output/pdf "2412526-史峰源-实验3.tex"
xelatex -interaction=nonstopmode -halt-on-error -jobname="2412526-史峰源-实验3-提交版" -output-directory=output/pdf "2412526-史峰源-实验3.tex"
```

编译使用本目录中的 `figures/print/*.pdf` 和 `tables/*.tex`；复制源文件时需要一起保留。这些图表已经生成，单独编译报告不需要训练环境或模型权重。

## 从训练记录重新生成图表

在仓库根目录、已有 dl-lab 环境中运行：

```powershell
python -m lab03.plot
python -m lab03.report.prepare_report
```

第一条更新 PNG 对比图与 CSV/Markdown 汇总。第二条读取 29 组记录，核对各组轮数（批量为 1 时为 10 轮，其余 28 组为 40 轮）、共同设置、最佳验证轮和对应测试结果，生成 11 张矢量图及 9 份 LaTeX 表格数据。两条命令均不启动训练。

报告正文直接维护于 `2412526-史峰源-实验3.tex`。如果训练结果有变化，除了重新生成图表，还需同步核对正文中的数值、结论、报告日期，以及直接写在正文中的达标耗时表、AdamW 累计缩放系数表和末轮差值表，再编译检查。

数据来源为 `../results/<配置>_s42/` 下的 `config.json`、`history.csv` 和 `summary.json`。所有最终结果按验证错误率最低的最早轮次报告，且均为单种子实验。
