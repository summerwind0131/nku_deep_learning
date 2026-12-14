# 实验二报告

正式报告为 [2412526-史峰源-实验2-提交版.pdf](output/pdf/2412526-史峰源-实验2-提交版.pdf)，共 18 页，沿用 Lab01 的 LaTeX 版式和学生信息，首页附 GitHub 仓库链接。包含 14 组实验、9 张矢量图、15 张表格、对照分析、参数量推导、结论与参考文献。

## 编译现有报告

在本目录执行（需要带有 ctex 和 Fandol 字体的 XeLaTeX）：

```powershell
xelatex -interaction=nonstopmode -halt-on-error -jobname="2412526-史峰源-实验2-提交版" -output-directory=output/pdf "2412526-史峰源-实验2.tex"
xelatex -interaction=nonstopmode -halt-on-error -jobname="2412526-史峰源-实验2-提交版" -output-directory=output/pdf "2412526-史峰源-实验2.tex"
```

编译使用本目录中的 `figures/print/*.pdf` 和 `tables/*.tex`；复制源文件时需要一起保留。这些图表已经生成，单独编译报告不需要训练环境或模型权重。

## 从训练记录重新生成图表

在仓库根目录、已有 dl-lab 环境中运行：

```powershell
python -m lab02.plot
python -m lab02.report.prepare_report
```

第一条更新原有 PNG 对比图与 CSV/Markdown 汇总；第二条读取 14 组正式记录，核对每组 60 轮、共同设置、最佳验证轮及对应测试结果，并生成适合打印的 PDF 矢量图和 LaTeX 表格。两条命令均不启动训练。

报告正文直接维护于 `2412526-史峰源-实验2.tex`。如果训练结果有变化，除了重新生成图表，还需同步核对正文中的数值、结论及报告日期，再编译检查。

数据来源为 `../results/<配置>_s42/` 下的 `config.json`、`history.csv` 和 `summary.json`；`lenet_baseline` 为早期试跑，不另计为第 15 组。所有最终结果按验证错误率最低的轮次报告，且均为单种子实验。
