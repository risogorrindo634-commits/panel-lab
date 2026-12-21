# 用原生配方做 RSI 对照

在干净的检出根目录执行。宿主只处理 JSON。受检版本的配置解析器通过独立进程核对算法版本、阶段、默认值和参数范围，预检不打开面板、不训练、不授权。原生搜索只从开发检出中的 `doc/algorithms/recipes/` 读取登记样例和搜索轴。正式服务继续核验原有登记配方。

## 生成矩阵

```bash
python3 -m rsi.native --task churn --recipe doc/algorithms/recipes/next.json \
  --space doc/algorithms/recipes/search/next.json --out tmp/next-grid
python3 -m rsi.native --task churn --recipe doc/algorithms/recipes/baseline.json \
  --space doc/algorithms/recipes/search/baseline.json --out tmp/base-grid
```

每份 grid.json 有代码摘要、基线、搜索轴、原始配方、展开值、逐项变化和有效配置摘要。首值须与基线一致。任一组合不合法、重复或引入额外变化时整组拒绝。NEXT 的 24 组覆盖分词、注意力、历史目标和损失，基线的 16 组覆盖池化、损失、学习率和优化器。更改轴只需改 JSON。任意本地空间可用于预检，执行只从受检版本的登记文件重建。

## 两步演练

```bash
OMP_NUM_THREADS=1 python3 -m rsi.cli drill --route native --steps 2 --base ../next-drill
OMP_NUM_THREADS=1 python3 -m rsi.cli drill --route native-baseline --steps 1 --base ../base-drill
```

每次使用独立的新演练目录。每卡两臂、三个配对种子、两个时间外判定期，均完整重训。第一卡选轴序里首个相邻配置。只有两个判定期都通过时才优先沿候选继续，否则从原对照扩展。已走过的候选不重复提议。缺期、未签名、换谱系、超预算和失败回执都不会触发下一卡。矩阵规模不等于已获授权的训练次数。样例策略最多 12 次训练。

分步执行可在原来的 `plan` 或 `round --dry-run` 命令增加 `--route native`，沿用 `run --approve` 的冻结摘要校验和同一对工作目录、账本目录。实际执行前、判定前、封存时复算搜索与历史引用。账本中每张卡的 manifest.native 记录算法及版本、两个生效摘要、搜索空间摘要和具体变化。训练验收核对预训练用户、时点、实际更新、模型和签名产物，推理和评测沿用原路径。

## 验收记录

开发版本 787db51 的 NEXT 演练完成 12 次训练、24 次预测和 4 次签名判定。第一卡只改变 pretrain.objective，两个判定期都未通过。第二卡回到原基线，只改变 model.tokenizer，同样两期未通过。演练末次状态读取遇到工作区新建的测试文件，触发干净检出检查。用相同提交的独立检出重读 status、stamp，两份草稿复核通过，待结算数为零。没有重新发出查询。该结果只用于核对编排与证据链。

合成视图由合成器直接生成纯数值面板。保留原有开发档、受监督、CPU、合成数据限制。没有把新配方加入真实数据授权、正式查询或晋级范围。
