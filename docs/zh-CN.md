# MemRoute 中文指南

**核心问题是 Agent 什么时候该回忆，应该取多少条，哪些旧信息已经失效。**

[离线交互报告](../results/report.html) · [本机演示](http://127.0.0.1:8765/) · [路由训练](router.md) · [模型实验](llm.md) · [公开数据实验](benchmarks.md)

[English README](../README.md) · [下载项目 ZIP](https://github.com/HZHANG086/MemRoute/archive/refs/heads/main.zip)

## 从一个反例开始

打开本机演示，选择 **Owner withdrawn**。用户曾指定 Dana 为负责人，后来撤回。BM25 找到原始指派，仍然回答 Dana。修正后的路由器会先合并版本，读取器回答 UNKNOWN 并引用 e007。这里要同时检查有没有拿到撤回记录、答案是否正确、引用是否可核实。

在 **Late correction** 中，抵达时间和生效时间不同，后到的旧记录不能替代有效的新记录。**Temporary visit** 演示出差地点与常住地可以同时成立。界面运行本地规则读取器，支持文档里的英文句式。Qwen 模型实验使用同一批已保存的检索上下文，结果在报告的 **Models & judge** 页。

## 面板操作

- [演示页](playground.png)的实线连接答案与引用。勾选 **Show uncited inputs** 后，虚线显示读取器看过但没有引用的记录。手机上点击编号即可定位。点击问题直接改写，按回车重新比较。用 **Edit history** 修改历史对话或添加当前消息。
- [报告总览](overview.png)中的每个方格对应一道合成测试题。点击红格会直接打开该题。点 **Inspect 8 failures** 可以用完整历史逐一核对原版路由器漏掉的证据。点击表头排序，点击方法名称切换上方的分布图。
- 导航栏里的 **Playground** 使用修正版树，后面的报告页展示已保存的实验。临时编辑不会写入实验数据，离开演示页时也不会保存。

## 怎样复现

首次使用时准备 Python 3.12 和 curl。若已经配置过环境，激活虚拟环境并执行最后一条命令即可。

~~~sh
git clone https://github.com/HZHANG086/MemRoute.git
cd MemRoute
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m tools.fetch_models
python -m memroute.demo
~~~

浏览器访问本机 8765 端口。若演示已启动，直接打开上面的本机链接。离线报告可以双击打开，不需要启动服务。下载的 ZIP 不包含虚拟环境、原始语料和模型权重，在其他设备上按 [README](../README.md) 配置即可。

| 用途 | 命令 |
|---|---|
| 训练、测试、消融和压力测试 | sh scripts/reproduce.sh |
| 只跑词法版 | python -m memroute run --mode lexical --tokenizer regex_proxy |
| 编译 V1 的 C++17 检索内核 | python -m membench.native build |
| 运行自动化测试 | python -m unittest discover -v |
| 根据保存的结果重建报告 | python -m memroute report |
| 用另一套 MLX 环境重跑两个 Qwen3 模型 | sh scripts/local_models.sh |

## 三项关键实验

**第一，成功率提高后，检查模型学到了什么。** 原始树根据训练集中“信息缺失时该项目恰好只有三条记录”的规律跳过检索。在不动答案和证据的前提下，删除最多两条同项目的无关信息，通过数从 104/110 降为 40/110。去掉记忆数量相关特征、用相同训练奖励重训后，通过数从 104/110 变为 108/110。修正版是事后诊断，未覆盖原始结果。

**第二，区分检索质量、模型生成和评审可靠性。** 在 36 道配对题中，原路由器搭配 Qwen3‑4B 严格通过 31 题，另外 5 题里有 2 题缺失必要证据、3 题在证据齐全时答错。修正版给模型的输入逐条等同于固定自适应策略，所以沿用其 28/36 的实测结果。原路由器多出的三题全来自未记录事实场景。两个模型还对同一批 24 对规则答案交换位置判分。4B 的 48 次输出都附带解释，严格解析全部失败。事后只读取首行，24 对里有 15 对交换顺序后结论稳定，13 对与程序参考一致。[技术报告](technical-note.md)列出了完整分母与失败样例。

**第三，比较检索成本和召回损失。** LoCoMo 公开样本用十折按对话留一验证，另训的轻量路由树平均返回 3.73 条记录，召回率 36.08%。固定混合检索 Top-5 返回 5 条，召回率 37.75%，按设定的资源代价计算效用更高。只报告节省的条数会掩盖召回损失。

## 结果的适用范围

- 180 道合成测试按 12 个场景均分。规则读取器覆盖生成语法。模型部分只选取每个场景前三题，两个模型均使用本地 4-bit 量化版本。
- LoCoMo 和 LongMemEval-S 各 60 题，测的是检索证据。LongMemEval-S 的神经方法使用 BM25 前 20 条候选。MemoryAgentBench 和 MSC 只进行了真实样本接入与候选检查。
- NLI 辅助实验有 36 对自建语句。临时出差与常住地同时成立的三个例子都被误判成矛盾，因此模型只提供复核建议。
- 评审的 κ 使用程序参考偏好。项目支持生成人工盲评表和导入人工标签，目前没有真人一致性结果。[GitHub 仓库](https://github.com/HZHANG086/MemRoute)提供源码和离线报告，可编辑的演示在本机运行。
