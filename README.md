# TileLang Debugger MUSA

适用于摩尔线程 MTT S5000（MP31）的 TileLang 源码插桩、异常分析与离线报告工具。核心版本为 0.2.0。包内提供源码、观察点配置、两组可在 MUSA 上运行的示例及独立回归测试。

## 放入项目

建议将完整目录放在 tools/TileLang_Debugger_MUSA 下，保留 src、examples、tests、pyproject.toml、隐藏文件和校验清单。以下命令均从本目录执行。工具与 TileSight 可分别运行。

## 运行条件

- 采集需要 Linux、可用的 S5000 设备、匹配的驱动、MUSA SDK 和 PyTorch MUSA。验证环境采用 Python 3.12、MUSA SDK 5.2 和 TileLang-MUSA 0.1.12+musa.5。使用厂商适配环境提供的 tilelang、torch 和 torch_musa。
- 附带的标量和矩阵乘法示例不需要额外的算子库。调试其他算子时，由运行环境提供该算子自身依赖的库。布局绘图按需使用 Matplotlib，回归测试使用 pytest。
- 本目录未打包编译器、驱动、第三方库、容器镜像或 GPU 采集结果。使用新进程运行可信的算子及参考脚本。

## 校验源码和入口

```bash
python verify_source.py
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export TLDBG_BACKEND=musa
python -c "import tilelang_debugger as d; print(d.__file__)"
python -m tilelang_debugger --help
```

模块路径应位于当前目录的 src/tilelang_debugger 下。保持 PYTHONPATH 设置，使采集子进程加载相同的源码。执行测试时请为输出使用新的可写目录。

## 运行标量示例

```bash
demo="$PWD/examples/musa"
out="$(mktemp -d)"
python -m tilelang_debugger run "$demo/scalar.py" --backend musa --monitor "$demo/scalar.json" --output "$out/capture"
python -m tilelang_debugger analyze "$out/capture" --reference "$demo/reference.py" --output "$out/analysis"
python -m tilelang_debugger report "$out/capture" --analysis "$out/analysis" --output "$out/report"
echo "$out/report/report.html"
```

示例对两组输入分别加 7。观察点选在线程 3，预期两次结果为 10 和 110。参考脚本在 CPU 上计算预期值。

## 运行矩阵乘法示例

```bash
demo="$PWD/examples/musa"
out="$(mktemp -d)"
python -m tilelang_debugger run "$demo/mp31_gemm.py" --backend musa --monitor "$demo/mp31_gemm.json" --output "$out/capture"
python -m tilelang_debugger analyze "$out/capture" --reference "$demo/mp31_gemm_reference.py" --output "$out/analysis"
python -m tilelang_debugger report "$out/capture" --analysis "$out/analysis" --output "$out/report"
echo "$out/report/report.html"
```

该示例使用 64 × 128 的输入和转置乘法，核对写回前的累加器以及 64 × 64 的输出。观察点依赖源码行号，修改算子时应同时检查配置文件。

## 如何查阅结果

1. 检查 capture/run.json 中的采集状态、观察点覆盖、输入一致性和输出逐位一致性。采集成功只说明记录过程满足条件。
2. 通过 analysis/analysis.json 核查参考比较结果。对有意注入的故障，还需确认偏差位置与预期一致。数值不匹配时命令可能返回 2，应根据运行记录区分预设故障与运行错误。
3. 打开 report/report.html，或使用 report/report.json 查询源码、启动序号、访问坐标和中间值。记录保存在 capture/records.jsonl，访问观察另有 accesses.jsonl。编译文件保存在普通版及插桩版的 compiles 子目录。
4. 需要分析访问行为时通过 python -m tilelang_debugger analyze --help 查阅访问参考参数。定位输出位置可查看 python -m tilelang_debugger locate --help。

## 测试与维护

```bash
python tests/run_tests.py
```

回归脚本按文件隔离运行，部分测试需要已配置的 TileLang-MUSA 环境。源码清单覆盖核心代码、协议配置、前端报告资源、示例、项目元数据和测试。首次校验失败时先核查缺失或变更的文件。维护者审阅变更后可运行 python verify_source.py --refresh 更新清单，再复测并一并提交。文件摘要用于校验内容一致性。

## 致谢

感谢以下社区、团队对本项目的支持：

- [tile-ai 社区](https://github.com/tile-ai/) 提供指导和支持。
- 摩尔线程团队为开源项目提供技术支持。
