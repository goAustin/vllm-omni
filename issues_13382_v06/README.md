# V06 · MiniCPM-o 5.5 交替音色的 H200 单条目基线

这份快照记录了 MiniCPM-o 5.5 双工 Stage 2 声码器的单条目 setup 缓存行为。实验沿用 [V05 的等长 A/B 对照](https://github.com/vllm-project/vllm-omni/issues/13454)。模型源码保持原样，尚未实现或测量双条目方案。

## 在 Mac 上核对结果

在仓库根目录运行以下命令，无需安装模型依赖或使用 GPU。

```bash
(cd issues_13382_v06 && shasum -a 256 -c SHA256SUMS)
python3 issues_13382_v06/inspect_results.py
```

## H200 实测

单卡 H200，驱动 580.126.20，PyTorch 2.14.0+cu130，vLLM 0.36.0，[vLLM-Omni 0a3a2196f](https://github.com/vllm-project/vllm-omni/tree/0a3a2196f215ce961b5f937682c762299c847f5f)。同一张卡依次启动三个独立进程，每组从空的声音缓存开始。每组都是 12 轮 AB 交替，参考编码命中 10 次，setup 命中 0 次。

| 原始记录（UTC） | 首次 A / B（ms） | 全 12 轮 p50（ms） | 全 12 轮 p95（ms） | 第 3–12 轮中位数（ms） |
| --- | ---: | ---: | ---: | ---: |
| [16:34:16](results/20270102T163416Z-single/turns.jsonl) | 256.06 / 228.90 | 157.68 | 241.12 | 156.55 |
| [16:35:01](results/20270102T163501Z-single/turns.jsonl) | 254.11 / 228.95 | 155.20 | 240.27 | 154.79 |
| [16:35:34](results/20270102T163534Z-single/turns.jsonl) | 259.68 / 226.95 | 155.63 | 241.68 | 155.18 |

三组的 PyTorch 显存增量相同。淘汰前为 allocated +1,385.42 MiB、reserved +822 MiB，淘汰后为 allocated +1,190.61 MiB、reserved +572 MiB。清理声音后，allocated 下降 194.81 MiB，包含编码及 setup 占用。Flow 图由 6 个增加到 11 个，HiFT 图保持 5 个。三组均确认声音注册表、编码缓存和 setup 已清空。每轮都输出 150,720 个有效采样点，未进行听感评价。

最慢两轮都是首次 A 和 B。12 个数的线性插值 p95 仅由这两轮决定。后续保留完整 p95，另列后 10 轮中位数，直接观察重复开轮的收益。这里测量的是 `_start_turn` 耗时，尚无双条目结果，不能据此宣称加速。

[测试日志](results/code2wav-pytest.txt) 中 26 个既有 CPU 测试通过，两个 pytest 警告涉及 asyncio_mode 和开发版号。没有运行完整服务或全仓 CI。

## 在 H200 上复现

基准脚本和原始记录保持逐字节一致。脚本会检查上游提交和目录名 `V06`，所以请在 Linux GPU 节点从仓库根目录建立临时工作树。此操作复用同一份 Git 历史，不切换当前分支。需要完整的基线提交（见 `base.sha`）、Git、Python 3.12、CUDA 驱动、curl 以及首次安装和下载模型所需的网络。

```bash
scratch=$(mktemp -d)
export V06_RUNTIME="$scratch/runtime"
export V06_PYTHON="$(command -v python3.12)"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$scratch/source" "$(cat issues_13382_v06/base.sha)"
cp -R issues_13382_v06 "$scratch/source/V06"
cd "$scratch/source"
bash V06/run-baseline.sh
python3 V06/inspect_results.py
```

首次运行会下载固定版本的声码器和两份录音。后续可复用同一个 `V06_RUNTIME`。新增测量保存在临时工作树的 `V06/results/` 里，释放节点前请将新生成的目录复制到持久存储。以下单文件测试命令也在临时工作树根目录运行。

### 环境边界

这里使用独立的 Python 3.12 环境和 CUDA 13.0 构建的 PyTorch，并从当前 checkout 直接导入 vllm_omni。开发版会提示缺少构建生成的 _version.py，实际版本以 base.sha 为准。requirements.lock 记录这次 Linux 单卡微基准的实测环境，可在空虚拟环境用 uv 按固定版本、--no-deps 重建。已用本机下载缓存重建并比对版本清单。

这个环境只验证了声码器路径。uv pip check 报告以下四项差异。minicpmo-utils 2.0.7 声明的 Pillow、librosa 版本和当前环境不同，缺少 moviepy，decord 的 wheel 平台标签不匹配。vLLM 0.36.0 要求 Pillow 至少 13，和 minicpmo-utils 固定的 10.4.0 存在冲突。不要在 Mac 或学校的公共环境中覆盖安装这份清单，也不要据此推断视频或完整服务可用。

### 局部验证

在上面的临时环境运行上游已有的 CPU 测试。此命令避开全仓 conftest 及 pytest-xdist 默认参数，只验证该文件。它不包含未来双条目方案需要新增的回归用例。

```bash
HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONPYCACHEPREFIX="$V06_RUNTIME/pycache" \
  "$V06_RUNTIME/env/bin/python" -m pytest --noconftest -o addopts= -p no:cacheprovider \
  -q tests/model_executor/models/minicpmo_5_5/test_code2wav.py
```

## 如何读结果

- `environment.json` 记录设备、驱动、软件版本、源码和模型提交、脚本摘要及实验参数。每个结果目录由独立 Python 进程产生。
- `turns.jsonl` 每行一轮。V05 的等长对照将英文参考音频转为 16 kHz，取前 6 秒，在第一个采样点分别加 0.0001 和 0.0002，构造两个内容键。A、B 源于同一录音，只适合测缓存行为。每轮使用中文样本的前 150 个 codes，依次送入 13、12 和五组 25 个，最后一组 flush。检查 PCM 非空、有限且有非零信号。
- `encode_calls=0` 表示复用了参考编码，`setup_calls=0` 表示没有再调用 Flow 的 setup_cache。计时只包围 `_start_turn`，前后同步 GPU。包含冷启动时的参考编码，排除写 WAV 和后续波形生成。p50 与 p95 都按全部 12 轮做线性插值，包含首次 A 和 B。
- `summary.json` 记录启动、清空声音前、清空声音后的 PyTorch allocated 和 reserved。三次读数前均回收 Python 垃圾、同步 GPU、释放空闲分配器缓存。显存增量相对启动值，单位 MiB。清除所有运行时声音后，已捕获的 CUDA Graph 仍可驻留。显存增量不能全部归到 setup 快照。
- `tts_cache_setup=true`，Flow 10 步，Flow 和 HiFT 均用 FP16，CUDA Graph 开启，按 V05 设置 `tts_warmup_variable_chunks=false`。上游默认部署中该预热项为 true。这里沿用 V05 的等长对照设置，未编辑部署 YAML。参考音频注册表容量 4，setup 快照只有 1 个，二者独立。
