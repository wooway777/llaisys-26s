# LLAISYS 澶╂暟鏅鸿姱 CoreX 澶嶇幇鎿嶄綔鎸囧崡

> 鐩爣锛氬ぉ鏁?150 绯诲垪銆?2 GB 鍗曞崱瀹瑰櫒锛涜繙绔敤鎴?`root`銆? 
> 椤圭洰娌跨敤 `nvidia` 琛ㄧず CUDA-compatible 鍚庣锛屾墍浠?CoreX 娴嬭瘯浠嶄紶 `--device nvidia`銆?
## 1. 寮€濮嬪墠娉ㄦ剰

- 褰撳墠浣滀笟鏀瑰姩灏氭湭鎺ㄩ€侊紝鐩存帴鍏嬮殕杩滅 `main` 鍙兘鎷夸笉鍒板畬鎴愮増浠ｇ爜銆傜幇鍦ㄤ紭鍏堜笂浼犳湰鍦?WSL 宸ヤ綔鏍戯紱鎺ㄩ€佸垎鏀悗鎵嶈兘鐩存帴 clone 瀵瑰簲鍒嗘敮銆?- 涓嶈鍦ㄨ繙绔缃?`127.0.0.1:10808` 浠ｇ悊锛屽畠鎸囧悜杩滅鏈嶅姟鍣ㄨ嚜韬€?- CoreX 闀滃儚鏈繀鏈夊吋瀹?PyTorch銆傛湰鎸囧崡鍏堢敤 NumPy 鐙珛鍙傝€冩祴璇曢獙璇?GPU锛涘彧鏈夊巶鍟?PyTorch 鍙瘑鍒澶囨椂锛屾墠杩愯渚濊禆 PyTorch 鐨勫畼鏂瑰鐓с€?- 鏍囨槑鈥滄湰鍦?WSL鈥濈殑鍛戒护鍦ㄤ綘鐢佃剳鐨?WSL 鎵ц锛屽叾浣欓兘鍦?VS Code 鐨勮繙绔?SSH 缁堢鎵ц銆?
## 2. 杩滅鍑嗗

```bash
mkdir -p /data/llaisys-workspace/corex-test-logs
cd /data/llaisys-workspace
date
uname -a
cat /etc/os-release
uname -m
df -h
free -h
```

## 3. 涓婁紶姝ｇ‘鐨勪綔涓氫唬鐮?
### 3.1 褰撳墠鏈帹閫侊細浠庢湰鍦?WSL 涓婁紶

鍦ㄦ湰鍦?WSL 鎵ц锛?
```bash
cd /home/llaisys-build

tar \
  --exclude='llaisys-26s/.git' \
  --exclude='llaisys-26s/build' \
  --exclude='llaisys-26s/.xmake' \
  --exclude='llaisys-26s/.venv' \
  --exclude='llaisys-26s/.venv-cu124' \
  --exclude='llaisys-26s/python/llaisys/libllaisys/*.so' \
  -czf /tmp/llaisys-26s-corex.tar.gz \
  llaisys-26s

scp /tmp/llaisys-26s-corex.tar.gz \
  root@<澶╂暟鏈嶅姟鍣ㄥ叕缃慖P>:/data/llaisys-workspace/
```

鍦ㄨ繙绔墽琛岋細

```bash
cd /data/llaisys-workspace
tar -xzf llaisys-26s-corex.tar.gz
cd /data/llaisys-workspace/llaisys-26s

test -f xmake/nvidia.lua
test -f test/test_cuda_numpy.py
test -f test/test_gpu_infer_smoke.py
test -f src/device/nvidia/corex_cudadevrt_stub.cpp
grep -n 'ivcore' xmake/nvidia.lua
```

### 3.2 浠ｇ爜鎺ㄩ€佸悗锛氬厠闅嗘寚瀹氬垎鏀?
```bash
cd /data/llaisys-workspace
git clone --branch <浣滀笟鍒嗘敮鍚? \
  https://github.com/wjia8591-dou/llaisys-26s.git
cd llaisys-26s
git rev-parse --short HEAD
```

## 4. 鎺㈡祴 CoreX 鐜

```bash
cd /data/llaisys-workspace/llaisys-26s

lsmod | grep bi_driver || true
ls -ld /usr/local/corex
test -x /usr/local/corex/bin/clang++ && echo 'CoreX clang++: FOUND'
test -x /usr/local/corex/bin/ixsmi && echo 'ixsmi: FOUND'

# `-l` 浼氭寔缁埛鏂帮紱鐢?timeout 鑷姩缁撴潫锛岄伩鍏嶉樆濉炲悗缁懡浠ゃ€?timeout 6 /usr/local/corex/bin/ixsmi -l || test $? -eq 124
/usr/local/corex/bin/clang++ --version

find /usr/local/corex -maxdepth 2 \
  \( -name 'libcudart.so*' -o -name 'libcublas.so*' -o -name 'libcuda.so*' \) \
  -print
```

蹇呴』婊¤冻锛?
- `/usr/local/corex/bin/clang++` 瀛樺湪锛岄」鐩嵁姝ら€夋嫨 CoreX 鍒嗘敮銆?- `ixsmi -l` 鑷冲皯鍒楀嚭涓€寮犲崱銆?- 鍙互鎵惧埌 `libcudart` 涓?`libcublas`銆?
璁剧疆鐜鍙橀噺锛?
```bash
export CUDA_PATH=/usr/local/corex
export COREX_PATH=/usr/local/corex
export PATH=/usr/local/corex/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/corex/lib:$LD_LIBRARY_PATH

command -v clang++
command -v ixsmi
timeout 6 ixsmi -l || test $? -eq 124
```

澶╂暟鍏紑绀轰緥涔熶娇鐢?`/usr/local/corex/bin/ixsmi` 鏌ヨ璁惧銆傚鏋滆澶囦笉鍙锛屽簲鍏堝洖鍒板钩鍙扮‘璁ゅ鍣ㄥ凡缁戝畾 GPU銆?
## 5. 鍩虹渚濊禆涓?Xmake

鍏堟鏌ワ細

```bash
git --version
cmake --version
python3 --version
python3 -m pip --version
xmake --version || /root/.local/bin/xmake --version
```

缂哄皯鏅€氫緷璧栦笖鍏佽 APT 鏃讹細

```bash
apt-get update
apt-get install -y \
  git curl ca-certificates build-essential cmake \
  python3 python3-pip python3-venv
```

涓嶈瀹夎 NVIDIA CUDA Toolkit锛屽簲浣跨敤闀滃儚鑷甫 CoreX銆?
閫夋嫨 Xmake锛?
```bash
if command -v xmake >/dev/null 2>&1; then
  XMAKE_BIN="$(command -v xmake)"
elif test -x /root/.local/bin/xmake; then
  XMAKE_BIN=/root/.local/bin/xmake
else
  echo '鏈壘鍒?Xmake锛岃鎸夎绋?README 瀹夎'
  exit 1
fi

"$XMAKE_BIN" --version
```

宸叉湁閫傞厤璁板綍浣跨敤 CoreX 4.4銆乆make 2.8.7锛涙湇鍔″櫒鐗堟湰涓嶅悓鏃讹紝搴斿湪鎶ュ憡涓褰曞疄闄呯増鏈€?
## 6. Python 鐙珛楠岃瘉鐜

```bash
cd /data/llaisys-workspace/llaisys-26s

python3 -m venv .venv-corex
. .venv-corex/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy ml_dtypes safetensors
python -m pip install --no-deps -e ./python

python -c "import llaisys; print(llaisys.__file__)"
python -c "import numpy, ml_dtypes, safetensors; print('dependencies: OK')"
```

PyPI 缃戠粶涓嶉€氬彲浣跨敤闀滃儚锛?
```bash
python -m pip install \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  numpy ml_dtypes safetensors
```

涓嶈鐢ㄦ櫘閫?NVIDIA/CPU PyTorch 鍐掑厖 CoreX 鍘傚晢 PyTorch銆?
## 7. CoreX clean build

Xmake 2.8.7 涓?clean 涓?configure 蹇呴』鍒嗗紑銆傚綋鍓嶆槸 root 鐢ㄦ埛锛屽姞鍏?`--root`锛?
```bash
cd /data/llaisys-workspace/llaisys-26s
. .venv-corex/bin/activate

export CUDA_PATH=/usr/local/corex
export COREX_PATH=/usr/local/corex
export PATH=/usr/local/corex/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/corex/lib:$LD_LIBRARY_PATH
set -o pipefail

"$XMAKE_BIN" clean --root -a -y \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/01-clean.log

"$XMAKE_BIN" f --root -y --nv-gpu=y -m release \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/02-configure.log

"$XMAKE_BIN" --root -r -y \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/03-build.log

"$XMAKE_BIN" install --root -y \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/04-install.log

ldd -r python/llaisys/libllaisys/libllaisys.so \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/05-ldd.log
```

楠屾敹鏉′欢锛?
- 鎵€鏈夊懡浠ら€€鍑虹爜涓?0銆?- 鏃ュ織鍑虹幇 `/usr/local/corex/bin/clang++`銆乣ivcore` 鎴?CoreX 鍙傛暟銆?- `ldd -r` 娌℃湁 `undefined symbol` 鎴?`not found`銆?- 宸茬敓鎴?`python/llaisys/libllaisys/libllaisys.so`銆?
妫€鏌ユ棩蹇楋細

```bash
grep -Ei 'corex|clang\+\+|ivcore' \
  /data/llaisys-workspace/corex-test-logs/02-configure.log \
  /data/llaisys-workspace/corex-test-logs/03-build.log

grep -Ei 'undefined symbol|not found|error:' \
  /data/llaisys-workspace/corex-test-logs/03-build.log \
  /data/llaisys-workspace/corex-test-logs/05-ldd.log || true
```

## 8. 浣滀笟 #1锛歍ensor

```bash
python test/test_tensor.py \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/06-assignment1-tensor.log
```

棰勬湡 load銆乿iew銆乸ermute銆乻lice 鍏ㄩ儴閫氳繃銆?
## 9. 浣滀笟 #2/#4锛歊untime 涓?8 涓?CoreX 绠楀瓙

Runtime锛?
```bash
python test/test_runtime.py --device nvidia \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/07-corex-runtime.log
```

棰勬湡鎵惧埌 1 涓?CUDA-compatible 璁惧锛屽悓姝?寮傛 H2D銆丏2D銆丏2H 鍜岄潪娉曡澶囩紪鍙锋鏌ラ€氳繃銆傚崟鍗″疄渚嬭烦杩囧 GPU 鐢ㄤ緥鏄甯哥殑銆?
瀹屾暣 NumPy 鐙珛鍙傝€冮獙璇侊細

```bash
python test/test_cuda_numpy.py \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/08-corex-numpy-full.log
```

棰勬湡缁撳熬锛?
```text
eight_ops_and_boundaries_f32: PASS
eight_ops_and_boundaries_f16: PASS
eight_ops_and_boundaries_bf16: PASS
long_attention_32769_f32: PASS
long_attention_32769_f16: PASS
long_attention_32769_bf16: PASS
linear_f16_cancellation_7008: PASS
add_grid_stride_16776961: PASS
CUDA_NUMPY_VALIDATION: PASS
```

濡傝瀹瑰櫒鍐呭瓨闄愬埗缁堟锛屽彲鍏堣瘖鏂細

```bash
python test/test_cuda_numpy.py --quick \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/08-corex-numpy-quick.log
```

`--quick` 涓嶈兘鏇夸唬瀹屾暣杈圭晫娴嬭瘯锛屾姤鍛婂繀椤绘敞鏄庤烦杩囬」銆?
## 10. 鍙€夛細鍘傚晢 PyTorch 瀹樻柟绠楀瓙娴嬭瘯

鍏堟娴嬶細

```bash
python - <<'PY'
try:
    import torch
    print("torch:", torch.__version__)
    print("cuda-compatible available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0))
except Exception as exc:
    print("NO_COMPATIBLE_TORCH:", repr(exc))
PY
```

浠呭綋缁撴灉涓?`True` 鏃惰繍琛岋細

```bash
for op_name in add argmax embedding linear rms_norm rope self_attention swiglu
do
  python "test/ops/$op_name.py" --device nvidia || exit 1
done 2>&1 | tee /data/llaisys-workspace/corex-test-logs/09-official-ops.log
```

鏃犲吋瀹?PyTorch 鏃惰褰曚负 `NOT RUN`锛屼互绗?9 鑺?NumPy 娴嬭瘯楠岃瘉 LLAISYS CoreX kernels銆?
## 11. 涓婁紶妯″瀷骞堕獙璇?Qwen2

妯″瀷绾?3.5 GB銆傚湪鏈湴 WSL 鎵ц锛?
```bash
rsync -ah --partial --info=progress2 \
  /home/llaisys-build/DeepSeek-R1-Distill-Qwen-1.5B/ \
  root@<澶╂暟鏈嶅姟鍣ㄥ叕缃慖P>:/data/models/DeepSeek-R1-Distill-Qwen-1.5B/
```

杩滅妫€鏌ワ細

```bash
find /data/models/DeepSeek-R1-Distill-Qwen-1.5B \
  -maxdepth 1 -type f -printf '%f %s bytes\n' | sort

test -f /data/models/DeepSeek-R1-Distill-Qwen-1.5B/config.json
test -f /data/models/DeepSeek-R1-Distill-Qwen-1.5B/model.safetensors
test -f /data/models/DeepSeek-R1-Distill-Qwen-1.5B/tokenizer.json
```

鏃犻渶 PyTorch 鐨勪袱姝ヨ椽蹇?smoke锛?
```bash
python test/test_gpu_infer_smoke.py \
  --model /data/models/DeepSeek-R1-Distill-Qwen-1.5B \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/10-corex-qwen2-smoke.log
```

棰勬湡鍔犺浇 339 涓潈閲嶏紝鐢熸垚 token `[91786, 0]`锛岀粨灏撅細

```text
NVIDIA_QWEN2_SMOKE: PASS
```

鍙湁鍘傚晢 PyTorch 鍜?Transformers 鍙敤鏃舵墠鎵ц瀹樻柟瀵圭収锛?
```bash
python test/test_infer.py \
  --model /data/models/DeepSeek-R1-Distill-Qwen-1.5B \
  --device nvidia \
  --test \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/11-corex-qwen2-official.log
```

鍙湁鏄庣‘鏄剧ず `Test passed!` 鎵嶈兘鍐欌€滃畼鏂?test_infer.py 鍦?CoreX 閫氳繃鈥濓紱鍚﹀垯鍙褰?smoke 鐨勫疄闄呯粨鏋溿€?
## 12. 璐ㄩ噺妫€鏌ヤ笌鏃ュ織褰掓。

```bash
git diff --check \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/12-diff-check.log

python -m compileall -q python test \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/13-compileall.log

/usr/local/corex/bin/ixsmi -l \
  2>&1 | tee /data/llaisys-workspace/corex-test-logs/14-ixsmi-final.log

tar -C /data/llaisys-workspace \
  -czf /data/llaisys-workspace/llaisys-corex-test-logs.tar.gz \
  corex-test-logs
```

鍦ㄦ湰鍦?WSL 涓嬭浇锛?
```bash
scp root@<澶╂暟鏈嶅姟鍣ㄥ叕缃慖P>:/data/llaisys-workspace/llaisys-corex-test-logs.tar.gz \
  /home/llaisys-build/
```

## 13. 缁撴灉鍥炲～妯℃澘

鎶婂疄娴嬬粨鏋滆拷鍔犲埌 `ASSIGNMENT_CI_REPORT.md`锛?
```markdown
### 澶╂暟鏅鸿姱 CoreX 瀹炴満缁撴灉

- 娴嬭瘯鏃堕棿锛?- 瀹炰緥瑙勬牸锛氬ぉ鏁?150锛?2 GB锛屽崟鍗?- 鎿嶄綔绯荤粺锛?- CoreX/椹卞姩鐗堟湰锛?- Xmake/Python 鐗堟湰锛?- 妯″瀷 SHA-256锛?- clean build锛歅ASS / FAIL
- install + ldd -r锛歅ASS / FAIL
- Tensor锛歅ASS / FAIL
- Runtime锛歅ASS / FAIL
- 8 绠楀瓙 FP32/FP16/BF16锛歅ASS / FAIL
- 闀垮簭鍒椾笌澶х綉鏍艰竟鐣岋細PASS / FAIL
- Qwen2 smoke锛歅ASS / FAIL
- 瀹樻柟 test_infer.py锛歅ASS / FAIL / NOT RUN
- 鏈繍琛岄」鐩強鍘熷洜锛?- 鏃ュ織锛歭laisys-corex-test-logs.tar.gz
```

浠呮瀯寤烘垚鍔熸椂搴斿啓 `BUILD PASS / RUNTIME NOT RUN`锛屼笉鑳界缁熷啓鈥淐oreX 宸查€氳繃鈥濄€?
## 14. 甯歌鏁呴殰

### `ixsmi` 涓嶅瓨鍦ㄦ垨鏃犺澶?
```bash
ls -l /usr/local/corex/bin/ixsmi
lsmod | grep bi_driver
ls -l /dev | grep -Ei 'iluvatar|bi|itr' || true
```

閫氬父琛ㄧず闀滃儚涓嶅惈 CoreX 鎴栧鍣ㄦ湭鎸傝浇 GPU銆?
### 鏋勫缓閿欒璧板埌 NVIDIA nvcc

```bash
test -x /usr/local/corex/bin/clang++
head -n 8 xmake/nvidia.lua
```

褰撳墠浠ｇ爜浠呮寜鍥哄畾璺緞鍒ゆ柇 CoreX銆?
### 鍏变韩搴撴壘涓嶅埌

```bash
export LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/corex/lib:$LD_LIBRARY_PATH
ldd python/llaisys/libllaisys/libllaisys.so | grep 'not found'
```

鎶婄湡瀹炲簱鐩綍琛ュ叆 `LD_LIBRARY_PATH`銆?
### Xmake 鎷掔粷 root

鎵€鏈?Xmake 鍛戒护淇濈暀 `--root`锛屼笉瑕佽鍛戒护鍋滃湪浜や簰纭銆?
### `libcudadevrt` 缂哄け

CoreX 4.4 鍙兘娌℃湁 NVIDIA 鐨勭嫭绔?`libcudadevrt`銆傜‘璁ゅ綋鍓嶆簮鐮佸寘鍚細

```bash
test -f src/device/nvidia/corex_cudadevrt_stub.cpp
```

### `Torch not compiled with CUDA enabled`

杩欐槸 PyTorch 鍙傝€冪闂锛屼笉绛変簬 LLAISYS kernel 澶辫触銆傝繍琛岋細

```bash
python test/test_cuda_numpy.py
python test/test_gpu_infer_smoke.py \
  --model /data/models/DeepSeek-R1-Distill-Qwen-1.5B
```

骞跺湪鎶ュ憡娉ㄦ槑瀹樻柟 PyTorch 瀵圭収鏈繍琛屻€?
## 15. 鏈€鐭墽琛屾竻鍗?
鐜涓庢簮鐮佸凡鍑嗗濂芥椂锛?
```bash
cd /data/llaisys-workspace/llaisys-26s
. .venv-corex/bin/activate
export CUDA_PATH=/usr/local/corex
export COREX_PATH=/usr/local/corex
export PATH=/usr/local/corex/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/corex/lib:$LD_LIBRARY_PATH

timeout 6 ixsmi -l || test $? -eq 124
"$XMAKE_BIN" clean --root -a -y
"$XMAKE_BIN" f --root -y --nv-gpu=y -m release
"$XMAKE_BIN" --root -r -y
"$XMAKE_BIN" install --root -y
ldd -r python/llaisys/libllaisys/libllaisys.so

python test/test_tensor.py
python test/test_runtime.py --device nvidia
python test/test_cuda_numpy.py
python test/test_gpu_infer_smoke.py \
  --model /data/models/DeepSeek-R1-Distill-Qwen-1.5B

git diff --check
python -m compileall -q python test
```

