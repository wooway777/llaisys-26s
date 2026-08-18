### 一、 核心概念与硬件机制解析

在优化 `linear` 算子之前，我们先搞懂 4 个最核心的 GPU 硬件与 CUDA 编程概念：

#### 1. GPU 硬件执行基本单位：Warp（线程束）
* **概念**：在 NVIDIA GPU 中，每 **32 个连续的线程** 组成一个 **Warp**（例如 `threadIdx.x` 为 0~31 的线程属于 Warp 0，32~63 属于 Warp 1）。
* **SIMT 机制**：一个 Warp 内的 32 个线程在硬件层面是**严格同步（Lockstep）执行同一条指令**的。

#### 2. 显存访问的生死线：Memory Coalescing（显存合并访问）
* **GPU 显存机制**：GPU 全局显存（Global Memory）非常慢（需数百个时钟周期）。显存控制器**不会 1 字节 1 字节地去读**，而是以 **128 字节（32个 float 或 64个 bf16/fp16）为单位的缓存行（Cache Line）** 进行块读取。
* **非合并访问（旧代码极慢的原因）**：
  如果 Warp 内 32 个线程在同一时刻去读 32 个**相隔很远**的内存地址（如 `weight[0*K]`, `weight[1*K]`, `weight[2*K]...`），显存控制器被迫发起 **32 次独立的 128 字节显存请求**（其中 97% 的数据被浪费了），显存带宽利用率不足 **3%**。
* **合并访问（本优化的核心）**：
  如果 Warp 内 32 个线程在同一时刻，**线程 $i$ 正好去读地址 $A + i$**（如 `weight[row, 0]`, `weight[row, 1]`, ..., `weight[row, 31]`），这 32 个连续地址刚好凑满一个 128 字节传输块！**硬件只发 1 次显存请求，就满足了 32 个线程的数据需求，带宽利用率达到 100%！**

#### 3. 寄存器高速交换函数：`__shfl_down_sync`（Warp 内洗牌/规约）
* **传统求和问题**：以前让多线程求和，必须写到 Shared Memory 再加 `__syncthreads()` 同步，或者用原子加 `atomicAdd`，极其缓慢。
* **`__shfl_down_sync(mask, val, delta)` 原理**：
  这是 NVIDIA 硬件提供的**寄存器级别洗牌指令**（只需 1 个时钟周期）。
  它允许 Warp 内部的线程直接读取**距离自己右边 `delta` 位置的那个线程**的寄存器变量 `val`！
  * **`mask`**：写 `0xffffffff`，表示 Warp 内 32 个线程全都参与。
  * **`val`**：当前线程寄存器里存的值。
  * **`delta`**：偏移量。例如 `delta=16` 时，线程 0 会拿到线程 16 的 `val`；线程 1 会拿到线程 17 的 `val`。

#### 4. Warp 树状规约（Tree Reduction）过程
利用 `delta` 从 16 递减到 1（16 -> 8 -> 4 -> 2 -> 1），只需 5 步即可完成 32 个线程的并行求和：
1. **`delta=16`**：前 16 个线程（0~15）把后 16 个线程（16~31）的值加到自己身上。
2. **`delta=8`**：前 8 个线程（0~7）把（8~15）的值加到自己身上。
3. **`delta=4`**：前 4 个线程（0~3）把（4~7）的值加到自己身上。
4. **`delta=2`**：前 2 个线程（0~1）把（2~3）的值加到自己身上。
5. **`delta=1`**：线程 0 把线程 1 的值加过来。
* **结果**：**线程 0 的寄存器里就拿到了全部 32 个线程的总和！**

---

### 二、 线性层算子的计算映射逻辑

线性层公式：
$$ Y_{[M, N]} = X_{[M, K]} \times W_{[N, K]}^T + \text{Bias}_{[N]} $$

在 LLM 单 Token 生成阶段（Decode 阶段），$M = 1$：
- $X$ 是 $1 \times K$ 的向量（例如 $K=1536$）。
- $W$ 是 $N \times K$ 的二维矩阵（例如 $N=1536, K=1536$）。
- 输出 $Y$ 的第 $oc$ 个元素，本质上是 **$X$ 的 1536 个数与 $W$ 第 $oc$ 行的 1536 个数的点积**。

#### 工作分配方案：
* **1 个 Warp（32 个线程）分配去负责计算 1 个输出元素 $Y[oc]$**。
* **线程 0~31 在 $K$ 维度上跨步为 32 循环推进**：
  - 线程 0 读 $K_0, K_{32}, K_{64}\dots$
  - 线程 1 读 $K_1, K_{33}, K_{65}\dots$
  - ...
  - 线程 31 读 $K_{31}, K_{63}, K_{95}\dots$
* **效果**：同一时刻，32 个线程读取的是连续地址 $K_{0..31}$，**完美的 100% 显存合并访问**！



```cuda
#include "linear_nvidia.hpp"

#include "../../../utils.hpp"
#include "../../nvidia_common.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace llaisys::ops::nvidia {

/**
 * @brief Warp 级的树状累加规约函数（Warp Reduction via Register Shuffle）
 * 
 * @param val 当前线程在寄存器中持有的局部累加和
 * @return float 线程 0 返回 Warp 内 32 个线程的总和，其他线程返回值无意义
 * 
 * 原理：
 * 利用 CUDA 硬件级别的 __shfl_down_sync 指令，在 32 个线程（1 个 Warp）之间直接交换寄存器数据，
 * 无需经过 Shared Memory 或 Global Memory，仅需 5 个硬件周期即可完成 32 个数的求和。
 */
__device__ __forceinline__ float warp_reduce_sum(float val) {
    // mask 0xffffffff 表示 Warp 内所有 32 个线程全参与规约
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        // 每个线程从 (当前线程 ID + offset) 的线程获取 val 值并相加
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

/**
 * @brief 内存合并访问优化的线性层/矩阵乘法 Kernel
 * 
 * 【映射架构】：
 * - 1 个 Warp (32 个线程) 协作计算输出矩阵 Y 中的 1 个点 Y[row, oc]。
 * - 线程 blockDim.x 设为 256，即 1 个 Block 包含 8 个 Warp，可并行计算 8 个输出点。
 * 
 * 【显存合并访问 (Memory Coalescing)】：
 * - 线程 lane_id (0~31) 负责点积在 K 维度的并行读取。
 * - 线程 0 读取 W[oc, 0], 线程 1 读取 W[oc, 1] ... 线程 31 读取 W[oc, 31]。
 * - 这 32 个内存地址在物理显存中完全连续，触发 GPU 128-Byte 合并读取，显存带宽利用率达到 100%。
 */
template <typename T>
__global__ void linear_coalesced_kernel(T *out, const T *in, const T *weight, const T *bias,
                                       size_t rows, size_t in_features, size_t out_features) {
    // 1. 获取线程在当前 Warp 内的编号 (0 ~ 31) 和 Warp 在当前 Block 内的编号 (0 ~ 7)
    const int lane_id = threadIdx.x % 32;
    const int warp_id = threadIdx.x / 32;
    const int warps_per_block = blockDim.x / 32;

    // 2. 总计算任务数：输出点总数 M * N
    const size_t total_outputs = rows * out_features;

    // 3. 计算当前 Warp 在全局中的逻辑编号 (Global Warp ID)
    const size_t global_warp_id = blockIdx.x * warps_per_block + warp_id;
    const size_t total_warps = gridDim.x * warps_per_block;

    // 4. 网格跨步循环 (Grid-Stride Loop)，每个 Warp 处理 1 个输出点 out_idx
    for (size_t out_idx = global_warp_id; out_idx < total_outputs; out_idx += total_warps) {
        // 计算当前输出点对应的输入行号 (row) 和输出通道号 (oc)
        const size_t row = out_idx / out_features;
        const size_t oc = out_idx % out_features;

        // 定位输入向量和权重矩阵行的起始指针
        const T *in_row = in + row * in_features;
        const T *weight_row = weight + oc * in_features;

        // 5. 跨步 32 进行点积累加（合并访存核心）
        float local_sum = 0.0f;
        for (size_t k = lane_id; k < in_features; k += 32) {
            // lane_id = 0~31 访问连续物理内存，产生极高的 L2 Cache 命中率和合并带宽
            local_sum += to_float(in_row[k]) * to_float(weight_row[k]);
        }

        // 6. Warp 内树状规约，将 32 个线程的 local_sum 汇总
        float aggregate_sum = warp_reduce_sum(local_sum);

        // 7. 规约结果写回：仅由 Warp 的主线程 (lane_id == 0) 负责写回全局显存
        if (lane_id == 0) {
            if (bias != nullptr) {
                aggregate_sum += to_float(bias[oc]);
            }
            out[out_idx] = from_float<T>(aggregate_sum);
        }
    }
}

void linear(std::byte *out,
            const std::byte *in,
            const std::byte *weight,
            const std::byte *bias,
            llaisysDataType_t dtype,
            size_t rows,
            size_t in_features,
            size_t out_features) {
    
    // 线程配置：
    // - 每个 Block 配置 256 个线程 = 8 个 Warp
    // - 任务分配：每个 Warp 处理 1 个输出点
    const size_t threads_per_block = 256;
    const size_t warps_per_block = threads_per_block / 32;
    const size_t total_outputs = rows * out_features;

    // 计算所需的 Block 数量
    size_t blocks = (total_outputs + warps_per_block - 1) / warps_per_block;
    if (blocks > 65535) blocks = 65535; // 防止超过 CUDA 1D Grid 维度限制

    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        linear_coalesced_kernel<<<dim3(blocks), dim3(threads_per_block)>>>(
            reinterpret_cast<float *>(out),
            reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight),
            reinterpret_cast<const float *>(bias),
            rows, in_features, out_features);
        break;
    case LLAISYS_DTYPE_F16:
        linear_coalesced_kernel<<<dim3(blocks), dim3(threads_per_block)>>>(
            reinterpret_cast<llaisys::fp16_t *>(out),
            reinterpret_cast<const llaisys::fp16_t *>(in),
            reinterpret_cast<const llaisys::fp16_t *>(weight),
            reinterpret_cast<const llaisys::fp16_t *>(bias),
            rows, in_features, out_features);
        break;
    case LLAISYS_DTYPE_BF16:
        linear_coalesced_kernel<<<dim3(blocks), dim3(threads_per_block)>>>(
            reinterpret_cast<llaisys::bf16_t *>(out),
            reinterpret_cast<const llaisys::bf16_t *>(in),
            reinterpret_cast<const llaisys::bf16_t *>(weight),
            reinterpret_cast<const llaisys::bf16_t *>(bias),
            rows, in_features, out_features);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::nvidia
```


[1/8] [========================100%] nsys-report-e63d.nsys-rep
Failed to create '/data/llaisys/llaisys_profile.sqlite': File exists.
Use `--force-overwrite true` to overwrite existing files.
[2/8] [========================100%] nsys-report-f7dd.sqlite
[3/8] Executing 'nvtx_sum' stats report

 Time (%)  Total Time (ns)  Instances  Avg (ns)  Med (ns)  Min (ns)  Max (ns)  StdDev (ns)   Style                    Range                 
 --------  ---------------  ---------  --------  --------  --------  --------  -----------  -------  ---------------------------------------
     91.3          1007261         64   15738.5   13937.0      9595     77120      10245.7  PushPop  CCCL:cub::DeviceScan::InclusiveSumByKey
      8.7            96581          1   96581.0   96581.0     96581     96581          0.0  PushPop  CCCL:cub::DeviceScan::InclusiveScan    

[4/8] Executing 'osrt_sum' stats report

 Time (%)  Total Time (ns)  Num Calls    Avg (ns)      Med (ns)     Min (ns)    Max (ns)   StdDev (ns)           Name         
 --------  ---------------  ---------  ------------  ------------  ----------  ----------  -----------  ----------------------
     46.4      21268985082        223    95376614.7   100136552.0        1663   239166675   23576875.9  poll                  
     23.2      10641076172       3455     3079906.3       24729.0        1021   500095486   38871523.3  pthread_cond_timedwait
     21.6       9890375205          1  9890375205.0  9890375205.0  9890375205  9890375205          0.0  sem_clockwait         
      3.8       1759054640        302     5824684.2     2510321.0       20061   165780919   11228499.1  pthread_rwlock_wrlock 
      1.5        691097273        231     2991763.1      764614.0       12189    87864908    7381129.2  sem_wait              
      1.2        538447933      10159       53002.1        9054.0        1252   218634169    3054705.9  munmap                
      0.7        342547359        811      422376.5        7742.0        1001   146251330    6073567.6  pthread_mutex_lock    
      0.5        208211825       1906      109240.2       35370.0        1042    21156060     583842.1  ioctl                 
      0.4        203950908       6694       30467.7        3610.5        1001    28073532     598580.6  read                  
      0.2         76728729      18408        4168.2        4176.0        1172       65312       1559.3  stat64                
      0.1         64241686         14     4588691.9        7447.0        2684    64149632   17142818.2  pipe2                 
      0.1         48676474      18716        2600.8        2584.0        1132       88268        819.5  lstat64               
      0.1         32663180       6055        5394.4        5088.0        2203      130023       2130.1  open64                
      0.1         25130196      11671        2153.2        2103.0        1032       18589        328.9  fstat64               
      0.0         22822386        385       59278.9       60124.0       18438       79174       5501.9  sleep                 
      0.0         17073877      10134        1684.8        1222.0        1001     1697090      17359.5  mmap64                
      0.0          6688627       2794        2393.9        1933.0        1001      121139       3018.9  pthread_cond_signal   
      0.0          2869572         37       77556.0        1032.0        1001     2828637     464838.2  pread                 
      0.0          2859024         34       84088.9       76559.5       35866      205662      39624.1  pthread_create        
      0.0           774762         11       70432.9       34213.0       15424      414187     115252.0  sem_timedwait         
      0.0           756208        107        7067.4        3585.0        1903       45041       8176.2  fopen                 
      0.0           413696         12       34474.7       23587.0        1182       85874      34688.2  fgets                 
      0.0           413199        111        3722.5        1382.0        1102      106216      10642.0  mmap                  
      0.0           354653          4       88663.3        9359.5        2584      333350     163164.5  pthread_cond_wait     
      0.0           310905         25       12436.2        4327.0        1152       57370      14825.4  futex                 
      0.0           203575         93        2189.0        1432.0        1062       12339       1986.7  fclose                
      0.0           189978         25        7599.1        5990.0        1082       23416       5997.0  write                 
      0.0           167312         32        5228.5        4457.0        1843       13481       2931.1  fread                 
      0.0           149123         16        9320.2        6890.5        2844       41004       9199.8  open                  
      0.0           105354          5       21070.8       19791.0       17017       30097       5211.4  waitpid               
      0.0            71354          7       10193.4       11338.0        1012       18539       6768.5  close_range           
      0.0            63640          5       12728.0        5339.0        3164       33052      13049.6  fwrite                
      0.0            47172          6        7862.0        3885.5        3075       16726       6752.2  fopen64               
      0.0            46914         22        2132.5        1708.0        1042        7291       1459.0  fcntl                 
      0.0            30869          2       15434.5       15434.5       10347       20522       7194.8  socket                
      0.0            26661          2       13330.5       13330.5        1212       25449      17138.1  pthread_rwlock_rdlock 
      0.0            22374          5        4474.8        3425.0        2173       10146       3221.6  statx                 
      0.0            21143          4        5285.8        3830.5        2214       11268       4125.8  pthread_cond_broadcast
      0.0            17017          1       17017.0       17017.0       17017       17017          0.0  connect               
      0.0            16686          7        2383.7        2383.0        1793        3155        481.5  sigaction             
      0.0            11507          5        2301.4        2193.0        1893        2815        345.0  dup2                  
      0.0            10828          3        3609.3        3125.0        1723        5980       2169.4  stat                  
      0.0             7442          1        7442.0        7442.0        7442        7442          0.0  lstat                 
      0.0             6630          3        2210.0        1352.0        1222        4056       1600.0  fflush                
      0.0             3556          2        1778.0        1778.0        1493        2063        403.1  fstat                 
      0.0             3256          2        1628.0        1628.0        1613        1643         21.2  fcntl64               
      0.0             2894          1        2894.0        2894.0        2894        2894          0.0  bind                  
      0.0             2243          1        2243.0        2243.0        2243        2243          0.0  mprotect              
      0.0             2153          1        2153.0        2153.0        2153        2153          0.0  pthread_mutex_trylock 
      0.0             1933          1        1933.0        1933.0        1933        1933          0.0  listen                
      0.0             1452          1        1452.0        1452.0        1452        1452          0.0  getc                  

[5/8] Executing 'cuda_api_sum' stats report

 Time (%)  Total Time (ns)  Num Calls   Avg (ns)     Med (ns)    Min (ns)   Max (ns)   StdDev (ns)                   Name                  
 --------  ---------------  ---------  -----------  -----------  ---------  ---------  -----------  ---------------------------------------
     64.5       6528722889       4019    1624464.5       3655.0       3055  299638554   17678833.8  cudaMemcpy                             
     21.0       2129687619        644    3306968.4     148682.0       3165  165778585    8664004.4  cudaMemcpyAsync                        
      5.0        505787778      51732       9777.1       3115.0       2333  142838239     696230.6  cudaLaunchKernel                       
      4.0        401905639        446     901133.7      87301.5       1582  166273188    8088496.5  cudaMalloc                             
      3.9        391941590         38   10314252.4    8687512.0      82860   66396030   11796203.7  cuLibraryLoadData                      
      1.2        119877992          1  119877992.0  119877992.0  119877992  119877992          0.0  cudaMemGetInfo                         
      0.3         29888567        413      72369.4      82599.0       1523    1237672     118140.3  cudaFree                               
      0.1          7743140        952       8133.6       3295.0       2665    4451813     144175.5  cudaLaunchKernelExC_v11060             
      0.0          3100035      38164         81.2         71.0         50        681         30.4  cuKernelGetName                        
      0.0          2349994        412       5703.9       4341.5       1172      26341       3842.6  cudaStreamSynchronize                  
      0.0          1367075          1    1367075.0    1367075.0    1367075    1367075          0.0  cudaHostAlloc                          
      0.0          1049692        196       5355.6        170.0        120    1007823      71972.2  cuKernelGetFunction                    
      0.0           768672        196       3921.8       3656.0       2895      26011       1870.6  cuLaunchKernel                         
      0.0           600899        188       3196.3       2283.0        240       9825       2342.4  cudaMemsetAsync                        
      0.0           539888        409       1320.0       1061.0        240      13481       1341.7  cudaStreamIsCapturing_v10000           
      0.0           382217          1     382217.0     382217.0     382217     382217          0.0  cudaStreamCreate                       
      0.0           288168       1299        221.8        160.0         60       9825        311.6  cuGetProcAddress_v2                    
      0.0           253628         32       7925.9       7026.0       6460      26902       3583.3  cuLaunchKernelEx                       
      0.0           223581         82       2726.6       1352.0        321      13411       3202.5  cuLibraryGetKernel                     
      0.0           145597          1     145597.0     145597.0     145597     145597          0.0  cudaFreeHost                           
      0.0           136313          2      68156.5      68156.5      45721      90592      31728.6  cuModuleLoadData                       
      0.0            33519         64        523.7        430.5        160       1292        371.6  cudaStreamGetCaptureInfo_v3_v12030     
      0.0            31519          1      31519.0      31519.0      31519      31519          0.0  cudaStreamDestroy                      
      0.0            14762          5       2952.4       1452.0       1042       7121       2638.3  cuInit                                 
      0.0            10757          1      10757.0      10757.0      10757      10757          0.0  cudaMallocHost                         
      0.0             6208         18        344.9        211.0        190       2194        467.1  cudaEventCreateWithFlags               
      0.0             2173          4        543.3        155.0         70       1793        836.4  cuModuleGetLoadingMode                 
      0.0             1050          3        350.0        300.0        250        500        132.3  cudaGetDriverEntryPointByVersion_v12050
      0.0              550          2        275.0        275.0        220        330         77.8  cudaGetDeviceProperties_v2_v12000      

[6/8] Executing 'cuda_gpu_kern_sum' stats report

 Time (%)  Total Time (ns)  Instances  Avg (ns)   Med (ns)   Min (ns)  Max (ns)  StdDev (ns)                                                  Name                                                
 --------  ---------------  ---------  ---------  ---------  --------  --------  -----------  ----------------------------------------------------------------------------------------------------
     93.4       5802041127        896  6475492.3  6513413.5   2607964  11234160    2323868.7  void llaisys::ops::nvidia::self_attention_kernel<llaisys::CustomBFloat16>(T1 *, const T1 *, const T…
      2.8        173230745       1824    94973.0    93855.0     93055    124864       4896.5  void llaisys::ops::nvidia::rms_norm_kernel<llaisys::CustomBFloat16>(T1 *, const T1 *, const T1 *, u…
      1.6        100733836       6304    15979.4     6368.0      5568   2473628      37698.0  void llaisys::ops::nvidia::linear_coalesced_kernel<llaisys::CustomBFloat16>(T1 *, const T1 *, const…
      0.8         52378499       3504    14948.2    18816.0      4896    294015      27552.7  std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __n…
      0.3         19817714        868    22831.5    22944.0     14144     24287        595.2  std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, float, float, floa…
      0.1          5628242         32   175882.6   174927.5    173408    204800       5339.2  void llaisys::ops::nvidia::argmax_kernel<llaisys::CustomBFloat16>(long *, T1 *, const T1 *, unsigne…
      0.1          4798809       3641     1318.0     1408.0       992      2624        271.6  void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::n…
      0.1          4723380        868     5441.7     5440.0      5375      5536         28.9  void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)128, (int)128, (int)64, (int)4, (…
      0.1          4628023       1736     2665.9     2624.0      2496      3040        101.7  std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __n…
      0.1          3613242       1888     1913.8     1920.0      1056      2272        108.4  void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIterator…
      0.1          3317563       3528      940.4      928.0       864      1024         24.5  void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<c10::BFloat16>, …
      0.0          2946845       1824     1615.6     1600.0      1567      2560        105.7  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MeanOps<fl…
      0.0          2755003       2663     1034.5      992.0       928      1536         75.2  void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<c10::BFloat16, c10…
      0.0          2738555       1848     1481.9     1584.0      1152      1792        267.9  void at::native::<unnamed>::CatArrayBatchedCopy<at::native::<unnamed>::OpaqueType<(unsigned int)2>,…
      0.0          2425116       1792     1353.3     1312.0      1280      1728         80.7  void llaisys::ops::nvidia::rope_kernel<llaisys::CustomBFloat16>(T1 *, const T1 *, const long *, flo…
      0.0          2374655        196    12115.6     9952.0      2592     21792       7283.6  void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>(T1::Par…
      0.0          2193502       1792     1224.1     1504.0       800      1792        354.0  void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::n…
      0.0          1972828       1824     1081.6     1088.0      1024      1248         27.8  void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::n…
      0.0          1713279       1824      939.3      928.0       896       992         18.0  void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctorOnSelf_add<float>, st…
      0.0          1705788       1824      935.2      928.0       864      1152         20.4  void at::native::vectorized_elementwise_kernel<(int)4, at::native::rsqrt_kernel_cuda(at::TensorIter…
      0.0          1695389       1888      898.0      896.0       800       992         22.7  void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::Te…
      0.0          1638172       1824      898.1      896.0       863      1056         18.0  void at::native::vectorized_elementwise_kernel<(int)4, void at::native::<unnamed>::pow_tensor_scala…
      0.0          1604415       1736      924.2      928.0       832      1312         51.2  void at::native::<unnamed>::CatArrayBatchedCopy_vectorized<at::native::<unnamed>::OpaqueType<(unsig…
      0.0          1483135         32    46348.0    46240.0     45920     49376        583.8  void at::native::<unnamed>::cunn_SoftMaxForward<(int)4, float, float, float, at::native::<unnamed>:…
      0.0          1436763       1792      801.8      800.0       767       960         23.2  void llaisys::ops::nvidia::add_kernel<llaisys::CustomBFloat16>(T1 *, const T1 *, const T1 *, unsign…
      0.0          1242911        896     1387.2     1376.0      1248      1440         29.5  void at::native::vectorized_elementwise_kernel<(int)4, at::native::<unnamed>::silu_kernel(at::Tenso…
      0.0          1007519        868     1160.7     1152.0      1120      1216         17.9  void cublasLt::splitKreduce_kernel<(int)32, (int)16, int, float, __nv_bfloat16, float, __nv_bfloat1…
      0.0           773726        896      863.5      864.0       800      1184         56.3  void llaisys::ops::nvidia::swiglu_kernel<llaisys::CustomBFloat16>(T1 *, const T1 *, const T1 *, uns…
      0.0           387167        128     3024.7     3008.0      2912      3200         58.3  at::native::mbtopk::computeDigitCumSum(short *, unsigned int *, unsigned int)                       
      0.0           232128        128     1813.5     1792.0      1696      1984         81.8  void at::native::mbtopk::computeBlockwiseWithinKCounts<unsigned int, float>(T1 *, short *, unsigned…
      0.0           197280        128     1541.3     1536.0      1504      1696         36.8  void at::native::mbtopk::computeBlockDigitCounts<float, unsigned int, unsigned int, (int)1>(at::cud…
      0.0           180447         28     6444.5     5920.0      5888      8032        861.2  void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)128, (int)128, (int)64, (int)4, (…
      0.0           149566         32     4673.9     4640.0      4608      5280        115.2  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::ArgMaxOps<…
      0.0           147520         64     2305.0     2304.0      2272      2432         27.3  void at_cuda_detail::cub::detail::scan_by_key::DeviceScanByKeyKernel<at_cuda_detail::cub::detail::s…
      0.0           121248         32     3789.0     3744.0      3680      4768        181.9  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::MinMaxOps<…
      0.0           112192         32     3506.0     3504.0      3424      3712         47.4  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::func_wrapp…
      0.0            98976         64     1546.5     1536.0      1472      1856         52.3  void at::native::_assert_async_cuda_kernel<bool>(const T1 *, at::native::Msg)                       
      0.0            95967         96      999.7      976.0       864      1568        119.2  void at::native::<unnamed>::CatArrayBatchedCopy_alignedK_contig<at::native::<unnamed>::OpaqueType<(…
      0.0            94752         56     1692.0     1680.0      1504      1888        166.9  void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::n…
      0.0            84928         32     2654.0     2768.0      2336      2976        185.2  void at::native::mbtopk::gatherTopK<float, unsigned int, (int)1>(at::cuda::detail::TensorInfo<const…
      0.0            73184         99      739.2      736.0       704       800         18.6  void at::native::vectorized_elementwise_kernel<(int)4, at::native::FillFunctor<bool>, std::array<ch…
      0.0            72032         56     1286.3     1280.0      1184      1472         47.4  void cublasLt::splitKreduce_kernel<(int)32, (int)16, int, __nv_bfloat16, __nv_bfloat16, float, __nv…
      0.0            65054         32     2032.9     2016.0      1983      2112         32.6  void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::n…
      0.0            64256         66      973.6      960.0       928      1120         24.5  void at::native::vectorized_elementwise_kernel<(int)4, at::native::bitwise_not_kernel_cuda(at::Tens…
      0.0            61664         65      948.7      960.0       896      1152         32.2  void at::native::vectorized_elementwise_kernel<(int)4, at::native::AUnaryFunctor<long, long, bool, …
      0.0            61408         64      959.5      960.0       928       992         20.2  void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<bool, bool, bool, …
      0.0            60863         64      951.0      960.0       928       992         19.3  void at::native::vectorized_elementwise_kernel<(int)4, void at::native::compare_scalar_kernel<float…
      0.0            60288         32     1884.0     1888.0      1824      2272         73.0  void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, floa…
      0.0            59328         64      927.0      928.0       896      1120         35.1  void at::native::vectorized_elementwise_kernel<(int)2, at::native::BinaryFunctor<long, long, long, …
      0.0            57504         32     1797.0     1792.0      1760      1824         16.5  void at::native::<unnamed>::distribution_elementwise_grid_stride_kernel<float, (int)4, void at::nat…
      0.0            54304         64      848.5      832.0       800       896         22.8  void at::native::vectorized_elementwise_kernel<(int)4, at::native::AUnaryFunctor<float, float, floa…
      0.0            49983         32     1562.0     1392.0      1152      5984        821.4  void at::native::<unnamed>::indexSelectSmallIndex<c10::BFloat16, long, unsigned int, (int)2, (int)2…
      0.0            48480         32     1515.0     1504.0      1472      1728         45.0  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<long, at::native::func_wrappe…
      0.0            45824         49      935.2      928.0       896      1280         60.0  void at::native::vectorized_elementwise_kernel<(int)2, at::native::CUDAFunctor_add<long>, std::arra…
      0.0            45792         32     1431.0     1440.0      1408      1568         29.6  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<long, at::native::func_wrappe…
      0.0            44607         64      697.0      704.0       671       736         16.6  void at_cuda_detail::cub::detail::scan_by_key::DeviceScanByKeyInitKernel<at_cuda_detail::cub::Reduc…
      0.0            44576         32     1393.0     1344.0      1280      1824        124.6  void llaisys::ops::nvidia::embedding_kernel<llaisys::CustomBFloat16>(T1 *, const long *, const T1 *…
      0.0            41216         32     1288.0     1280.0      1248      1344         21.5  void at::native::vectorized_elementwise_kernel<(int)4, at::native::sin_kernel_cuda(at::TensorIterat…
      0.0            40832         32     1276.0     1280.0      1248      1376         29.0  void at::native::vectorized_elementwise_kernel<(int)4, at::native::cos_kernel_cuda(at::TensorIterat…
      0.0            38656         28     1380.6     1376.0      1344      1440         18.9  void cublasLt::splitKreduce_kernel<(int)32, (int)16, int, __nv_bfloat16, __nv_bfloat16, float, __nv…
      0.0            37152         32     1161.0     1152.0      1120      1184         16.7  void at::native::mbtopk::computeBlockwiseKthCounts<unsigned int>(T1 *, short *, unsigned int, unsig…
      0.0            36896         32     1153.0     1152.0      1120      1184         17.2  void at::native::unrolled_elementwise_kernel<at::native::BinaryFunctor<long, long, long, at::native…
      0.0            34688         33     1051.2     1056.0       960      1120         38.5  void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIterator…
      0.0            32096         32     1003.0     1024.0       928      1056         31.1  void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIterator…
      0.0            31808         33      963.9      960.0       928       992         17.4  void at::native::vectorized_elementwise_kernel<(int)2, at::native::CUDAFunctorOnSelf_add<long>, std…
      0.0            31776         32      993.0      992.0       960      1152         34.0  void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<bool, bool, bool, …
      0.0            31008         32      969.0      960.0       928       992         20.3  void at::native::vectorized_elementwise_kernel<(int)2, at::native::CUDAFunctorOnOther_add<long>, st…
      0.0            30848         32      964.0      960.0       928       992         19.5  void at::native::vectorized_elementwise_kernel<(int)4, at::native::<unnamed>::masked_fill_kernel(at…
      0.0            30208         32      944.0      928.0       928       992         18.2  void at::native::vectorized_elementwise_kernel<(int)4, at::native::AUnaryFunctor<float, float, bool…
      0.0            29120         31      939.4      928.0       896       960         19.5  void at::native::<unnamed>::CatArrayBatchedCopy_vectorized<at::native::<unnamed>::OpaqueType<(unsig…
      0.0            25376         32      793.0      768.0       736      1056         63.3  _bmm_outer_product_kernel                                                                           
      0.0            25312         34      744.5      736.0       704       768         18.2  void at::native::vectorized_elementwise_kernel<(int)2, at::native::FillFunctor<long>, std::array<ch…
      0.0            22272         32      696.0      704.0       672       736         19.9  void <unnamed>::elementwise_kernel_with_index<int, at::native::arange_cuda_out(const c10::Scalar &,…
      0.0            22176         32      693.0      704.0       672       800         25.2  void at::native::mbtopk::fill<unsigned int, unsigned int>(T1 *, T1, T2)                             
      0.0            13984         16      874.0      864.0       832       896         22.5  void at::native::unrolled_elementwise_kernel<at::native::CUDAFunctor_add<long>, std::array<char *, …
      0.0            13856         16      866.0      864.0       832      1056         52.9  void at::native::unrolled_elementwise_kernel<at::native::BinaryFunctor<long, long, bool, at::native…
      0.0             9760         10      976.0      960.0       928      1088         43.3  void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<long, long, bool, …
      0.0             7424          8      928.0      928.0       896       960         17.1  void at::native::vectorized_elementwise_kernel<(int)2, at::native::BinaryFunctor<long, long, bool, …
      0.0             3296          2     1648.0     1648.0      1344      1952        429.9  void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<bool, at::native::func_wrappe…
      0.0             2688          2     1344.0     1344.0      1248      1440        135.8  void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl<at::native::…
      0.0             1920          2      960.0      960.0       960       960          0.0  void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::n…
      0.0             1440          1     1440.0     1440.0      1440      1440          0.0  void at::native::<unnamed>::CatArrayBatchedCopy<at::native::<unnamed>::OpaqueType<(unsigned int)4>,…
      0.0             1408          1     1408.0     1408.0      1408      1408          0.0  void at::native::vectorized_elementwise_kernel<(int)2, at::native::<unnamed>::masked_fill_kernel(at…
      0.0             1408          1     1408.0     1408.0      1408      1408          0.0  void at_cuda_detail::cub::detail::scan::DeviceScanKernel<at_cuda_detail::cub::detail::scan::policy_…
      0.0             1184          1     1184.0     1184.0      1184      1184          0.0  void at::native::vectorized_elementwise_kernel<(int)4, void at::native::compare_scalar_kernel<long>…
      0.0             1120          1     1120.0     1120.0      1120      1120          0.0  void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<bool, bool, bool, …
      0.0              704          1      704.0      704.0       704       704          0.0  void at_cuda_detail::cub::detail::scan::DeviceScanInitKernel<at_cuda_detail::cub::ScanTileState<lon…

[7/8] Executing 'cuda_gpu_mem_time_sum' stats report

 Time (%)  Total Time (ns)  Count  Avg (ns)   Med (ns)  Min (ns)  Max (ns)  StdDev (ns)            Operation           
 --------  ---------------  -----  ---------  --------  --------  --------  -----------  ------------------------------
     99.8       1273311942    747  1704567.5   14752.0       224  88022025    6326961.7  [CUDA memcpy Host-to-Device]  
      0.2          3033336   3816      794.9     800.0       736      1120         33.7  [CUDA memcpy Device-to-Device]
      0.0            66464    160      415.4     336.0       224       736        169.8  [CUDA memset]                 
      0.0            43840    100      438.4     352.0       320      1184        154.1  [CUDA memcpy Device-to-Host]  

[8/8] Executing 'cuda_gpu_mem_size_sum' stats report

 Total (MB)  Count  Avg (MB)  Med (MB)  Min (MB)  Max (MB)  StdDev (MB)            Operation           
 ----------  -----  --------  --------  --------  --------  -----------  ------------------------------
   7108.353    747     9.516     0.786     0.000   466.747       35.376  [CUDA memcpy Host-to-Device]  
     27.477   3816     0.007     0.001     0.000     0.608        0.055  [CUDA memcpy Device-to-Device]
      0.052    160     0.000     0.000     0.000     0.001        0.000  [CUDA memset]                 
      0.001    100     0.000     0.000     0.000     0.000        0.000  [CUDA memcpy Device-to-Host]  
