# report

## 复现步骤

### 1.cpu测试

![cputest](./ima/cpu.png)

### 2.张量测试

(llaisys-dev) li-berry@DESKTOP-I6GLG02:~/Learning_llm/llaisys-26s$ python test/test_tensor.py
===Test load===
Tensor: shape[ 3 4 5 ] strides[ 20 5 1 ] dtype=6
0 1 2 3 4
5 6 7 8 9
10 11 12 13 14
15 16 17 18 19
20 21 22 23 24
25 26 27 28 29
30 31 32 33 34
35 36 37 38 39
40 41 42 43 44
45 46 47 48 49
50 51 52 53 54
55 56 57 58 59
===Test view===
Tensor: shape[ 6 10 ] strides[ 10 1 ] dtype=6
0 1 2 3 4 5 6 7 8 9
10 11 12 13 14 15 16 17 18 19
20 21 22 23 24 25 26 27 28 29
30 31 32 33 34 35 36 37 38 39
40 41 42 43 44 45 46 47 48 49
50 51 52 53 54 55 56 57 58 59
===Test permute===
Tensor: shape[ 5 3 4 ] strides[ 1 20 5 ] dtype=6
0 5 10 15
20 25 30 35
40 45 50 55
1 6 11 16
21 26 31 36
41 46 51 56
2 7 12 17
22 27 32 37
42 47 52 57
3 8 13 18
23 28 33 38
43 48 53 58
4 9 14 19
24 29 34 39
44 49 54 59
===Test slice===
Tensor: shape[ 3 4 3 ] strides[ 20 5 1 ] dtype=6
1 2 3
6 7 8
11 12 13
16 17 18
21 22 23
26 27 28
31 32 33
36 37 38
41 42 43
46 47 48
51 52 53
56 57 58

Test passed!

### 3.单个算子测试

(llaisys-dev) li-berry@DESKTOP-I6GLG02:~/Learning_llm/llaisys-26s$  python test/ops/add.py
Testing Ops.add on cpu
   shape (2, 3) dtype <f32>
   shape (2, 3) dtype <f16>
   shape (2, 3) dtype <bf16>
   shape (512, 4096) dtype <f32>
   shape (512, 4096) dtype <f16>
   shape (512, 4096) dtype <bf16>
Test passed!

(llaisys-dev) li-berry@DESKTOP-I6GLG02:~/Learning_llm/llaisys-26s$  python test/ops/argmax.py
Testing Ops.argmax on cpu
   shape (4,) dtype <f32>
   shape (4,) dtype <f16>
   shape (4,) dtype <bf16>
   shape (4096,) dtype <f32>
   shape (4096,) dtype <f16>
   shape (4096,) dtype <bf16>
Test passed!

(llaisys-dev) li-berry@DESKTOP-I6GLG02:~/Learning_llm/llaisys-26s$ python test/ops/embedding.py
Testing Ops.embedding on cpu
   idx_shape (1,) embd_shape (2, 3) dtype <f32>
   idx_shape (1,) embd_shape (2, 3) dtype <f16>
   idx_shape (1,) embd_shape (2, 3) dtype <bf16>
   idx_shape (50,) embd_shape (512, 4096) dtype <f32>
   idx_shape (50,) embd_shape (512, 4096) dtype <f16>
   idx_shape (50,) embd_shape (512, 4096) dtype <bf16>
Test passed!

(llaisys-dev) li-berry@DESKTOP-I6GLG02:~/Learning_llm/llaisys-26s$ python test/ops/linear.py
Testing Ops.linear on cpu
   out (2, 3), x (2, 4), w (3, 4), bias True, dtype <f32>
   out (2, 3), x (2, 4), w (3, 4), bias True, dtype <f16>
   out (2, 3), x (2, 4), w (3, 4), bias True, dtype <bf16>
   out (512, 4096), x (512, 4096), w (4096, 4096), bias True, dtype <f32>
   out (512, 4096), x (512, 4096), w (4096, 4096), bias True, dtype <f16>
   out (512, 4096), x (512, 4096), w (4096, 4096), bias True, dtype <bf16>
Test passed!

![rms+rope](./ima/rms+rope.png)
![seattention+swi.png](./ima/seattention+swi.png)

### 其余部分没有时间做展示了，代码应该是全部可以复现的
