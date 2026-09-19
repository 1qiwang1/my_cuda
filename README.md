# my_cuda

CUDA 算子实现集合。每个算子一个自包含的 `.cu` 文件（kernel + host 启动函数 + 自测
`main`），由 Makefile 统一编译到 `build/` 目录。

## 目录结构

```
my_cuda/
├── Makefile      # 统一编译入口，自动扫描 src/*.cu
├── src/          # 算子源码，一个算子一个 .cu
│   └── Matrix_Multiplication.cu
└── build/        # 编译产物（make 生成）
```

## 环境要求

- NVIDIA GPU 及驱动
- CUDA Toolkit（`nvcc`）。Makefile 默认使用 `/usr/local/cuda/bin/nvcc`
- WSL2 环境注意：GPU 驱动由 Windows 宿主机提供，Linux 侧只需装 CUDA Toolkit，
  驱动版本无法在 Linux 内升级；Toolkit 版本不能超过驱动支持的 CUDA 版本
  （`nvidia-smi` 右上角可见）

## 编译与运行

```bash
make                          # 编译 src/ 下所有 .cu 到 build/
make clean                    # 删除 build/
./build/Matrix_Multiplication # 运行某个算子的自测
```

常用覆盖项：

```bash
make CUDA_HOME=/usr/local/cuda-13.2  # 指定 CUDA 安装路径
make NVCC=/path/to/nvcc              # 直接指定编译器
make NVCCFLAGS="-O3 -lineinfo"       # 自定义编译选项
```

## 新增算子

1. 新建 `src/<算子名>.cu`，无需修改 Makefile（自动扫描 `src/*.cu`，
   编译产物为 `build/<算子名>`）
2. 文件需自包含，遵循现有算子的约定：
   - `__global__` kernel 实现算子逻辑
   - `extern "C" void solve(...)`：host 端启动函数，入参为 device 指针
   - `main()`：随机生成输入，调用 `solve`，与 CPU 参考结果对比并打印
     PASS/FAIL；全部通过时返回 0，否则返回 1
3. `make && ./build/<算子名>` 验证

## 注意

- 每个 `.cu` 都带 `main`，只用于单独编译自测；不要将多个算子文件链接到同一个
  程序（会重复定义 `main`）
- 自测应包含维度不是 tile/block 尺寸整数倍的用例，以覆盖边界处理逻辑
