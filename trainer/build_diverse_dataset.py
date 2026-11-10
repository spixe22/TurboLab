#!/usr/bin/env python3
"""
Generates a large, multi-domain dataset with strict Train and Validation split
for recurrent transformer layer calibration and fixed-point surgery.

Domains:
1. Systems Code & Algorithms (C++, Metal, Python, Rust, Lock-free, AST)
2. Mathematics & DL Theory (Banach Fixed Point, Spectral Radius, Attention Variance, SVD)
3. Russian Technical Prose & Reasoning (LLM architecture, Metal unified memory, D-LSA, OS kernels)
4. English Reasoning & System Engineering (Distributed systems, debugging, network protocols)
"""

import os
import random
import sys


DOMAIN_CODE_TRAIN = """
// Domain 1: Systems Code & Parallel Algorithms (Train)
#include <vector>
#include <thread>
#include <atomic>
#include <memory>
#include <iostream>

template <typename T>
class LockFreeRingBuffer {
private:
    struct Node {
        T data;
        std::atomic<size_t> seq;
    };
    const size_t capacity;
    std::vector<Node> buffer;
    alignas(64) std::atomic<size_t> head{0};
    alignas(64) std::atomic<size_t> tail{0};

public:
    explicit LockFreeRingBuffer(size_t cap) : capacity(cap), buffer(cap) {
        for (size_t i = 0; i < cap; ++i) {
            buffer[i].seq.store(i, std::memory_order_relaxed);
        }
    }

    bool enqueue(const T & val) {
        size_t pos = head.load(std::memory_order_relaxed);
        for (;;) {
            Node & n = buffer[pos % capacity];
            size_t seq = n.seq.load(std::memory_order_acquire);
            intptr_t diff = (intptr_t)seq - (intptr_t)pos;
            if (diff == 0) {
                if (head.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    n.data = val;
                    n.seq.store(pos + 1, std::memory_order_release);
                    return true;
                }
            } else if (diff < 0) {
                return false; // Queue full
            } else {
                pos = head.load(std::memory_order_relaxed);
            }
        }
    }

    bool dequeue(T & val) {
        size_t pos = tail.load(std::memory_order_relaxed);
        for (;;) {
            Node & n = buffer[pos % capacity];
            size_t seq = n.seq.load(std::memory_order_acquire);
            intptr_t diff = (intptr_t)seq - (intptr_t)(pos + 1);
            if (diff == 0) {
                if (tail.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    val = n.data;
                    n.seq.store(pos + capacity, std::memory_order_release);
                    return true;
                }
            } else if (diff < 0) {
                return false; // Queue empty
            } else {
                pos = tail.load(std::memory_order_relaxed);
            }
        }
    }
};

// SIMD 8-way matrix multiplication kernel with AVX2 / NEON dispatch
void matmul_block_4x4(const float * restrict A, const float * restrict B, float * restrict C, int lda, int ldb, int ldc) {
    float32x4_t c0 = vld1q_f32(C);
    float32x4_t c1 = vld1q_f32(C + ldc);
    for (int k = 0; k < 4; ++k) {
        float32x4_t b = vld1q_f32(B + k * ldb);
        c0 = vmlaq_n_f32(c0, b, A[0 * lda + k]);
        c1 = vmlaq_n_f32(c1, b, A[1 * lda + k]);
    }
    vst1q_f32(C, c0);
    vst1q_f32(C + ldc, c1);
}
"""

DOMAIN_MATH_TRAIN = """
## Domain 2: Mathematical Rigor & Fixed-Point Convergence Theorems (Train)

### Theorem 1 (Banach Fixed-Point Theorem on Banach Space $(X, \\|\\cdot\\|)$)
Let $(X, d)$ be a non-empty complete metric space with contraction mapping $T: X \\to X$ satisfying:
$$ d(T(x), T(y)) \\le \\gamma \\cdot d(x, y) \\quad \\forall x, y \\in X, \\text{ where } 0 \\le \\gamma < 1. $$
Then $T$ admits a unique fixed point $x^* \\in X$ such that $T(x^*) = x^*$.
Furthermore, the iterative sequence $x_{k+1} = T(x_k)$ converges to $x^*$ with geometric rate:
$$ \\|x_k - x^*\\| \\le \\frac{\\gamma^k}{1 - \\gamma} \\|x_1 - x_0\\|. $$

### Application to Recurrent Transformer Layers:
Let $h_k$ denote the hidden state at iteration $k$ for layer $l$:
$$ h_{k+1} = h_0 + \\alpha \\cdot \\text{FFN}(\\text{RMSNorm}(h_k)). $$
The Jacobian of the iterative operator $\\mathcal{T}(h) = h_0 + \\alpha \\cdot \\text{FFN}(\\text{RMSNorm}(h))$ is given by:
$$ J_{\\mathcal{T}}(h) = \\alpha \\cdot W_{\\text{down}} \\cdot \\text{diag}(\\sigma'(W_{\\text{gate}} \\tilde{h}) \\odot W_{\\text{up}} \\tilde{h}) \\cdot W_{\\text{gate}} \\cdot \\nabla \\text{RMSNorm}(h). $$
To guarantee that the recurrent expansion does not explode the accumulation error, the spectral radius must satisfy:
$$ \\rho(J_{\\mathcal{T}}) = \\max_{i} |\\lambda_i(J_{\\mathcal{T}})| < 1.0. $$
If $\\rho(J) \\ge 1.0$, any small input perturbation $\\delta_0$ grows exponentially as $\\delta_k \\approx J^k \\delta_0$, leading to runaway KL divergence and token degradation.
Fixed-point weight surgery enforces $\\gamma = \\|f_1\\| / \\|f_0\\| \\le 0.20$, guaranteeing exponential stability.
"""

DOMAIN_RUSSIAN_TRAIN = """
## Домен 3: Архитектура трансформеров, Metal MPS и системное проектирование (Train)

В современных моделях смешанной архитектуры (например, Qwen 3.5 MoE и Qwen 3.6 MoE) традиционный трансформер разделен на два взаимодополняющих вычислительных блока:
1. Полносвязное квадратичное внимание (Full Multi-Head Attention), исполняемое через фиксированные интервалы (например, каждый 4-й слой). Оно обеспечивает глобальное сопоставление контекста через обращение к кэшу ключей и значений (KV-cache).
2. Линейное внимание и ассоциативные структуры (Gated Delta Net / SSM), выполняющие рекуррентное обновление скрытого состояния за константное время $O(1)$ на токен.

При реализации на аппаратных ускорителях Apple Silicon (семейства M-series) ключевым фактором производительности является унифицированная память (Unified Memory Architecture) с высокой пропускной способностью (от 150 до 800 ГБ/с). Использование системных вызовов APFS copy-on-write (`clonefile` / `cp -c`) позволяет мгновенно клонировать многогигабайтные веса моделей без дублирования физических секторов на SSD-накопителе.

При послойной хирургии весов изменение параметров shared expert и маршрутизатора (Router Gating) осуществляется через прямое бинарное модифицирование структур GGUF по точным байтовым смещениям `t.data_offset`. Это исключает накладные расходы на полную перезапись файла и обеспечивает атомарность модификаций.
"""

DOMAIN_ENGLISH_TRAIN = """
## Domain 4: Distributed Systems & Robust Software Engineering (Train)

When designing low-latency distributed inference engines, tensor scheduling must minimize synchronization barriers across compute pipelines.
In high-throughput LLM serving systems like vLLM, TensorRT-LLM, and llama.cpp, memory fragmentation in the KV cache is mitigated via PagedAttention:
- Physical memory blocks are allocated in non-contiguous pages of size $B = 16$ or $32$ tokens.
- Virtual-to-physical block tables map token sequences dynamically without requiring large contiguous reallocations.
- Prefix caching exploits common system prompts by sharing read-only physical blocks across independent request contexts.

During speculative decoding and recurrent layer evaluation, verification stages must validate candidate tokens against the target distribution with strict rejection sampling:
$$ P(\\text{accept}) = \\min\\left(1, \\frac{P_{\\text{target}}(x)}{P_{\\text{draft}}(x)}\\right). $$
If the recurrent layers form a contractive mapping, the distribution shift is bounded by the Kantorovich-Wasserstein metric, ensuring that downstream verification steps retain an acceptance rate above 90%.
"""

DOMAIN_CODE_VAL = """
// Domain 1: Systems Code & Algorithms (Validation - Unseen)
#include <cstdint>
#include <cstddef>
#include <array>
#include <string_view>

struct FastMurmur3 {
    static constexpr uint64_t rotl64(uint64_t x, int8_t r) {
        return (x << r) | (x >> (64 - r));
    }

    static uint64_t hash256(const uint8_t * data, size_t len, uint64_t seed) {
        const size_t nblocks = len / 16;
        uint64_t h1 = seed;
        uint64_t h2 = seed;
        const uint64_t c1 = 0x87c37b91114253d5ULL;
        const uint64_t c2 = 0x4cf5ad432745937fULL;

        const uint64_t * blocks = reinterpret_cast<const uint64_t *>(data);
        for (size_t i = 0; i < nblocks; ++i) {
            uint64_t k1 = blocks[i * 2 + 0] * c1;
            k1 = rotl64(k1, 31) * c2;
            h1 ^= k1;
            h1 = rotl64(h1, 27) + h2;
            h1 = h1 * 5 + 0x52dce729;

            uint64_t k2 = blocks[i * 2 + 1] * c2;
            k2 = rotl64(k2, 33) * c1;
            h2 ^= k2;
            h2 = rotl64(h2, 31) + h1;
            h2 = h2 * 5 + 0x38495ab5;
        }
        return h1 ^ h2;
    }
};

// Thread pool task scheduling with work stealing
class WorkStealingPool {
    struct Worker {
        std::atomic<bool> active{true};
        void loop();
    };
    std::vector<std::thread> workers;
};
"""

DOMAIN_MATH_VAL = """
## Domain 2: Mathematical Foundations & Convergence Analysis (Validation - Unseen)

### Lemma 2 (Perturbation Bounds in Non-linear Iterative Systems)
Consider the non-linear recursion $z_{k+1} = g(z_k) + e_k$, where $g$ has Lipschitz constant $L < 1$ and $e_k$ represents quantization noise with $\\|e_k\\| \\le \\epsilon$.
The error relative to the noiseless trajectory $z^*_{k+1} = g(z^*_k)$ satisfies:
$$ \\|z_k - z^*_k\\| \\le L^k \\|z_0 - z^*_0\\| + \\frac{\\epsilon}{1 - L}. $$
This bound demonstrates that when $L \\le 0.20$, the asymptotic noise accumulation is bounded by:
$$ \\lim_{k \\to \\infty} \\|z_k - z^*_k\\| \\le 1.25 \\epsilon. $$
Conversely, if $L \\ge 1.0$, the error term $\\sum_{j=0}^{k-1} L^j \\epsilon$ diverges linearly or exponentially, destroying the semantic consistency of LLM generations.
"""

DOMAIN_RUSSIAN_VAL = """
## Домен 3: Системная инженерия и алгоритмы машинного обучения (Validation - Unseen)

При валидации рекурентного слоя необходимо отслеживать не только функцию потерь на обучающем наборе, но и генерализацию на отложенных последовательностях.
Ошибки квантования в формате GGML Q8_0 и Q4_K_M приводят к дискретным шумам при вычислении матричных произведений `mul_mv`.
Если веса сжатия обучены исключительно на коротком фрагменте кода, модель рискует переобучиться под локальные паттерны активаций, что вызовет резкий рост кросс-энтропии (NLL) при встрече с абстрактными математическими рассуждениями или многоязычными текстами.
Поэтому процедура фиксированной хирургии весов должна оценивать валидационный коэффициент сжатия $\\gamma_{\\text{val}}$ на независимом корпусе.
"""

DOMAIN_ENGLISH_VAL = """
## Domain 4: Software Reliability & System Architecture (Validation - Unseen)

Zero-copy IPC architectures rely on shared memory segments (`shm_open`, `mmap`) synchronized via POSIX semaphores or futex primitives.
When building real-time sidecar services for large language models, exchanging tensor pointers across process boundaries avoids high serialization overhead:
- Tensor headers define shape, stride, GGML type, and byte offsets.
- Metal shared buffers (`MTLResourceStorageModeShared`) allow GPU compute kernels and CPU supervisory tasks to read the same physical memory without copy passes.
- Verification checks must audit that recurrent residual updates do not cause memory corruption or race conditions during speculative batch execution.
"""


def read_safe(path: str) -> str:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    return ""


def generate_corpus():
    out_dir = "data"
    os.makedirs(out_dir, exist_ok=True)

    train_path = os.path.join(out_dir, "train_corpus.txt")
    val_path = os.path.join(out_dir, "val_corpus.txt")

    # Ingest real repository files for rich realistic tokens
    real_code_train = [
        read_safe("llama.cpp/src/llama-lsa.cpp")[:15000],
        read_safe("trainer/train_mappers.py")[:15000],
        read_safe("plans/plan_llamacpp_cuda_metal.md")[:10000],
        read_safe("plans/guide_training_dlsa_mappers.md")[:10000],
    ]

    real_code_val = [
        read_safe("llama.cpp/src/models/qwen35moe.cpp")[:12000],
        read_safe("plans/plan_universal_model_runner.md")[:8000],
    ]

    # Combine synthetic multi-domain + real repo files into Train (~80k chars, ~20k tokens)
    full_train = [
        DOMAIN_CODE_TRAIN,
        DOMAIN_MATH_TRAIN,
        DOMAIN_RUSSIAN_TRAIN,
        DOMAIN_ENGLISH_TRAIN,
    ] + real_code_train

    train_content = "\n\n" + ("=" * 80 + "\n\n").join(full_train)
    with open(train_path, "w", encoding="utf-8") as f:
        f.write(train_content)

    # Combine synthetic unseen + real repo files into Val (~25k chars, ~6k tokens)
    full_val = [
        DOMAIN_CODE_VAL,
        DOMAIN_MATH_VAL,
        DOMAIN_RUSSIAN_VAL,
        DOMAIN_ENGLISH_VAL,
    ] + real_code_val

    val_content = "\n\n" + ("=" * 80 + "\n\n").join(full_val)
    with open(val_path, "w", encoding="utf-8") as f:
        f.write(val_content)

    print(f"[dataset] Generated Train Corpus: {train_path} ({len(train_content)} chars, ~{len(train_content)//4} tokens)")
    print(f"[dataset] Generated Validation Corpus: {val_path} ({len(val_content)} chars, ~{len(val_content)//4} tokens)")


if __name__ == "__main__":
    generate_corpus()
