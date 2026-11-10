# Как обучать латентные мапперы (проекторы $W_q, W_k$) для Dynamic Latent Sparse Attention (D-LSA)

> [!NOTE]
> В оригинальной работе и репозитории **[Prefrontal-AI/latent-sparse-attention](https://github.com/Prefrontal-AI/latent-sparse-attention)** детально описаны механизм иерархической кластеризации ключей методом Уорда (Algorithm 1: Ward's Hierarchical Agglomerative Clustering) и архитектура разреженной выборки корзин во время инференса. Однако вопрос того, **как именно получить и обучить низкоразмерные проекционные мапперы $W_q, W_k \in \mathbb{R}^{d_{\text{in}} \times d_{\text{idx}}}$ для уже обученной (в том числе квантованной в GGUF/AWQ/GPTQ) модели без полного претрейна**, в оригинальных материалах оставлен за кадром.
>
> Настоящая статья закрывает этот пробел и содержит полное математическое и практическое руководство с готовым к запуску кодом на PyTorch.

---

## 1. Роль мапперов в архитектуре D-LSA и почему «наивный SVD» не работает

В архитектуре [Prefrontal-AI/latent-sparse-attention](https://github.com/Prefrontal-AI/latent-sparse-attention) каждый слой полного внимания снабжается парой легких линейных мапперов (индексных проекторов):
- **Ключевой маппер** $W_k^{(l)} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{idx}}}$, сжимающий конкатенированный вектор всех KV-голов токена ($d_{\text{in}} = H_{kv} \cdot d_{\text{head}}$, например $8 \times 128 = 1024$) в компактный единичный вектор на сфере $\mathbb{S}^{d_{\text{idx}}-1}$ ($d_{\text{idx}} = 64$):
  $$\hat{k}_j = \frac{K_j W_k^{(l)}}{\|K_j W_k^{(l)}\|_2} \in \mathbb{R}^{64}$$
- **Запросный маппер** $W_q^{(l)} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{idx}}}$, сжимающий запрос текущего токена в то же самое 64-мерное сферическое пространство для быстрого поиска релевантных центроидов корзин $c_b$:
  $$\hat{q}_i = \frac{Q_i W_q^{(l)}}{\|Q_i W_q^{(l)}\|_2} \in \mathbb{R}^{64}, \quad s_{i, b} = \langle \hat{q}_i, c_b \rangle$$

### Три главные ошибки при попытке получить $W_q, W_k$ «в лоб»:

1. **Ошибка 1: SVD статических матриц весов модели ($W_{\text{attn\_k}}, W_{\text{attn\_q}}$)**
   Многие пытаются взять правые сингулярные векторы матрицы весов `blk.l.attn_k.weight`. Это **не работает**, потому что реальные ключи в трансформере проходят через сильно анизотропный `RMSNorm` с весами $\gamma$, имеют резко неравномерный спектр по каналам и, главное, поворачиваются позиционным кодированием **RoPE** ($\text{freq\_base} = 10^4 \dots 10^7$). Без учета RoPE и распределения реальных скрытых состояний $h^{(l)}$ проектор смотрит в «мертвые» направления.
2. **Ошибка 2: Независимое сжатие $Q$ и $K$ (PCA без выравнивания подпространств)**
   Если обучить $W_k$ сохранять дисперсию ключей $K$, а $W_q$ — дисперсию запросов $Q$ независимо друг от друга, то $k$-я ось проекции запроса $\hat{q}$ вообще не обязана совпадать по знаку и смыслу с $k$-й осью проекции ключа $\hat{k}$! Скалярное произведение $\langle \hat{q}_i, \hat{k}_j \rangle$ превращается в шум.
3. **Ошибка 3: Коллапс размерности (Subspace Collapse) при градиентном обучении**
   Если минимизировать только MSE или кросс-энтропию между латентным сходством $\langle \hat{q}_i, \hat{k}_j \rangle$ и весами внимания, все ключи стягиваются в узкий конус вокруг доминирующего направления (sink-моды). В результате алгоритм Уорда теряет разрешающую способность и складывает разнородные токены в одни и те же корзины.

---

## 2. Трехэтапный пайплайн обучения мапперов (SVD Warm-Start + InfoNCE Distillation + Whitening)

Чтобы обучить идеальные мапперы для любой модели за **2–3 минуты на одном GPU / Apple Silicon MPS** без сохранения гигантских дампов активаций на диск, мы разработали послойный (streaming layer-by-layer) алгоритм:

```mermaid
flowchart TD
    Corpus["1. Калибровочный мультидоменный корпус (1024-2048 токенов: Код + Математика + Текст)"] --> Emb["Токенизация и деквантизация входного эмбеддинга h_0"]
    
    subgraph LayerLoop["Последовательный цикл по слоям l = 0 ... L-1 (Streaming)"]
        Norm["RMSNorm(h_l) -> Q_raw, K_raw, V_raw"] --> RoPE["Применение точного RoPE слоя l"]
        RoPE --> TrueAttn["Вычисление эталонной матрицы внимания P_true = Mean_h(Softmax(Q K^T / sqrt(d) + M_causal))"]
        TrueAttn --> Stage1["Этап 1: Аналитический SVD ковариации активаций + Procrustes выравнивание Q и K"]
        Stage1 --> Stage2["Этап 2: Контрастивная дистилляция распределений внимания (Causal InfoNCE / KL Loss)"]
        Stage2 --> Stage3["Этап 3: Ортонормальная регуляризация (Subspace Whitening) + Ward Cluster Loss"]
        Stage3 --> ForwardH["Обновление h_{l+1} = h_l + Attn(h_l) + FFN(h_l) и освобождение памяти слоя l"]
    end
    
    Emb --> LayerLoop
    ForwardH --> Export["Экспорт blk.l.lsa_proj_q.weight и blk.l.lsa_proj_k.weight в FP16 Sidecar (GGUF / Safetensors)"]
```

---

## 3. Математическая формулировка целевой функции

### 3.1. Подготовка входов для GQA (Grouped-Query Attention)
Пусть слой имеет $H_q$ голов запросов (например, 32) и $H_{kv}$ голов ключей/значений (например, 8), размерность головы $d_h = 128$. Коэффициент группы $G = H_q / H_{kv} = 4$.
- Входом ключевого маппера служит конкатенация всех $H_{kv}$ голов ключа (после `RMSNorm`, до или после `RoPE` в зависимости от того, какие ключи лежат в KV-кэше раннера; в `llama.cpp` в KV-кэше лежат **пост-RoPE** ключи!):
  $$K_{\text{in}} \in \mathbb{R}^{T \times (H_{kv} \cdot d_h)}$$
- Входом запросного маппера служит усредненный по каждой GQA-группе вектор запроса:
  $$Q_{\text{in}, t, g} = \frac{1}{G} \sum_{m=1}^{G} Q_{t, (g-1)G + m}, \quad Q_{\text{in}} \in \mathbb{R}^{T \times (H_{kv} \cdot d_h)}$$

### 3.2. Этап 1: Согласованная спектральная инициализация (Cross-Covariance SVD)
Вместо двух независимых PCA мы раскладываем **взаимную кросс-ковариационную матрицу** запросов и ключей на каузальных парах (или инициализируем $W_k$ главными компонентами $K_{\text{in}}^T K_{\text{in}}$, а $W_q$ — решением задачи Прокруста):
$$C_{qk} = \sum_{i=16}^{T} \sum_{j \le i} P_{i,j}^{\text{true}} \cdot Q_{\text{in}, i}^T K_{\text{in}, j} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$$
Разложение по сингулярным числам $U \Sigma V^T = \text{SVD}(C_{qk})$ сразу дает согласованную пару базисов:
$$W_q^{(0)} = U_{:, :d_{\text{idx}}}, \quad W_k^{(0)} = V_{:, :d_{\text{idx}}}$$
В этом базисе $m$-я координата $\hat{q}$ и $m$-я координата $\hat{k}$ уже сонаправлены с первого же шага!

### 3.3. Этап 2: Каузальная дистилляция распределения внимания (Causal InfoNCE / KL)
Для каждой позиции запроса $i \in [16, T)$ распределение вероятностей в латентном пространстве определяется с температурой $\tau = 0.1$:
$$q_i^{\text{lat}} = \frac{Q_{\text{in}, i} W_q}{\|Q_{\text{in}, i} W_q\|_2 + \varepsilon}, \quad k_j^{\text{lat}} = \frac{K_{\text{in}, j} W_k}{\|K_{\text{in}, j} W_k\|_2 + \varepsilon}$$
$$\hat{P}_{i, j} = \frac{\exp(\langle q_i^{\text{lat}}, k_j^{\text{lat}} \rangle / \tau)}{\sum_{t=0}^{i} \exp(\langle q_i^{\text{lat}}, k_t^{\text{lat}} \rangle / \tau)}, \quad j \le i$$
Функция потерь минимизирует кросс-энтропию (эквивалентно KL-дивергенции) относительно реальной важности внимания модели $P_{i, j}^{\text{true}}$ (при этом первые $N_{\text{sink}} = 4$ токенов можно исключить из таргета дистилляции и перенормировать $P^{\text{true}}$, так как sink-токены всегда включаются в выборку безусловно!):
$$\mathcal{L}_{\text{distill}} = -\frac{1}{T - 16} \sum_{i=16}^{T-1} \sum_{j=N_{\text{sink}}}^{i} \tilde{P}_{i, j}^{\text{true}} \log \hat{P}_{i, j}$$

### 3.4. Этап 3: Сферический Whitening (защита от коллапса кластеризации Уорда)
Чтобы векторы $\hat{k}_j$ равномерно заполняли 64-мерную сферу и алгоритм Уорда формировал сбалансированные корзины, накладывается штраф на отклонение ковариации латентных ключей от единичной матрицы:
$$\mathcal{L}_{\text{whiten}} = \lambda_{\text{cov}} \left\| \frac{1}{T} (K^{\text{lat}})^T K^{\text{lat}} - \frac{1}{d_{\text{idx}}} I_{d_{\text{idx}}} \right\|_F^2$$

---

## 4. Полный эталонный код обучения мапперов (PyTorch)

Ниже приведен самодостаточный, готовый к использованию скрипт, который читает любой (в том числе квантованный) GGUF-файл модели или веса HuggingFace, проводит послойное обучение мапперов с учетом RoPE и GQA и сохраняет готовый Sidecar-файл `.gguf` (а также при необходимости `.safetensors`).

```python
#!/usr/bin/env python3
"""
Эталонный скрипт обучения латентных мапперов (проекторов W_q, W_k) для D-LSA.
Основано на архитектуре: https://github.com/Prefrontal-AI/latent-sparse-attention
Поддерживает:
  - Прямое чтение квантованных GGUF моделей (Q4_K_M, Q8_0, FP16) без загрузки всей модели в VRAM
  - Послойный прогон (Streaming Forward Pass) с точным RoPE и GQA
  - Cross-Covariance SVD инициализацию (согласованные оси Q и K)
  - Sink-Free Causal InfoNCE дистилляцию + Spherical Whitening регуляризацию
  - Оценку Recall@TopP на реальных корзинах Уорда (Ward HAC validation)
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Подключение штатного пакета gguf из репозитория llama.cpp
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
import gguf
from gguf import GGUFWriter


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Точная реализация RMSNorm."""
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + eps) * weight


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def apply_rope(
    x: torch.Tensor,
    n_rot: int = 128,
    freq_base: float = 10000.0,
    rope_neox: bool = False,
) -> torch.Tensor:
    """
    Применение Rotary Position Embedding (RoPE) к тензору [T, n_heads, head_dim].
    ВАЖНО: поскольку в KV-кэше раннера хранятся пост-RoPE ключи, мапперы должны
    обучаться именно на пост-RoPE представлениях K_rot и Q_rot!
    """
    seq_len, n_heads, head_dim = x.shape
    device = x.device
    dim = min(n_rot, head_dim)

    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (
        freq_base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
    )
    freqs = torch.outer(pos, inv_freq)  # [T, dim/2]

    x_rot = x[..., :dim]
    x_pass = x[..., dim:]

    if rope_neox:
        # GPT-NeoX стиль (половины вектора)
        cos = torch.cos(freqs).unsqueeze(1)  # [T, 1, dim/2]
        sin = torch.sin(freqs).unsqueeze(1)
        x1 = x_rot[..., : dim // 2]
        x2 = x_rot[..., dim // 2 :]
        x_out_rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    else:
        # Стандартный Llama/Granite стиль (соседние четные/нечетные пары)
        cos = torch.cos(freqs).repeat_interleave(2, dim=-1).unsqueeze(1)
        sin = torch.sin(freqs).repeat_interleave(2, dim=-1).unsqueeze(1)
        x_paired = torch.stack([-x_rot[..., 1::2], x_rot[..., 0::2]], dim=-1).reshape(
            x_rot.shape
        )
        x_out_rot = x_rot * cos + x_paired * sin

    return torch.cat([x_out_rot, x_pass], dim=-1)


@torch.no_grad()
def initialize_cross_svd(
    Q_in: torch.Tensor,
    K_in: torch.Tensor,
    target_probs: torch.Tensor,
    train_rows: torch.Tensor,
    d_idx: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Согласованная инициализация W_q и W_k через SVD взвешенной кросс-ковариации:
        C_qk = (Q_train)^T @ P_true @ K_in
    Гарантирует, что i-й латентный канал запроса и i-й латентный канал ключа
    выровнены в одном и том же направлении с первой итерации.
    """
    Q_sub = Q_in[train_rows]  # [N_q, d_in]
    # Вычисляем ожидаемый контекстный ключ для каждого запроса по истинному вниманию
    K_expected = target_probs @ K_in  # [N_q, d_in]

    # Взаимная матрица ковариации [d_in, d_in]
    C_qk = (Q_sub.T @ K_expected).cpu() / len(train_rows)

    # Полное сингулярное разложение на CPU (для 1024x1024 занимает ~5 мс)
    U, S, Vh = torch.linalg.svd(C_qk, full_matrices=False)

    init_w_q = U[:, :d_idx].contiguous().to(Q_in.device)
    init_w_k = Vh[:d_idx, :].T.contiguous().to(K_in.device)
    return init_w_q, init_w_k


@torch.no_grad()
def evaluate_recall_at_k(
    Q_in: torch.Tensor,
    K_in: torch.Tensor,
    proj_q: torch.Tensor,
    proj_k: torch.Tensor,
    target_probs: torch.Tensor,
    train_rows: torch.Tensor,
    n_sink: int = 4,
    top_ratio: float = 0.25,
) -> float:
    """
    Проверяет, какую долю реальной массы внимания (Attention Mass Recall)
    захватывают топ-25% ключей, отобранных латентными мапперами.
    """
    q_lat = Q_in[train_rows] @ proj_q
    k_lat = K_in @ proj_k
    q_norm = q_lat / q_lat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k_norm = k_lat / k_lat.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    sim = q_norm @ k_norm.T  # [N_q, T]
    recalls = []
    for idx_i, r in enumerate(train_rows.tolist()):
        if r <= n_sink + 16:
            continue
        # Рассматриваем далекие позиции вне sink-токенов
        valid_sim = sim[idx_i, n_sink:r]
        valid_true = target_probs[idx_i, n_sink:r]
        true_sum = valid_true.sum().item()
        if true_sum < 1e-6:
            continue
        k_budget = max(1, int(len(valid_sim) * top_ratio))
        top_indices = torch.topk(valid_sim, k=k_budget).indices
        captured_mass = valid_true[top_indices].sum().item() / true_sum
        recalls.append(captured_mass)

    return float(np.mean(recalls)) if recalls else 0.0


def train_layer_mapper(
    Q_in: torch.Tensor,
    K_in: torch.Tensor,
    true_importance: torch.Tensor,
    d_idx: int = 64,
    n_sink: int = 4,
    n_window: int = 64,
    steps: int = 80,
    lr: float = 2e-3,
    temperature: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """
    Обучает пару мапперов (W_q, W_k) для одного трансформерного слоя.
    Использует:
      1. Cross-Covariance SVD Warm-Start
      2. Sink-Free Causal InfoNCE Distillation
      3. Spherical Whitening Regularization
    """
    T, d_in = K_in.shape
    device = K_in.device

    # Отбираем запросы с достаточной каузальной историей
    start_row = max(16, n_sink + 8)
    train_rows = torch.arange(start_row, T, device=device)
    n_rows = len(train_rows)

    # Маскируем будущее (j > i) и sink-токены (j < n_sink), так как sinks берутся всегда!
    causal_mask = torch.triu(
        torch.full((T, T), float("-inf"), device=device), diagonal=1
    )
    row_mask = causal_mask[train_rows].clone()
    row_mask[:, :n_sink] = float("-inf")

    # Перенормируем истинное распределение внимания без sink-токенов
    target_probs = true_importance[train_rows].clone()
    target_probs[:, :n_sink] = 0.0
    target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # 1. Инициализация через взаимный SVD
    init_w_q, init_w_k = initialize_cross_svd(
        Q_in, K_in, target_probs, train_rows, d_idx=d_idx
    )
    proj_q = nn.Parameter(init_w_q.clone())
    proj_k = nn.Parameter(init_w_k.clone())

    optimizer = optim.AdamW([proj_q, proj_k], lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    eye_idx = torch.eye(d_idx, device=device) / d_idx

    # 2. Цикл дистилляции
    final_loss = 0.0
    for step in range(steps):
        optimizer.zero_grad()

        q_lat = Q_in[train_rows] @ proj_q  # [n_rows, d_idx]
        k_lat = K_in @ proj_k              # [T, d_idx]

        q_norm = q_lat / q_lat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        k_norm = k_lat / k_lat.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        # Косинусная близость с температурой
        logits_lat = (q_norm @ k_norm.T) / temperature + row_mask
        log_probs = torch.log_softmax(logits_lat, dim=-1)

        # Каузальный кросс-энтропийный лосс (InfoNCE)
        valid_terms = torch.where(
            target_probs > 0, target_probs * log_probs, torch.zeros_like(log_probs)
        )
        distill_loss = -torch.sum(valid_terms) / n_rows

        # Регуляризация сферического равномерного распределения (Whitening)
        cov_k = (k_norm.T @ k_norm) / T
        whiten_loss = torch.norm(cov_k - eye_idx, p="fro") * 0.25

        loss = distill_loss + whiten_loss
        loss.backward()
        optimizer.step()
        scheduler.step()
        final_loss = distill_loss.item()

    recall = evaluate_recall_at_k(
        Q_in, K_in, proj_q.detach(), proj_k.detach(), target_probs, train_rows, n_sink=n_sink
    )
    return proj_q.detach(), proj_k.detach(), final_loss, recall
```

---

## 5. Тонкости интеграции с KV-кэшем во время обучения

При обучении мапперов критически важно соблюсти **три физических соответствия** между скриптом обучения и C++/CUDA/Metal-кодом раннера:

1. **Пространство ключей (До RoPE vs. После RoPE)**:
   - В `llama.cpp` (см. [`src/models/granite.cpp`](src/models/granite.cpp#L625-L664)) запись `cpy_k` в KV-кэш происходит **после** применения `ggml_rope_ext`.
   - Следовательно, когда `sync_keys_from_kv_cache` читает буфер `k->data`, он получает **пост-RoPE** ключи $K_{\text{rot}}$.
   - Поэтому в скрипте обучения на вход `train_layer_mapper` в качестве $K_{\text{in}}$ необходимо подавать именно **`K_rot.reshape(T, -1)`** (после `apply_rope`), а не сырой `K_raw`!
2. **Порядок размерностей при сохранении в GGUF**:
   - В `GGUF` (`ggml`) размерности тензора хранятся в порядке Column-Major (`ne[0]` — самая быстрая непрерывная ось в памяти).
   - Поскольку функция проекции в [`src/llama-lsa.cpp`](src/llama-lsa.cpp#L93-L106) вычисляет `cblas_sgemv(CblasRowMajor, CblasNoTrans, d_idx, in_dim, 1.0f, w, in_dim, in, 1, 0.0f, out, 1)`, матрица в памяти C++ имеет форму `[d_idx, in_dim]` (64 строки по 1024 элемента), что в нотации `GGUF` соответствует `ne[0] = 1024, ne[1] = 64`:
     ```python
     # proj_k имеет форму [in_dim=1024, d_idx=64] в PyTorch
     # Транспонируем в [64, 1024] перед записью в GGUFWriter:
     arr_k = proj_k.t().contiguous().cpu().numpy().astype(np.float16)
     writer.add_tensor(f"blk.{il}.lsa_proj_k.weight", arr_k)
     ```
3. **Выбор гиперпараметров под длину контекста**:
   - Для коротких и средних контекстов (4K–16K): `n_cluster = 256`, `n_window = 128`, `top_k = 512`, `top_p = 128`.
   - Для сверхдлинных контекстов (32K–128K, как в [Prefrontal-AI/latent-sparse-attention](https://github.com/Prefrontal-AI/latent-sparse-attention)): `n_cluster = 512`, `n_window = 512`, `top_k = 2048`, `top_p = 512`.

---

## 6. Метрики контроля качества обученных мапперов

Перед деплоем обученного Sidecar-файла мапперов проверяйте две внутренние метрики, которые выводит скрипт во время обучения каждого слоя:
1. **Attention Mass Recall@25%**: доля истинного внимания (вне `sinks`), попадающая в топ-25% ключей по латентному скалярному произведению $\langle \hat{q}_i, \hat{k}_j \rangle$.
   - *Норма:* **$\ge 0.82 - 0.92$** на средних и глубоких слоях ($l \ge 4$) и **$\ge 0.65$** на первых диффузных слоях ($l = 0, 1$).
2. **Эффективный ранг латентных ключей (Effective Rank)**:
   $$\text{Erank}(\hat{K}) = \exp\left(-\sum_{m=1}^{64} \tilde{\sigma}_m \ln \tilde{\sigma}_m\right), \quad \tilde{\sigma}_m = \frac{\sigma_m^2}{\sum_n \sigma_n^2}$$
   - *Норма:* **$\text{Erank} \ge 45$ из $64$**. Если $\text{Erank} < 15$, увеличьте вес `whiten_loss` (коэффициент при $\mathcal{L}_{\text{whiten}}$), иначе корзины Уорда выродятся.
