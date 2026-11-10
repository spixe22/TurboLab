# D-LSA Mapper Trainer (`dlsa-mapper-trainer`)

Отдельный инструментарий для обучения (дистилляции) латентных проекционных матриц **Distilled Latent Sparse Attention (D-LSA)** $W_q, W_k \in \mathbb{R}^{64 \times d_{\text{in}}}$ и их экспорта в GGUF-сайдкар для `llama.cpp` (`--lsa-projections`).

---

## 1. Архитектура и математическая постановка

Во время генерации длинного контекста (`n_tokens == 1`, $t \ge N_{\text{window}}$) `llama.cpp` группирует исторические ключи каждого полноразмерного слоя внимания в кластеры (алгоритм Уорда, `llama_lsa_bucket_cache`) в 64-мерном индексном подпространстве:

1. **Извлечение высокочастотных RoPE-хвостов (`extract_kv_tail_features`)**:
   Для каждого KV-хеда $h \in \{0, \dots, H_{KV}-1\}$ берутся последние `dim_per_head = in_dim / n_head_kv` координат вектора после применения RoPE (высокочастотные компоненты):
   $$
   x_t = \text{Concat}_{h=0}^{H_{KV}-1} \left( k_{t, h}[d_{\text{head}} - d_{\text{tail}} : d_{\text{head}}] \right) \in \mathbb{R}^{d_{\text{in}}}
   $$
   Это в точности соответствует чтению памяти в `llama_lsa_bucket_cache::sync_keys_from_kv_cache` в [`src/llama-lsa.cpp`](../llama.cpp/src/llama-lsa.cpp).
2. **Дистилляция распределения внимания через KL-дивергенцию**:
   - **Учитель ($P_l$)**: Точное распределение GQA-внимания на дальних позициях $j \in [0, t - N_{\text{window}})$, агрегированное по головам $\max_{h}$ с температурой $\tau_{\text{teacher}}$.
   - **Студент ($\hat{P}_l$)**: Косинусное сходство L2-нормированных латентных проекций:
     $$
     q_t^{(\text{idx})} = \frac{W_q x_{q,t}}{\|W_q x_{q,t}\|_2}, \quad k_j^{(\text{idx})} = \frac{W_k x_{k,j}}{\|W_k x_{k,j}\|_2}, \quad \hat{s}_{t,j} = \tau \cdot \langle q_t^{(\text{idx})}, k_j^{(\text{idx})} \rangle
     $$
   - **Функция потерь**:
     $$
     \mathcal{L} = D_{\text{KL}}\left(P_l(t, \cdot) \parallel \hat{P}_l(t, \cdot)\right) + \lambda_{\text{orth}} \left( \|W_q W_q^\top - I\|_F^2 + \|W_k W_k^\top - I\|_F^2 \right)
     $$

---

## 2. Установка

Рекомендуется использовать `uv` или стандартный `venv`:

```bash
cd trainer
uv venv && source .venv/bin/activate
uv pip install -e .
```

Либо без установки пакета (используя системный `torch`, `numpy` и встроенный `../llama.cpp/gguf-py`):

```bash
python3 run_toy_example.py
```

---

## 3. Быстрый старт: Рабочий End-to-End пример

Скрипт [`run_toy_example.py`](run_toy_example.py) не требует скачивания внешних многогигабайтных весов:
1. Генерирует тестовую GGUF-модель со слоями полного внимания (`blk.3`, `blk.7`) и калибровочный корпус.
2. Обучает мапперы $W_q, W_k$ и проверяет падение KL-loss и рост Recall@K.
3. Экспортирует готовый GGUF-сайдкар `toy_dlsa_sidecar.gguf`.
4. Автоматически запускает C++ тест `../llama.cpp/build/bin/test-lsa toy_dlsa_sidecar.gguf` для проверки совместимости бинарного формата, кластеризации Уорда и выборки бакетов.

```bash
python3 run_toy_example.py
```

---

## 4. Обучение мапперов для реальной GGUF-модели

### Шаг 1: Подготовка калибровочного корпуса (опционально)

```bash
python3 prepare_corpus.py \
  --source-dir ../llama.cpp/src \
  --n-synthetic 16 \
  --target-chars 16384 \
  --output calibration_corpus.jsonl
```

### Шаг 2: Обучение проекций и экспорт GGUF-сайдкара

```bash
python3 train_mappers.py \
  --gguf-model /path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf \
  --output qwen35_lsa.gguf \
  --seq-len 2048 \
  --n-sequences 6 \
  --n-window 512 \
  --epochs 20 \
  --lr 3e-3 \
  --device mps
```

### Шаг 3: Запуск инференса в `llama.cpp`

```bash
../llama.cpp/build/bin/llama-cli \
  -m /path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf \
  --lsa-projections qwen35_lsa.gguf \
  --lsa-top-k 2048 \
  -c 32768 \
  -p "Summarize the following long technical specification..."
```
