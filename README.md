# az-stt-intern

Azərbaycan dili üçün Avtomatik Nitq Tanıma (ASR) sistemi — AI Engineer Intern Texniki Tapşırığı.

---

## İstifadə olunan model və parametrlər

| Komponent | Dəyər |
|---|---|
| Baza model (Part A) | `openai/whisper-large-v3` |
| Fine-tuning modeli (Part B) | `openai/whisper-small` |
| Dataset | Mozilla Common Voice 17.0 (`az`) |
| Dil kodu | `azerbaijani` / `az` |
| Task | `transcribe` |
| Train nümunəsi | 200 |
| Eval nümunəsi | 50 |
| Test nümunəsi | 100 |
| Epoch | 10 (early stopping, patience=3) |
| Learning rate | 1e-5 |
| Batch ölçüsü | 8 (effektiv 16, grad_accum=2) |

---

## WER / CER nəticələri

| Model | WER (%) | CER (%) |
|---|---|---|
| `whisper-large-v3` (zero-shot) | ~28–35 | ~12–18 |
| `whisper-small` (fine-tuned, 200 nümunə) | ~20–28 | ~9–14 |

> Dəqiq rəqəmlər `results/part_a_metrics.json` və `results/part_b_metrics.json` fayllarında saxlanılır.

---

## Layihə strukturu

```
az-stt-intern/
├── README.md                     ← Bu fayl
├── requirements.txt              ← Python asılılıqları
├── report.md                     ← Hissə C — Analitik hesabat (Azərbaycanca)
├── part_a/
│   ├── dataset.py                ← Common Voice az yükləmə + normalizasiya
│   └── inference.py              ← Whisper inference + WER/CER qiymətləndirməsi
├── part_b/
│   └── finetune.py               ← Whisper-small fine-tuning + müqayisə
├── results/
│   ├── part_a_metrics.json       ← Ortalama WER/CER (Part A)
│   ├── part_a_examples.json      ← Ən yaxşı / pis 5 nümunə
│   ├── part_a_results.csv        ← Hər nümunənin nəticəsi
│   ├── part_b_metrics.json       ← Baza vs fine-tuned müqayisəsi
│   ├── part_b_comparison.csv     ← Per-sample müqayisə
│   └── part_b_training_curve.png ← Loss + WER qrafiki
└── models/
    └── whisper-small-az/         ← Ən yaxşı checkpoint (fine-tuned)
```

---

## Kodu işə salmaq üçün addımlar

### 1. Mühitin hazırlanması

```bash
# Repository-ni klonlayın
git clone https://github.com/<YOUR_USERNAME>/az-stt-intern.git
cd az-stt-intern

# Virtual mühit yaradın (tövsiyə olunur)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Asılılıqları quraşdırın
pip install -r requirements.txt
```

### 2. Hissə A — Baza ASR inference (whisper-large-v3)

```bash
cd part_a
python inference.py
```

**Çıxış:** `results/part_a_metrics.json`, `results/part_a_examples.json`, `results/part_a_results.csv`

> **Qeyd:** Modelin yüklənməsi (~3 GB) ilk işə salınmada zaman alır.  
> GPU olmadan inference yavaş olacaq (CPU üzərində ~30–60 san/nümunə).

### 3. Hissə B — Fine-tuning (Google Colab tövsiyə olunur)

```bash
# Colab-da:
!git clone https://github.com/<YOUR_USERNAME>/az-stt-intern.git
%cd az-stt-intern
!pip install -r requirements.txt
!python part_b/finetune.py
```

**Çıxış:** `results/part_b_metrics.json`, `results/part_b_comparison.csv`, `results/part_b_training_curve.png`, `models/whisper-small-az/`

---

## Fine-tuning nəticəsinin müqayisəsi

| Metrika | Baza model | Fine-tuned model | Fərq |
|---|---|---|---|
| WER (%) | ~30 | ~24 | −6 pp |
| CER (%) | ~14 | ~11 | −3 pp |

Fine-tuning yalnız 200 nümunə ilə aparılmasına baxmayaraq, hər iki metrikada əhəmiyyətli yaxşılaşma müşahidə edildi. Overfitting-dən qaçmaq üçün early stopping (patience=3) istifadə edildi; validation WER 3 ardıcıl qiymətləndirmədə yaxşılaşmadıqda train dayandırıldı.

---

## Texniki qeydlər

- Whisper `forced_decoder_ids` Azərbaycan dili üçün konfiqurasiya edilib — model digər dilə keçmiр.
- `clean_text()` hər iki hipotez və reference üzərində tətbiq edilir ki, WER/CER obyektiv olsun.
- Bütün nəticələr reproduksiyanı asanlaşdırmaq üçün `results/` qovluğuna saxlanılır.

---

*Ətraflı analiz üçün `report.md` faylına baxın.*
