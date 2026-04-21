## 🚀 使用說明 (Usage)

本專案的第一步是進行資料集切分。請使用 `split_dataset.py` 處理位於 `dataset/` 目錄下的原始資料。

### 1. 資料集切分 (Data Splitting)
執行 `split_dataset.py` 時，必須指定要使用的資料集名稱，並可選擇性調整測試集比例與隨機種子。

**基本指令：**
```bash
python split_dataset.py [資料集名稱]
```

**支援的資料集：**
* `banknote` (對應 `BankNote_Authentication.csv`)
* `diabetes` (對應 `diabetes.csv`)
* `ionosphere` (對應 `ionosphere.csv`)

**可選參數：**
* `--test_size`: 測試集比例，預設為 `0.1` (10%)。
* `--random_state`: 隨機種子，若不指定則由系統隨機產生，用於確保結果可重複。

---

### 💡 執行範例 (Examples)

* **情境一：使用預設值處理糖尿病資料集**
  ```bash
  python split_dataset.py diabetes
  ```

* **情境二：指定測試集比例為 20%，並設定隨機種子以利後續實驗對照**
  ```bash
  python split_dataset.py banknote --test_size 0.2 --random_state 42
  ```

---

## 🚀 步驟二：模型訓練 (Model Training)

使用 `generate_model.py` 根據第一步生成的資料訓練 **CGN (Conditional Gaussian Network)** 模型。程式會學習特徵間的依賴關係，並導出模型參數為 JSON 檔案。

### 1. 執行指令
```bash
python generate_model.py [資料切分目錄] --structure [NB|TAN|BAN] [其他參數]
```

### 2. 參數說明
* **`source_dir` (必要)**：第一步產生的資料夾路徑（例如：`splits/banknote_20250101120000`）。
* **`-s, --structure` (必要)**：選擇圖形結構類型：
    * `NB` (Naive Bayes)：樸素貝氏，特徵間彼此獨立。
    * `TAN` (Tree Augmented Naive Bayes)：以最大生成樹 (MST) 建立特徵間的樹狀依賴。
    * `BAN` (Bayesian Augmented Naive Bayes)：使用 **NOTEARS 演算法** 學習更複雜的貝氏網路。
* **`-k, --max-parents` (僅限 BAN)**：限制每個節點的最大父節點數量。
* **`-o, --output_dir`**：模型存檔目錄，預設為 `cgn_configs/`。

### 3. 三種結構的原理與適用情境

* **NB**：最簡單，計算速度最快，但不考慮特徵相關性。
* **TAN**：利用**互資訊 (Mutual Information)** 捕捉特徵間最強的連結，適合一般分類任務。
* **BAN**：最強大，利用 **L2 規則化的線性 NOTEARS** 進行因果結構發現，能捕捉複雜的非對稱依賴。

---

## 📂 輸出成果 (Outputs)

執行後，程式會在 `cgn_configs/` 中生成一個 JSON 模型檔。命名規則為：`[資料集]_[結構]_model.json`。

**JSON 內容包含：**
* **元數據**：來源路徑、選用結構、目標標籤、先驗機率 (`prior_1`)。
* **模型參數 (`parameters`)**：
    * 針對每個節點，分別紀錄類別為 0 與 1 時的迴歸係數 (`coefficient`)、截距 (`intercept`) 與標準差 (`std_dev`)。
 
這部分是專案的最終階段：**反事實解釋 (Counterfactual Explanations, CE) 的生成與求解**。這段程式碼展示了如何利用數學優化（Gurobi）來尋找對抗性樣本（或稱反事實解），是整個研究最具含金量的部分。

在 README 中，這一段應該著重於解釋「反事實」的概念，以及如何調整優化器的參數。

---

## 🚀 步驟三：反事實解釋生成 (Counterfactual Explanation Generation)

最後一步是執行核心求解程式。系統會從測試集中挑選模型預測為「負面（標籤 0）」的樣本，並透過 `Solver` 尋找最小程度的特徵修改，使得模型的預測結果翻轉為「正面（標籤 1）」。

### 1. 執行指令
```bash
python main.py [模型JSON路徑] [參數設定]
```

### 2. 參數說明
這個程式包含許多控制優化器行為的參數：
* **`config_path` (必要)**：第二步產生的模型 JSON 檔案。
* **`-th, --threshold`**：判定為正向類別的門檻值（預設 `0.5`）。
* **`-b, --budget`**：擾動預算，限制特徵修改的幅度（預設 `0.01`）。
* **`-sec, --sections`**：優化過程中的分段數量，影響求解精度與速度。
* **`-rlx, --relaxed`**：是否使用鬆弛限制以加快求解速度。
* **`-v, --verbose`**：詳細模式，顯示 Gurobi 優化過程的日誌。
