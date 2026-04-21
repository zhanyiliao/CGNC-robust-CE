這是一份統一風格後的 README 說明文件。我移除了一些口語化的修飾與表情符號，改採用更為技術導向、結構嚴謹的標題與條列方式，使其符合學術或專業開源專案的調性。

---

## 專案執行流程 (Execution Workflow)

本專案分為三個主要階段：資料預處理、模型結構學習與參數擬合、以及反事實解釋求解。

### 第一階段：資料集切分與標準化 (Data Splitting)

使用 `split_dataset.py` 處理 `datasets/` 目錄下的原始 CSV 資料。此腳本會自動進行特徵標準化（Standard Scaling）並確保分類標籤的分層抽樣（Stratified Split）。

#### 1. 執行指令
```bash
python split_dataset.py [dataset_name] [--test_size TEST_SIZE] [--random_state SEED]
```

#### 2. 參數說明
* **dataset (位置參數)**：指定欲使用的資料集，可選項為 `banknote`, `diabetes`, `ionosphere`。
* **--test_size**：測試集所佔比例，預設值為 `0.1`。
* **--random_state**：隨機數種子，用於確保實驗可重複性。若未指定則由系統隨機產生。

#### 3. 輸出結果
程式將於 `splits/` 目錄下建立以時間戳記命名的子資料夾，內容包含：
* `train.csv` 與 `test.csv`：標準化後的資料集。
* `scaler.pkl`：保存的 Scikit-learn Scaler 物件。
* `meta.ini`：紀錄目標欄位名稱與切分參數的配置檔。

---

### 第二階段：模型訓練與結構學習 (Model Training)

使用 `generate_model.py` 訓練 **Conditional Gaussian Network (CGN)** 模型。系統將根據指定的結構類型學習特徵間的依賴關係，並計算各節點在不同類別下的迴歸參數。

#### 1. 執行指令
```bash
python generate_model.py [source_dir] --structure [NB|TAN|BAN] [options]
```

#### 2. 參數說明
* **source_dir**：第一階段產生的資料切分目錄路徑。
* **-s, --structure**：指定圖形結構類型：
    * `NB` (Naive Bayes)：特徵間彼此獨立。
    * `TAN` (Tree Augmented Naive Bayes)：基於互資訊（Mutual Information）的最大生成樹結構。
    * `BAN` (Bayesian Augmented Naive Bayes)：利用 NOTEARS 演算法學習的有向無環圖（DAG）。
* **-k, --max-parents**：僅適用於 `BAN`，限制每個節點的最大父節點數量。
* **-o, --output_dir**：JSON 模型檔輸出目錄，預設為 `cgn_configs/`。

#### 3. 輸出成果
生成的 JSON 檔案包含模型的所有權重、截距與標準差，作為後續反事實求解的依據。

---

### 第三階段：反事實解釋生成 (Counterfactual Explanation)

使用 `main.py` 針對預測結果為負向（Label 0）的樣本進行求解。利用數學優化方法，在滿足預算限制的前提下，尋找能使預測翻轉為正向（Label 1）的最小特徵擾動。

#### 1. 執行指令
```bash
python main.py [config_path] [options]
```

#### 2. 參數說明
* **config_path**：第二階段產生的模型 JSON 檔案路徑。
* **-th, --threshold**：判定為正向類別的決策門檻，預設為 `0.5`。
* **-b, --budget**：擾動預算（L2 Norm 限制），預設為 `0.01`。
* **-sec, --sections**：分段線性近似的區間數量，預設為 `20`。
* **-rlx, --relaxed**：啟用鬆弛限制以加速優化求解。
* **-v, --verbose**：顯示 Gurobi 優化器詳細求解進度。

#### 3. 技術實作說明
* **樣本篩選**：系統會自動從測試集中提取預測機率低於門檻值的樣本進行實驗。
* **強健性約束**：搜尋範圍受限於訓練集特徵的第 5 至 第 95 百分位數區間。
* **數學優化**：核心求解器基於 Gurobi 建立，需確保存取權限（如 `gurobi.lic`）已正確配置。
