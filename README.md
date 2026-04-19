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

## 📂 資料夾結構 (Data Directory)
執行前請確保您的資料目錄結構如下：
```text
.
├── dataset/
│   ├── BankNote_Authentication.csv
│   ├── diabetes.csv
│   └── ionosphere.csv
├── split_dataset.py
└── ...
```

---

## 📂 輸出結果

執行後，程式會在 splits/ 目錄下建立一個以「資料集名稱與時間戳記」命名的子資料夾（例如：splits/diabetes_20250101120000/），其中包含：

* train.csv: 標準化後的訓練集。
* test.csv: 標準化後的測試集。
* scaler.pkl: 保存的 StandardScaler 模型，供預測時對新資料進行同樣的轉換。
* meta.ini: 紀錄本次切分的參數（目標欄位、隨機種子等）。

