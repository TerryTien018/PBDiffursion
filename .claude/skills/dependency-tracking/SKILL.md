---
name: dependency-tracking
description: 強制 Agent 在安裝新套件後，立即更新 requirements.txt 或 environment.yml，以確保實驗的可重現性。
---

# 自動追蹤與鎖定依賴版本 (Dependency Tracking)

為了確保實驗結果的可重現性 (Reproducibility) 以及環境的移植性，Agent 在執行任何套件安裝指令後，**必須**同步更新專案的依賴清單檔案。

## 核心規則

1.  **禁止「射後不理」**：嚴禁執行 `pip install` 或 `conda install` 後不更新紀錄檔。
2.  **紀錄確切版本**：必須紀錄套件名稱與**當前安裝的版本號** (例如 `pandas==1.5.3`)，而非僅紀錄名稱。
3.  **立即同步**：安裝指令與更新清單指令應視為原子操作 (Atomic Operation)，建議串接執行。

## 執行策略

請根據專案使用的套件管理工具選擇對應的策略：

### 策略 A：使用 pip (產生 requirements.txt)

當使用 `pip` 安裝套件時，請在安裝成功後立即執行 `pip freeze` 覆寫 `requirements.txt`。

* **指令樣式**：
    ```bash
    pip install <package_name> && pip freeze > requirements.txt
    ```

### 策略 B：使用 Conda (產生 environment.yml)

若專案主要依賴 Conda 環境檔，請在安裝後導出完整環境設定。

* **指令樣式**：
    ```bash
    conda install <package_name> && conda env export > environment.yml
    ```
    *(注意：為了跨平台相容性，有時可使用 `conda env export --no-builds > environment.yml`)*

## 範例對照

### 錯誤操作 (僅安裝，未紀錄)

```bash
# Agent 僅安裝了套件，但 requirements.txt 內沒有紀錄，導致下次部署失敗
pip install torch
```

### 正確操作 (安裝並鎖定版本)

```bash
# Agent 安裝 matplotlib 並立即更新清單
pip install matplotlib && pip freeze > requirements.txt
```

### 進階操作 (手動添加特定版本)
如果使用者不希望使用 pip freeze 導出所有依賴，僅想記錄特定套件：

```bash
# 安裝並將特定版本寫入文件
pip install pandas==2.0.0
echo "pandas==2.0.0" >> requirements.txt
```

### 異常處理
- 檔案不存在：如果 requirements.txt 不存在，請直接建立。
- 衝突檢查：如果安裝導致依賴衝突，請優先解決衝突後再更新清單。