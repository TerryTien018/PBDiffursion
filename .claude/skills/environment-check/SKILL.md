---
name: environment-check
description: 在執行 Python 程式碼或安裝套件前，強制檢查並確保在 WSL 的 conda PEDiffusion 環境中執行。
---

# WSL Conda 環境檢查與驗證 (WSL Conda Environment Check)

為了確保專案在正確且一致的環境中執行，Agent 在執行任何與 Python 相關的操作（如 `pip install`, `python main.py`）之前，必須嚴格遵守以下檢查流程。

## 核心規則

1.  **強制使用 WSL 環境**：所有 Python 相關操作必須在 WSL 中執行，不可在 Windows 原生環境執行。
2.  **強制使用 PEDiffusion 環境**：目標 conda 環境固定為 `PEDiffusion`，不使用 base 或其他環境。
3.  **指令串接**：由於 Shell Session 可能不連續，**必須**使用 `;` 將啟用環境與執行指令串接。
4.  **先檢查，後執行**：不能假設當前環境是正確的。

## 執行流程

在執行任何 Python 指令前，請依序執行以下步驟：

### 步驟 1：確認執行環境
* **目標環境**：WSL + Conda `PEDiffusion` 環境
* **固定配置**：無需詢問使用者，直接使用此配置

### 步驟 2：檢測當前環境
如需驗證當前環境，使用以下指令：

```bash
# 在 WSL 中檢查當前 conda 環境
echo $CONDA_DEFAULT_ENV
```

### 步驟 3：執行 Python 操作

**標準執行模式**：
所有 Python 相關指令必須使用以下格式在 WSL 中執行：

```bash
conda activate PEDiffusion ; <target_command>
```

**範例**：

```bash
# 執行 Python 腳本
conda activate PEDiffusion ; python run_fetch.py

# 安裝套件
conda activate PEDiffusion ; pip install numpy pandas

# 執行訓練
conda activate PEDiffusion ; python train.py

# 檢查 GPU
conda activate PEDiffusion ; python check_gpu_capacity.py
```

**重要提醒**：
- 在 WSL/Linux 環境中，使用 `;` 而非 `&&` 來串接命令
- 每次執行都必須包含 `conda activate PEDiffusion` 前綴，確保環境正確
- 不要在 Windows PowerShell 中執行 Python 命令，一律使用 WSL terminal
