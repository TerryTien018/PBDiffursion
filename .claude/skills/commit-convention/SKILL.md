---
name: commit-convention
description: Git commit message 撰寫規範，確保提交訊息清晰、一致且具資訊性。
---

# Git Commit 訊息規範 (Git Commit Convention)

撰寫清晰、結構化的 commit message，使版本歷史易於理解與追蹤。

## 核心原則

1. **語言**: 使用**英文**撰寫 commit message
2. **格式**: 簡潔條列式，每項不超過 15 個英文字（約 3-5 個中文詞）
3. **焦點**: 描述「做了什麼」(What)，而非「如何做」(How)
4. **層級**: 列出大方向的重要功能，避免過度細節

## Commit Message 結構

### 基本格式

```
<Type>: <Subject>

<Body - Bullet Points>
- Feature 1
- Feature 2
- Feature 3
```

### Type 類型

- `feat`: 新功能
- `fix`: 錯誤修復
- `refactor`: 重構（不改變外部行為）
- `perf`: 效能優化
- `docs`: 文件更新
- `test`: 測試相關
- `chore`: 建置/工具/依賴更新
- `style`: 程式碼格式調整（不影響邏輯）

## 撰寫規範

### Subject 標題行
- **簡潔明確**: 50 字元內總結變更
- **現在式動詞**: 使用 "Add", "Fix", "Update", "Refactor"（不用 "Added", "Fixed"）
- **首字大寫**: "Add feature" 而非 "add feature"
- **無句號**: 標題結尾不加句號

### Body 內容
- **條列式**: 使用 `-` 或 `*` 列出重點
- **字數限制**: 每項不超過 15 個英文字
- **分類清楚**: 相關功能可分組
- **避免冗詞**: 去除 "the", "a", "an" 等不必要冠詞

### 範例對照

#### ✅ 好的 Commit Message

```
feat: Add OTC stock data support

Features:
- TPEx API integration
- Emerging stock filtering
- Independent rate limiting
- Network error handling
- Test file organization
```

#### ❌ 不好的 Commit Message

```
新增功能

- 新增了櫃買中心的 API 串接功能，可以抓取上櫃股票資料
- 增加了興櫃公司的過濾機制
- 把所有的測試檔案移到 tests 目錄下
```

問題：
1. 使用中文（應使用英文）
2. 描述過於冗長（每項超過 15 字）
3. 使用過去式（應使用現在式）

## 功能分類建議

### 高階功能類別
- **Data Source**: 新資料來源
- **API Integration**: API 串接
- **Error Handling**: 錯誤處理
- **Performance**: 效能優化
- **Data Quality**: 資料品質
- **Testing**: 測試相關
- **Documentation**: 文件更新
- **Configuration**: 設定管理

### 描述動詞建議
- `Add` - 新增功能
- `Implement` - 實作機制
- `Support` - 支援特性
- `Improve` - 改善功能
- `Fix` - 修復問題
- `Optimize` - 優化效能
- `Refactor` - 重構程式碼
- `Update` - 更新內容
- `Remove` - 移除功能
- `Enhance` - 增強功能

## 實際撰寫流程

### 步驟 1: 識別變更類型
檢視 `git status` 和 `git diff`，判斷主要變更類型：
- 新功能？→ `feat`
- 修 bug？→ `fix`
- 效能改善？→ `perf`
- 重構？→ `refactor`

### 步驟 2: 提煉核心功能
將所有變更歸納為 3-7 個高階功能點：
```
變更清單              →  核心功能
-------------------------
tpex_api.py (新增)   →  TPEx API integration
stock_list.py (改)   →  Emerging stock filtering
fetcher.py (改)      →  Network error handling
config.yaml (改)     →  Independent rate limiting
tests/ (整理)        →  Test file organization
```

### 步驟 3: 精簡描述
確保每項描述不超過 15 字：
```
✗ "Add support for fetching OTC stock data from TPEx" (10 words)
✓ "TPEx API integration" (3 words) ✓

✗ "Filter out emerging and pioneer stocks from OTC list" (10 words)
✓ "Emerging stock filtering" (3 words) ✓

✗ "Distinguish network errors from empty data responses" (8 words)
✓ "Network error handling" (3 words) ✓
```

### 步驟 4: 組合 Message
```bash
git commit -m "feat: Add OTC stock data support

Features:
- TPEx API integration
- Emerging stock filtering
- Independent rate limiting
- Network error handling
- Test file reorganization

Architecture:
- Year-partitioned storage
- Smart skip mechanism
- Price adjustment system"
```

## 多行 Commit 執行方式

### 方法 1: 使用互動式編輯器
```bash
git commit
# 在編輯器中撰寫多行訊息
```

### 方法 2: 使用 -m 多次
```bash
git commit -m "feat: Add OTC support" \
           -m "" \
           -m "Features:" \
           -m "- TPEx API integration" \
           -m "- Emerging stock filtering"
```

### 方法 3: 使用 heredoc (推薦)
```bash
git commit -F- <<EOF
feat: Add OTC stock data support

Features:
- TPEx API integration
- Emerging stock filtering
- Independent rate limiting
EOF
```

## 檢查清單

撰寫完 commit message 後，檢查：
- [ ] 使用英文撰寫
- [ ] Type 正確（feat/fix/refactor 等）
- [ ] Subject 在 50 字元內
- [ ] 使用現在式動詞
- [ ] 每項功能不超過 15 字
- [ ] 條列清楚且有邏輯分組
- [ ] 避免過度技術細節

## 總結

**好的 Commit Message**：
- 清楚說明做了什麼
- 簡潔有力，每項不超過 15 字
- 使用英文，便於國際協作
- 結構化，易於快速掃讀
- 聚焦高階功能，不糾結實作細節

**目標**: 讓任何人看到 commit history 就能快速理解專案演進過程。
