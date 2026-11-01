# 正式系統核心區（Graduated Modules）

本目錄只收錄**已通過 `docs/04_待驗證清單.md` 與 `docs/05_ROADMAP.md` 畢業條件**的正式模組。
未完成驗證的實驗腳本、訓練代碼與暫存報表請放在 `../pocs/` 對應的驗證沙盒中。

## 預計目錄結構（隨里程碑逐一畢業建立）

- `geometry/`（`v0.2-geometry`、`v0.3-shadow`）：`ipm.py`、`footprint.py`、`shadow.py`
- `core/`（`v0.4-latent`、`v0.6-perception`）：`detector.py`、`tracker.py`（含 `Occluded` 狀態）、`latent.py`
- `models/`（`v0.6-perception`）：`stgcn.py`、`head.py`
- `risk/`（`v0.5-risk`）：`state_machine.py`

