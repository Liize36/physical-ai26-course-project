# GlowsAI 上收集 Toy Blocks 資料：從開機到上傳 Hugging Face

這份教學只涵蓋 **Toy Blocks Collection（把三個積木放進盒子，entry 任務）** 的資料收集。
為什麼這樣設計（收哪些資料、多少、為什麼）寫在 [toy_blocks_collection_design.md](toy_blocks_collection_design.md)（英文，可直接給報告用）。

---

## 0. 總覽

**你要產出的東西**：一個 LeRobot v3 資料集，放在 Hugging Face（例如 `<你的帳號>/toyblocks-v1`），組員用一行指令就能下載訓練。

**整體流程**

| 步驟 | 做什麼 | 大約時間 |
|---|---|---|
| 1 | 本機把程式 push 到你的 fork | 5 分鐘 |
| 2–4 | 開 GlowsAI 實例、連線、第一次安裝 | 約 1 小時（`make install-sim` 要下載約 20 GB） |
| 5 | 冒煙測試（不錄資料，確認能跑） | 15 分鐘 |
| 6 | Pilot：比較三種設定的成功率與速度，決定正式用哪個 | 30–60 分鐘 |
| 7 | 正式錄第一輪（目標約 300 個成功 episode） | 幾小時（看 pilot 量到的速度） |
| 8 | 檢查覆蓋率、補洞 | 30 分鐘＋補錄時間 |
| 9 | 上傳 Hugging Face，通知組員 | 15 分鐘 |
| 10 | 拿組員的 rollout 結果，做下一版 | 之後 |

**這次新增的工具**（都在 repo 裡）

| 檔案 | 用途 | 在哪個環境跑 |
|---|---|---|
| `scripts/toy_blocks/collect.sh` | 錄資料（或 `--pilot` 只跑不錄），自動接續、記錄每次嘗試 | 自動進模擬器環境 |
| `scripts/toy_blocks/verify.sh` | 用 `my_specs/toy_blocks/` 的規格檢查資料覆蓋率 | 一般環境 |
| `scripts/toy_blocks/dataset_report.py` | 報告＋圖＋自動產生「補洞用 profile」 | 一般環境 |
| `scripts/toy_blocks/upload_dataset.py` | 檢查完整性後上傳 HF、打 `v3.0` tag、寫 dataset card | 一般環境 |
| `scripts/toy_blocks/attempt_stats.py` | 統計成功率（collect.sh 結束時會自動呼叫） | 都可以 |
| `collection_profiles/toy_blocks/*.json` | 收集設定：積木起始位置、燈光、指令用語 | — |
| `my_specs/toy_blocks/*.ttl` | 驗證規格（已填好） | — |

> 兩個 Python 環境：**模擬器環境** `.venv-sim`（錄資料，`collect.sh` 會自己啟用），**一般環境** `.venv`（`hf`、驗證、報告、上傳；用 `source .venv/bin/activate` 啟用）。

---

## 1. 本機：把程式推到你的 fork

在**這台電腦**（不是 GlowsAI）的 repo 資料夾：

```bash
git add collection_profiles my_specs scripts/toy_blocks tests/test_toy_blocks_collection.py \
        packages/simulator/src/simulator/datagen scripts/datagen/generate.py \
        packages/simulator/src/simulator/utils/episode_buffers.py docs/glowsai_toy_blocks_guide_zh.md \
        docs/toy_blocks_collection_design.md
git commit -m "Toy Blocks data collection: profiles, specs, collection/report/upload scripts"
git push origin main
```

只 push 到 `origin`（你的 fork `Liize36/physical-ai26-course-project`），不要 push 到課程的 HCIS-Lab repo。
資料集、`outputs/`、`stores/` 都在 `.gitignore` 裡，不會進 git；**token 也絕對不要 commit**。

---

## 2. 開 GlowsAI 實例

依你截圖的設定建立：

- GPU：**RTX 6000 Ada (48 GB)**，區域 TW-04，12 vCPU / 80 GB RAM / **100 GB 硬碟**
- 映像：**Isaac Sim 5.1.0 Isaac Lab 2.3.2**（`img-nlb95mqg`，VM，Ubuntu 24.04，Driver 580）
- 開機後在實例頁面找到 **SSH 連線資訊**（主機、port、帳號、密碼或金鑰）

費用約 0.72 credit/小時，閒置也在計費，不用時記得處理（見第 11 節）。

---

## 3. 連線（推薦 VS Code Remote-SSH）

1. VS Code 安裝擴充套件 **Remote - SSH**。
2. `F1` → `Remote-SSH: Connect to Host...` → 輸入 `ssh -p <port> <帳號>@<主機>`（照 GlowsAI 給的資訊）。
3. 連上後 `File → Open Folder` 開 repo 資料夾（第 4 節 clone 完之後）。
4. 終端機用 VS Code 內建的（`` Ctrl+` ``），它就是 GlowsAI 上的 shell。

**可以讓 Claude 在 GlowsAI 上幫你做嗎？可以。** 連上 Remote-SSH 後，在遠端的 VS Code 視窗裡安裝 / 啟用 Claude Code 擴充套件（它會裝在遠端），開 repo 資料夾後跟它說：

> 照 docs/glowsai_toy_blocks_guide_zh.md 幫我做第 4 節的安裝，長時間的指令放在 tmux 裡跑，做完告訴我結果。

注意兩件事：
- 長時間工作（`make install-sim`、錄資料）**一定要在 tmux 裡跑**，這樣 VS Code 斷線也不會中斷。Claude 可以用 `tmux new -d -s collect '...'` 啟動、用 `tail` 看 log。
- `hf auth login` 的 token 請**你自己**在終端機輸入，不要貼在聊天裡。

---

## 4. 第一次安裝（每台新實例做一次）

### 4.1 基本工具

```bash
conda deactivate 2>/dev/null; conda deactivate 2>/dev/null   # 映像預設可能開著 conda，先關掉，避免和 uv 打架
nvidia-smi                                                  # 應該看到 RTX 6000 Ada
df -h ~                                                     # 確認還有 > 60 GB 可用
sudo apt-get update && sudo apt-get install -y git tmux ffmpeg
```

### 4.2 下載你的 repo

```bash
cd ~
git clone https://github.com/Liize36/physical-ai26-course-project.git
cd physical-ai26-course-project
```

若 fork 是 private，GitHub 會要帳密：用 GitHub 的 Personal Access Token 當密碼（或在 GlowsAI 上設 SSH key）。

### 4.3 安裝兩個環境（放 tmux 裡）

```bash
tmux new -s setup
bash scripts/setup_brev_host.sh      # 補齊 Vulkan/EGL、libcuda 連結、uv、編譯工具；重複跑也安全
source ~/.bashrc                     # 讓剛裝的 uv 出現在 PATH
make install-gen                     # 一般環境 .venv
make install-sim                     # 模擬器環境 .venv-sim（下載約 20 GB，會跑很久）
```

（`Ctrl+b` 再按 `d` 可離開 tmux 讓它在背景跑；`tmux attach -t setup` 回來看。）

### 4.4 登入 Hugging Face、設定 HF_USER

```bash
source .venv/bin/activate
hf auth login                        # 貼上有 write 權限的 token（https://huggingface.co/settings/tokens）
echo 'export HF_USER=<你的HF帳號>' >> ~/.bashrc
source ~/.bashrc && echo $HF_USER
deactivate
```

### 4.5 （建議）確認程式沒問題

```bash
uv run --extra dev pytest tests/test_toy_blocks_collection.py tests/test_episode_buffers.py -q
```

這兩個是這次收集相關的測試（profile、規格、報告、上傳前的影像暫存處理）。
（`make test` 跑的是課程原本的測試清單；其中 `test_rollout_writes_log_after_each_reset` 在原始 repo 上就可能失敗，跟收集資料無關。）

---

## 5. tmux 速記

| 動作 | 指令 |
|---|---|
| 開新 session | `tmux new -s collect` |
| 離開但讓它繼續跑 | `Ctrl+b` 然後 `d` |
| 回到 session | `tmux attach -t collect` |
| 列出 session | `tmux ls` |
| 捲動看輸出 | `Ctrl+b` 然後 `[`，`q` 離開 |

**錄資料時要停下來：只按一次 `Ctrl+C`，然後等它自己結束。** 程式會先把資料集檔案寫完整；直接關 tmux、`kill -9` 或連按會讓資料集壞掉。

---

## 6. 冒煙測試（不錄資料）

```bash
tmux new -s collect
cd ~/physical-ai26-course-project
bash scripts/toy_blocks/collect.sh --pilot --profile v1_mix --attempts 8 --seed 1
```

第一次啟動 Isaac Sim 會編譯 shader，可能要好幾分鐘沒有動靜，正常。成功的話最後會印出：

```
Attempts 8, successes 7, success rate 87.5%
Wall time ... -> xx.x successful episodes per hour
By scenario: ...
```

log 在 `outputs/collection/pilot_v1_mix/`（`run_*.log` 是完整輸出，`attempts_*.jsonl` 是每次嘗試的紀錄）。
卡住或報錯 → 看第 12 節。

想用眼睛看機器手臂在做什麼：在 GlowsAI 的 VNC 桌面開終端機，加 `--gui` 跑（`--attempts 4`）。

---

## 7. Pilot：決定正式用哪個設定

三種設定各跑一小段（都不錄資料），**每次換不同 seed**：

```bash
bash scripts/toy_blocks/collect.sh --pilot --profile none            --attempts 20 --seed 11   # 課程原始設定（基準）
bash scripts/toy_blocks/collect.sh --pilot --profile v1_mix          --attempts 40 --seed 12
bash scripts/toy_blocks/collect.sh --pilot --profile v1_mix_adaptive --attempts 40 --seed 13
```

各自結束時會印成功率。也可以之後一起比：

```bash
python3 scripts/toy_blocks/attempt_stats.py outputs/collection/pilot_v1_mix/attempts_*.jsonl
python3 scripts/toy_blocks/attempt_stats.py outputs/collection/pilot_v1_mix_adaptive/attempts_*.jsonl
```

**怎麼決定**

| 看什麼 | 判斷 |
|---|---|
| `v1_mix` 的 `broad` 成功率 | ≥ 70%：照計畫。明顯低（< 50%）：看 `dataset_report.py` 的 attempts.png 哪裡失敗，把 `v1_mix.json` 的 broad 範圍縮小一點 |
| `v1_mix_adaptive` vs `v1_mix` | 成功率差不到 5 個百分點 → 用 **adaptive**（episode 較短、少「手臂停著不動」的畫面，對訓練較好、也錄得較快） |
| `successful episodes per hour` | 用來估第 8 節要錄多久 |
| `--num-envs` | 預設 4。想試 8：`--num-envs 8` 再跑一次 pilot，比 *successful episodes per hour* |

---

## 8. 正式收集第一輪

### 8.1 錄資料

目標約 **300 個成功 episode**。分成幾段跑（每段一個新 seed），中途出事只損失一段：

```bash
tmux new -s collect      # 或 tmux attach -t collect
bash scripts/toy_blocks/collect.sh --name toyblocks-v1 --profile v1_mix_adaptive --attempts 120 --seed 101
bash scripts/toy_blocks/collect.sh --name toyblocks-v1 --profile v1_mix_adaptive --attempts 120 --seed 102
bash scripts/toy_blocks/collect.sh --name toyblocks-v1 --profile v1_mix_adaptive --attempts 120 --seed 103
```

（pilot 決定不用 adaptive 的話就把 `v1_mix_adaptive` 換成 `v1_mix`。）

- 同一個 `--name` 第二次跑會**自動接續**同一個資料集；`--attempts` 是「這次新增的嘗試數」。
- **seed 每段都要不同**，否則會錄到一模一樣的積木位置。
- 資料集在 `datasets/$HF_USER/toyblocks-v1/`；每段結束會把嘗試紀錄和 profile 複製到資料集的 `collection_logs/`（會跟著上傳，組員知道資料怎麼來的）。

**建議**：第一段錄完（約 100 個 episode）就先上傳一個小版本給負責訓練的組員打通流程：

```bash
source .venv/bin/activate
python scripts/toy_blocks/upload_dataset.py toyblocks-v1 --repo-id $HF_USER/toyblocks-smoke
```

### 8.2 檢查

```bash
source .venv/bin/activate
bash scripts/toy_blocks/verify.sh toyblocks-v1
python scripts/toy_blocks/dataset_report.py toyblocks-v1 --frames 8
```

- `verify.sh`：用 4 個規格檢查。`NOT met` 表示有格子的 episode 不夠；`WARNING ... outside the required area/ranges` 是**正常的**（broad 位置和較寬的燈光本來就超出較窄的規格範圍）。熱圖在 `stores/toyblocks-v1/figures/`。
- `dataset_report.py`：輸出在 `outputs/dataset_report/toyblocks-v1/`，用 VS Code 直接點開 `report.md` 和 png：
  - `positions.png`：積木起點分佈，虛線框是公開評測的範圍
  - `lighting.png`：燈光分佈
  - `idle.png`：每個 episode 手臂「停著不動」的比例
  - `attempts.png`：所有嘗試（含失敗）在哪裡成功、哪裡失敗
  - `frames.png`：幾個 episode 的第一張/最後一張相機畫面（最後一張應該看到三個積木都在盒子裡）

### 8.3 補洞

如果有格子不夠，`dataset_report.py` 會寫出 `outputs/dataset_report/toyblocks-v1/fill_profile.json`，並在 `report.md` 最後印出要跑的指令，類似：

```bash
bash scripts/toy_blocks/collect.sh --name toyblocks-v1 \
    --profile outputs/dataset_report/toyblocks-v1/fill_profile.json --attempts 60 --seed 104
```

跑完再做一次 8.2，直到規格都達成（或差一兩格可以接受）。

---

## 9. 上傳 Hugging Face

```bash
source .venv/bin/activate
python scripts/toy_blocks/upload_dataset.py toyblocks-v1 --dry-run   # 先只檢查
python scripts/toy_blocks/upload_dataset.py toyblocks-v1
```

它會：檢查資料集完整（錄到一半被殺掉的會擋下來）→ 上傳（不含暫存的 PNG）→ 寫 dataset card → 打 `v3.0` tag（**LeRobot 沒有這個 tag 會讀不到 Hub 上的資料集**）→ 印出 commit id。

**傳給組員的訊息**（把 commit id 換成印出來的）：

```
資料集：https://huggingface.co/datasets/<HF帳號>/toyblocks-v1   （commit <id>）
訓練：lerobot-train --dataset.repo_id=<HF帳號>/toyblocks-v1 --policy.type=... 
本地下載：hf download <HF帳號>/toyblocks-v1 --repo-type dataset --revision <id> --local-dir datasets/<HF帳號>/toyblocks-v1
```

資料集預設是 public；用 `--private` 的話，組員要被加進你的 HF organization 或拿到權限才能下載。

**版本規則**：一個版本一個 repo（`toyblocks-v1`、`toyblocks-v2`…），不要把 v2 覆蓋到 v1，這樣用 v1 訓練的模型永遠可以重現。

---

## 10. 回饋循環：拿評估結果改進資料（課程主題）

負責 rollout 的組員跑完評估後，會有 `outputs/rollout/<時間>.jsonl`。拿到這個檔案（放到你的 GlowsAI 上任一位置）：

```bash
source .venv/bin/activate
python scripts/store.py compare --store stores/toyblocks-v1 \
    --spec my_specs/toy_blocks/*.ttl --rollout-log <rollout檔案>.jsonl
```

它會告訴你：policy 失敗的那些情況（積木位置、燈光、用語）在你的資料裡是不是本來就少。
做法：把失敗集中的區域寫進一個新的 profile（可以複製 `fill_profile.json` 的格式，或請 Claude 依 compare 的結果幫你寫），錄成 `toyblocks-v2`（`--name toyblocks-v2`，可以先用 `cp -r` 複製 v1 資料夾再接續錄，或整個重錄），再上傳給組員比較 v1 vs v2。這就是報告裡「learning from evaluation feedback」的那一段。

---

## 11. 關機前檢查清單

1. 資料集**已上傳** HF，且網頁上看得到 `v3.0` tag（Files → branches/tags）。
2. 若在 GlowsAI 上改了程式或 profile：`git add` / `git commit` / `git push origin main`（**不要**加 `datasets/`、`outputs/`、token）。
3. `outputs/dataset_report/` 的報告圖若要放進報告，先下載回本機（VS Code 檔案總管右鍵 Download）。
4. 再處理實例。**釋放（release）實例後硬碟內容會消失**；保留硬碟（快照/停機保留）通常要另外付費，請照 GlowsAI 的規則選擇。

---

## 12. 常見問題

| 狀況 | 原因 / 解法 |
|---|---|
| `ERROR_INCOMPATIBLE_DRIVER`、`Failed to create any GPU devices`、缺 `libGLU.so.1` | `bash scripts/setup_brev_host.sh` 後再跑 |
| 停在 mass warning、一個 CPU 100%、沒錯誤訊息 | `libcuda.so` 連結缺 → `bash scripts/setup_brev_host.sh` |
| `collect.sh: HF_USER is not set` | `export HF_USER=<帳號>`（或做 4.4 寫進 `~/.bashrc`） |
| `... exists but has no meta/info.json` | 上次在第一個 episode 前就停了，照訊息把資料夾改名移走 |
| `FileExistsError` | 同上 |
| `$'\r': command not found` | 檔案變成 Windows 換行：`sed -i 's/\r$//' scripts/toy_blocks/*.sh` |
| 成功率突然很低 | 看 `attempts_*.jsonl` / 報告的 *Failed attempts, where the state machine was*（例如 `blue_block:3` = 抓藍色圓柱的第 3 階段）；用 `--gui --pilot --attempts 4` 在 VNC 看實際動作 |
| `WARNING: N layout(s) could not keep the blocks apart` | profile 的範圍太小、積木擠不開，把範圍放大 |
| upload 說 `cannot be read` | 錄的時候被強制中止，那段資料壞了：用新名字重錄 |
| Ctrl+C 沒反應 | 另開終端機：`pkill -f scripts/datagen/generate.py`（還是不行才 `pkill -9`，資料集可能要重錄） |
| 硬碟快滿 | `df -h ~`；`datasets/*/images/` 下的暫存 PNG 可以刪（只在錄完後） |
| GUI 打不開（`GLFW initialization failed`） | 在 SSH 裡沒有螢幕；用 `--headless`（預設），或到 VNC 桌面的終端機跑 `--gui` |
