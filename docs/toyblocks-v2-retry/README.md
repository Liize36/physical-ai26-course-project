# toyblocks-v2-retry 資料集報告

Toy Blocks Collection（`HCIS-ToyBlocksCollection-SingleArm-v0`）的第二份訓練資料：每個 episode 都示範**一次夾空，然後張開、退開、重新對準、再夾一次**。

> **v2 要和 v1 一起訓練，不要單獨使用。** 這份資料的每個 episode 都有一次故意夾空，沒有「三個都一次夾成功」的例子；那些在 [`toyblocks-v1`](../toyblocks-v1/README.md) 裡。合併方法見[第 6 節](#6-怎麼用給組員)。

| | |
|---|---|
| Hugging Face | <https://huggingface.co/datasets/lee3636/toyblocks-v2-retry>（公開，tag `v3.0`，revision `4dada38c7d30c74c6377dbe10941d34603e3ed7e`） |
| 程式版本 | 第 1 段 `a889de8`、第 2 段 `0d3f419`（差別只有藍色的夾偏距離，見 [3.3](#33-第-1-段中途發現並修正的問題藍色圓柱滾走)），也寫在 `collection_logs/code_version.txt` |
| 錄製 | 2026-12-25，GlowsAI RTX 6000 Ada 48 GB，Isaac Sim 5.1 / Isaac Lab 2.3.2 |
| 規模 | **329 個成功 episode**、857,118 幀（60 fps，共 3.97 小時）、5.82 GB |
| 收集設定 | profile `v2_retry`（＝ `v1_mix_perturb` 加上重夾，`retry_prob` 1.0） |
| 檢查 | `verify.sh` 4 個 spec 全部達成；`check_trainable.py` 全部 OK（含 50 步 `lerobot-train`） |

本資料夾：`README.md`（本報告）、`episodes.csv`（每個 episode 的類別與起點）、`figures/`（圖）。

---

## 1. 為什麼要錄這份

GR00T（只用 v1 訓練 1 epoch）的評估裡，最常見的失敗是綠色積木：37 次失敗中有 23 次是碰到積木、沒夾起來，之後也沒有再試。v1 只收三個都一次成功的示範，資料裡從來沒有「夾空之後怎麼辦」，所以 policy 學不到。v2 補的就是這一段。

## 2. 重夾長什麼樣子

![綠色積木重夾的過程，以及夾爪開度和資料裡的夾爪動作](figures/retry_example.png)

*episode 36。上排前方相機、中排手腕相機；下圖藍線是手指實際開度，橘線是資料集記的夾爪動作。*

每一輪隨機抽一個積木（同一輪的 8 個平行環境相同），第一次故意夾偏：

1. 手降到正常夾取高度，但偏在積木旁邊，手指在旁邊閉合。
2. 抬起 0.5 秒後檢查：積木沒跟著升高、手指之間也沒東西。
3. 張開夾爪，退到積木目前位置上方，重新對準，再下去夾一次。
4. 之後照正常流程放進盒子，並完成其他積木。

| 積木 | 夾偏距離 |
|---|---|
| 綠 bridge | 3–4 cm |
| 藍 cylinder | 7–7.8 cm（seed 201–204 是 6–7 cm） |
| 紅 triangle | 4.8–6 cm |

**`action` 記的不是夾偏的動作。** 夾偏的那段，`action` 記的是細心的示範者會做的動作：下降和閉合時往真正的夾取點移動、夾爪保持張開；手指合空之後張開並退開。所以資料教的是「偏了就修正，夾空了就重來」，不會教 policy 在沒對準時閉合。329 個 episode 逐一檢查過：手指空手合起的影格，夾爪動作全部是「張開」；每個 episode 的「閉合」指令剛好 3 次，對應 3 次真正的夾取。

欄位、任務文字、燈光和積木起點的隨機方式都和 v1 相同，見 [v1 報告第 1、2 節](../toyblocks-v1/README.md#1-資料集裡有什麼)。設計細節見[設計文件 §3.6](../toy_blocks_collection_design.md)。

## 3. 怎麼收集的

### 3.1 pilot（不錄資料，seed 22，40 次）

| 版本 | 成功 | 夾空的比例 | 說明 |
|---|---|---|---|
| 第一版 | 25% | 37.5% | 夾偏距離太小，藍色 16 次全都還是夾到；退開高度太低，重新對準時會推到積木 |
| 調整夾偏距離與退開高度 | 77.5% | 100% | |
| 第二次下降改成手停住就閉合 | **80%** | **100%** | 正式錄製用這版。綠 16/16、藍 11/16、紅 5/8 |

### 3.2 正式收集

4 個行程平行錄，各 8 個環境，再合併（和 v1 相同）。

| 段 | 時間（UTC） | seeds | 嘗試 | 成功 | 成功率 |
|---|---|---|---|---|---|
| 第 1 段 | 07:48–08:53 | 201–204 | 192 | 121 | 63.0% |
| 第 2 段 | 08:44–10:18 | 205–208 | 256 | 208 | 81.3% |
| **合計** | **2 小時 30 分** | | **448** | **329** | **73.4%** |

每個行程錄完第 1 段就直接接第 2 段，所以兩段的時間有重疊。

### 3.3 第 1 段中途發現並修正的問題：藍色圓柱滾走

第 1 段有 5 輪整輪作廢（40 次），其中 4 輪是夾偏藍色的輪次：記錄軌跡重跑其中 1 輪，確認是藍色圓柱滾下桌；另外 3 輪停在藍色重夾或接著搬運的階段，推測原因相同。只要一個環境的積木掉到地上，`generate.py` 就會放棄同一輪的全部 8 個環境。

- **原因**：手有時會比設定的夾偏位置少走約 1 cm，手指碰到圓柱端面，圓柱就滾走。有記錄軌跡的 32 次藍色夾偏裡發生 7 次。pilot 只用一個 seed，沒有遇到滾下桌的情況。
- **修正**：藍色夾偏距離從 6–7 cm 改成 7–7.8 cm（commit `0d3f419`）。用出事的兩輪重跑驗證（當時的設定是 7–8 cm），成功數從 0/16 變成 12/16。
- **結果**：第 2 段沒有任何一輪作廢，藍色成功率從 35/88 升到 60/88。

第 1 段錄到的 121 個 episode 都是完整的成功示範，所以保留。

## 4. 內容分布（`episodes.csv`）

一行一個 episode，`episode_index` 對應資料集編號；329 個都和錄製紀錄一一對上。

| 分類 | 欄位 | 數量 |
|---|---|---|
| **重夾的積木** | `retry_block` | 綠 152、藍 95、紅 82 |
| 積木起點 | `scenario` | `eval_dense` 167、`broad` 162 |
| 指令用語 | `reference_form` | name 165、color 164 |
| 子資料集 | `sub_dataset` | p1 87（episode 0–86）、p2 85（87–171）、p3 76（172–247）、p4 81（248–328） |
| 程式版本 | `git_commit` | `a889de8` 121、`0d3f419` 208 |

episode 是按子資料集排的，只取一部分時請隨機抽，不要取前面幾個。

**重夾統計（全部 448 次嘗試）**

| 夾偏的積木 | 嘗試 | 真的夾空 | 錄到 | 成功率 |
|---|---|---|---|---|
| 綠 | 160 | 160 | 152 | 95.0% |
| 藍 | 176 | 175 | 95 | 54.0% |
| 紅 | 112 | 104 | 82 | 73.2% |

紅色少的 8 次是同一輪在輪到紅色之前就因為積木掉落而作廢，不是夾偏失敗。錄進資料集的 329 個 episode **全部**都有一次夾空和重夾。

## 5. 品質檢查

| 項目 | 結果 |
|---|---|
| `object_pose.ttl`（評估位置 ±6 cm，4×4 格，每格 ≥ 3） | 三個積木都 16/16 格 ✅ |
| `object_pose_broad.ttl`（整個桌面，5×5 格，每格 ≥ 2） | 三個積木都 25/25 格 ✅ |
| `image_augmentation.ttl`（燈光 3×3 格，每格 ≥ 8） | 9/9 格（17–30 個）✅ |
| `object_property.ttl`（6 種說法，每種 ≥ 30） | name 165、color 164 ✅ |
| `check_trainable.py --train-steps 50` | 全部 OK |
| 合併前後比對 | 857,118 列的 state、action 全部一致；抽 987 幀比對兩台相機的像素，全部一致 |
| episode 長度 | 42.5–44.6 秒（評估上限 60 秒） |
| 靜止畫面 | 平均 6.3%（v1 是 6.6%） |
| 上傳 | Hub 上 52 個檔案的大小都和本機一致，39 個大檔的 sha256 也一致 ✅ |

起點在公開評估 ±3 cm 方格內的 episode：綠 42、藍 50、紅 46。

![積木起點分布](figures/positions.png)

![燈光分布](figures/lighting.png)

![抽樣 8 個 episode 的第一幀和最後一幀](figures/frames.png)

其他圖：`figures/attempts.png`（成功與失敗的起點）、`figures/idle.png`、各 spec 的格子熱圖。

## 6. 怎麼用（給組員）

兩份資料的欄位、fps 和任務文字完全相同，可以合併成一份再訓練：

```bash
export HF_USER=lee3636
hf download lee3636/toyblocks-v1 --repo-type dataset --revision 057690a2df13b069aa5a80a922fe4f366503fe5b \
    --local-dir datasets/lee3636/toyblocks-v1
hf download lee3636/toyblocks-v2-retry --repo-type dataset --revision 4dada38c7d30c74c6377dbe10941d34603e3ed7e \
    --local-dir datasets/lee3636/toyblocks-v2-retry

python scripts/toy_blocks/merge_datasets.py toyblocks-v1v2 toyblocks-v1 toyblocks-v2-retry   # 663 個 episode
python scripts/toy_blocks/check_trainable.py toyblocks-v1v2 --train-steps 50
```

評估時建議：

- 名稱版和顏色版的指令**分開算成功率**。
- 除了成功率，也記「夾空之後有沒有再試」和「重夾有沒有成功」。這是 v2 想改善的行為，比整體成功率更早看得出效果。

## 7. 已知限制

1. **還沒有訓練結果**，v2 能改善多少要等評估才知道。
2. **每個積木只從固定一側夾偏**（積木較短的那側），因為另一側要偏更遠，會碰到旁邊的積木。重夾的動作本身和哪一側無關。
3. **綠色重夾最多、紅色最少**（152 比 82）。積木是隨機抽的，綠色成功率又最高。綠色也正好是評估時最常失敗的積木。
4. **藍色在桌面遠端（x > 3.53）仍可能滾走**：那裡接近手臂伸展的極限，修正後的兩輪驗證中，16 次有 2 次滾走，都在這個位置。評估的起點不在那裡。
5. **不能用 `action` 重播出夾偏的動作**：夾偏那段的 `action` 是修正動作，不是實際執行的動作。
6. **v2 不處理的失敗**：名稱版指令成功率偏低、藍色圓柱在放置過程中滾走、紅色完全沒碰到，都不是重夾示範能直接解決的。
7. 每個 episode 最多重夾一次，沒有連續夾空兩次的例子。
8. **積木真的被推走的例子很少**。從開頭到重夾閉合時，積木移動不到 0.5 cm 的有 262 集，0.5–1.7 cm 有 52 集，1.7 cm 以上只有 15 集（綠 5、藍 3、紅 7）。評估時綠色沒夾起來的 23 次，都是先被推開 1.7–4.4 cm。重夾是對準積木目前的位置，所以推走後該做的動作相同，但 policy 是否學得到要看評估；如果「夾空會再夾、推走後不會」，再補錄推走 2–4 cm 後重夾的例子。

## 8. 重現

```bash
# 錄製（tmux 裡；p2–p4 用 seed 202–204。第 2 段：--attempts 64，seed 205–208）
bash scripts/toy_blocks/collect.sh --name toyblocks-v2-retry-p1 --profile v2_retry --attempts 48 --num-envs 8 \
    --seed 201 -- --dataset_file ./outputs/collection/toyblocks-v2-retry-p1/recorder_placeholder.hdf5

# 合併與檢查（一般環境）
python scripts/toy_blocks/merge_datasets.py toyblocks-v2-retry toyblocks-v2-retry-p{1,2,3,4}
bash scripts/toy_blocks/verify.sh toyblocks-v2-retry
python scripts/toy_blocks/dataset_report.py toyblocks-v2-retry --frames 8 \
    --fill-base collection_profiles/toy_blocks/v2_retry.json
python scripts/toy_blocks/check_trainable.py toyblocks-v2-retry --train-steps 50
```

錄製時每個行程的暫存圖最多約 10 GB，4 個行程同時錄請預留 45 GB 以上的硬碟空間。
