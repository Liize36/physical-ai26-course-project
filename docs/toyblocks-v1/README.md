# toyblocks-v1 資料集報告

Toy Blocks Collection（`HCIS-ToyBlocksCollection-SingleArm-v0`，Entry level）的第一版正式訓練資料：用 scripted state machine 在 Isaac Sim 裡錄的 LeRobot v3 資料集。這份文件說明**資料怎麼來的、為什麼這樣設計、裡面有哪些類別、做過哪些檢查**，給負責訓練和 rollout 的組員，以及寫課程報告時引用。

| | |
|---|---|
| Hugging Face | <https://huggingface.co/datasets/lee3636/toyblocks-v1>（公開，tag `v3.0`，revision `057690a2df13b069aa5a80a922fe4f366503fe5b`） |
| 程式版本 | commit `09a5440`（本 repo `main`），也寫在資料集的 `collection_logs/code_version.txt` |
| 錄製 | 2026-12-15，GlowsAI NVIDIA L40S 48 GB，Isaac Sim 5.1 / Isaac Lab 2.3.2，LeRobot 0.4.4 |
| 規模 | **334 個成功 episode**、807,195 幀（60 fps，共 3.74 小時）、5.49 GB |
| 收集設定 | profile `v1_mix_perturb`（322 個）＋ 補洞用的 `fill_v1_mix_perturb`（12 個，同樣的 state machine 設定） |
| 檢查 | `verify.sh` 4 個 spec 全部達成；`check_trainable.py` 全部 OK（含 50 步 `lerobot-train`） |

本資料夾：

- `README.md`：本報告
- `episodes.csv`：每個 episode 的類別（scenario、用語、profile、seed、子資料集、積木起點、燈光），見[第 4 節](#4-資料集有分類嗎episodescsv)
- `figures/`：`dataset_report.py` 和 `verify.sh` 產生的圖

---

## 1. 資料集裡有什麼

每一幀的欄位（LeRobot v3，`robot_type = franka_panda`）：

| 欄位 | 形狀 | 內容 | policy 會用到？ |
|---|---|---|---|
| `observation.images.front` | 480×640×3 影片（AV1） | 前方固定相機 | ✅ 輸入 |
| `observation.images.wrist` | 480×640×3 影片（AV1） | 手腕相機 | ✅ 輸入 |
| `observation.state` | 9 | 7 個手臂關節角 ＋ 2 個夾爪指節位置 | ✅ 輸入 |
| `action` | 8 | 7 個手臂關節的**絕對**目標角 ＋ 夾爪指令（+1 開、−1 關） | ✅ 輸出 |
| `task` | 文字 | 兩種指令之一（見下） | ✅（語言條件 policy） |
| `object_position.<block>` | 3 | 該積木的**起點**（env 座標），整個 episode 不變 | ❌ 只用來驗證/分析 |
| `lighting.rect_light` | 2 | 燈光強度、色溫（K） | ❌ |
| `object_color.<block>` | 3 | 積木顏色 RGB | ❌ |

`check_trainable.py` 確認 policy 看到的輸入**剛好**是 `observation.state` 和兩個相機（跟 `scripts/rollout.py` 評估時餵的一樣），驗證用的欄位不會混進 policy 輸入。

兩種指令（同一份資料裡混用，對應 spec `object_property.ttl`）：

| 用語 | 指令 | episode 數 |
|---|---|---|
| name | `pick up the bridge, the cylinder and the triangle and place them into the storage box.` | 186 |
| color | `pick up the green object, the blue object and the red object and place them into the storage box.` | 148 |

**每個 episode 都是成功的完整示範**：三個積木（綠 bridge → 藍 cylinder → 紅 triangle，順序固定）全部放進收納盒。長度 39.6–40.4 秒（2376–2425 幀）。

> 擾動示範的 `action`：在被推偏的那 0.5–1 秒，實際執行的是「被推過的動作」，但 `action` 欄記的是 state machine **往正確目標**的動作（修正動作）。所以資料教的是「偏掉了要怎麼拉回來」，而不是「怎麼被推偏」。

![每個 episode 開始與結束時兩台相機的畫面](figures/frames.png)

*抽樣 8 個 episode 的第一幀和最後一幀：最後一幀三個積木都在盒子裡；燈光每個 episode 不同。*

---

## 2. 怎麼收集的

### 2.1 示範從哪來：scripted state machine

`packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py` 用逆運動學（DLS IK）算關節目標，依序抓綠、藍、紅三個積木。每個積木 7 個階段（數字是固定時長，60 Hz 的步數）：

| 階段 | hover | approach | grasp | lift | move above box | lower | release / retreat |
|---|---|---|---|---|---|---|---|
| 步數 | 250 | 100 | 30 | 100 | 250 | 50 | 30 |

三個積木共 2430 步（40.5 秒）。`v1_mix_perturb` 另外開了兩個選項（設計文件 §3.4、§3.5）：

- **adaptive phases**：hover（第 2、3 塊）、approach、move above box、lower 這四個「移動」階段，手到位（1 cm、0.1 rad 內、速度 < 3 cm/s，連續 5 步，所有平行 env 都要成立）就提早結束。
- **pushes（擾動示範）**：移動階段有 50% 機率被推偏最多 1.5 cm、持續 30–60 步（0.5–1 秒），然後 state machine 自己修正回來。

### 2.2 什麼叫「成功」、什麼會被錄進去

成功判定 = **課程評估的同一個條件**（`eval/toy_blocks_collection_eval.py` 的 `toys_in_box`）：三個積木的位置換到盒子座標系後，x ∈ (−0.1425, 0.1332)、y ∈ (−0.0959, 0.0932)、z ∈ (0, 0.11) m。錄製時再把四面牆和上緣各內縮 0.5 cm（盒底不縮，見 [3.5](#35-開錄前修掉的兩個問題)），所以**資料集裡每個 episode 用評估的標準一定也算成功**。

**只有成功的嘗試會被存進資料集**；失敗的嘗試只留在 `collection_logs/attempts_*.jsonl`（統計成功率、分析失敗位置用）。

### 2.3 隨機化：每個 episode 不一樣的地方（profile `v1_mix_perturb`）

| 項目 | 設定 | 為什麼 |
|---|---|---|
| 積木起點 | 50% `eval_dense`：公開評估位置 ±6 cm；50% `broad`：整個手臂可及的桌面範圍（三個積木中心至少相距 8 cm） | 評估會出現的位置要夠密，其他位置也要有，policy 才不會只會一種擺法 |
| 燈光 | 強度 2000–9000、色溫 2700–7000 K | 評估用 2500–8000 / 3000–6500 K；錄製範圍刻意比評估寬一點，評估範圍的邊緣也有足夠例子 |
| 指令用語 | name / color 各 50% | 評估可能用任一種說法 |

### 2.4 收集過程（時間線）

1. **環境與測試**：安裝、單元測試（17 passed）。
2. **smoke test → 修 bug**：第一次只有 25% 成功，查出兩個原因並修掉（[3.5](#35-開錄前修掉的兩個問題)），之後約 75–80%。
3. **pilot（不錄資料）**：四個 profile 各跑一段，依指南第 7 節決策表選出 `v1_mix_perturb`（[3.1](#31-為什麼用-v1_mix_perturbpilot-與決策表)）。
4. **錄製速度測試**：發現瓶頸是影片編碼，改成 4 個行程平行錄製再合併（[3.4](#34-為什麼用-4-個行程平行錄製再合併)），先用小資料集驗證合併結果和原始資料一模一樣。
5. **正式收集**：每個行程錄到自己的子資料集 `toyblocks-v1-p1` … `p4`（各 8 個平行 env），分段、每段新 seed：

| 段 | 時間 | 行程 × env | profile | seeds | 嘗試 | 成功 | 成功率 |
|---|---|---|---|---|---|---|---|
| 第 1 段 | 12:16–13:34 | 4 × 8 | v1_mix_perturb | 101–104 | 224 | 181 | 80.8% |
| 第 2 段 | 13:35–14:29 | 4 × 8 | v1_mix_perturb | 105–108 | 160 | 114 | 71.3% |
| 補足到 300 | 14:31–14:44 | 4 × 8 | v1_mix_perturb | 109–112 | 32 | 27 | 84.4% |
| 補洞 | 14:46–14:56 | 2 × 8 | fill_v1_mix_perturb | 113–114 | 16 | 12 | 75.0% |
| **合計** | **2 小時 40 分** | | | 14 個 session | **432** | **334** | **77.3%** |

6. **補洞**：合併後 `verify.sh` 顯示紅色積木在 broad 區有 2 個格子不夠，用 `dataset_report.py` 產生的補洞 profile 專門補那兩格（[3.6](#36-補洞為什麼要改用-v1_mix_perturb-當基礎)）。
7. **合併 → 檢查 → 上傳**：`scripts/toy_blocks/merge_datasets.py` 合併成 `toyblocks-v1`，跑完第 5 節的所有檢查後上傳。

---

## 3. 為什麼這樣設計

### 3.1 為什麼用 `v1_mix_perturb`：pilot 與決策表

四個 profile 各跑一段 pilot（不錄資料、每次不同 seed）：

| profile | 嘗試 | 成功率 | broad | eval_dense |
|---|---|---|---|---|
| none（課程原始設定） | 20 | 70.0% | — | — |
| v1_mix | 52 | 76.9% | 68.2% | 83.3% |
| v1_mix_adaptive | 40 | 72.5% | 65.4% | 85.7% |
| v1_mix_perturb | 44 | 70.5% | 63.0% | 82.4% |

依指南第 7 節的決策表：

| 看什麼 | 結果 | 判斷 |
|---|---|---|
| `v1_mix` 的 broad 成功率 | 68.2% | 不是「明顯低（< 50%）」，照計畫，不用縮小 broad 範圍 |
| adaptive vs v1_mix | 差 4.4 個百分點（< 5） | 用 adaptive |
| perturb vs adaptive | 差 2.0 個百分點（< 10） | **正式收集用 perturb** |

（每組只有 40–50 次嘗試，成功率誤差約 ±13 個百分點；正式收集時 432 次的成功率 77.3% 也比 pilot 的 70.5% 高，沒有「擾動讓成功率掉太多」的問題。）

### 3.2 為什麼要擾動示範（perturb）

完美路線的 scripted 示範有個已知問題：policy 執行時一定會有小誤差，但資料裡從來沒有「偏掉之後怎麼修正」的例子，於是 policy 偏 1–2 cm 就不知道怎麼辦（典型症狀：夾子在積木旁邊合起來，然後空手繼續）。擾動示範（DART 類的方法）在移動時把手推偏、記錄「拉回正確位置」的動作，直接補上這種例子。代價只是被推偏而失敗的嘗試不會被錄進去，多花一點錄製時間。

### 3.3 adaptive 開著，但效果很小（附診斷）

adaptive 的目的是去掉「手臂停著不動」的畫面（同一個畫面有時接「等」、有時接「走」，會教 policy 猶豫）。但實測 episode 只縮短約 1–2%（固定時長是 2430 步；pilot 4 env 平均 2405 步、正式收集 8 env 平均 2422 步、單一 env 測試 2372 步）。診斷結果（每 10 步印出位置誤差、姿態誤差、速度）：

- 手臂移動速度被限制在約 **0.13 m/s**：每步位移上限 `_MAX_CARTESIAN_DELTA` = 1.8 cm，加上關節 PD（stiffness 80 / damping 10），穩態速度 ≈ 0.018 × 80/10 ≈ 0.14 m/s。
- 第 2、3 塊的 hover 和 move above box 要移動 0.41–0.56 m，大約 190–250 步才到位，幾乎沒有「到了之後停著」的時間可以縮；approach（0.28 m，100 步）和 lower（0.25 m，50 步）甚至結束時還沒到目標。
- 所以 adaptive 邏輯本身沒錯，只是沒什麼可縮。`dataset_report.py` 也確認靜止畫面只佔 **6.6%**（≥ 0.5 秒的停頓 5.5%），停頓問題本來就不嚴重。

結論是不改程式（要讓 adaptive 有效得先把手臂調快，會改變示範動作），adaptive 照 profile 開著，沒有壞處。

### 3.4 為什麼用 4 個行程平行錄製再合併

錄製時每個成功 episode 要把兩台相機的 PNG 編成 AV1 影片，**一次編一個、大約 70 秒，而且編碼時模擬是停下來的**。單一行程（16 env）實測 22 分鐘錄 16 個 = 每小時 43 個，其中約 85% 時間在編碼；照這個速度錄 300 個要 7 小時以上，而 CPU 大半時間是閒的。

改成 4 個行程（各 8 env）同時錄、各自寫自己的子資料集：測試時 14 分鐘錄 28 個（≈ 每小時 120 個），正式第 1 段每小時約 139 個，整份資料 2 小時 40 分鐘完成。正式收集時 CPU 平均約 76%、RAM 最低還剩 46 GB、硬碟最低還剩 89 GB，沒有逼到極限。滿載只會變慢，不會改變資料內容（模擬是固定步數，編碼是事後從存好的圖片做）。

合併用 `scripts/toy_blocks/merge_datasets.py`（包 LeRobot 內建的 `merge_datasets`：parquet 串接、影片 stream copy，**不重新編碼**）。驗證方式：

- 合併後每個 episode 抽頭、中、尾 3 幀，**所有欄位**（兩個相機的像素、state、action、驗證欄位、task）跟原本的子資料集逐一比對：1002 幀、0 個不一致。
- `check_trainable.py`、`verify.sh` 都直接在合併後的資料集上跑。

### 3.5 開錄前修掉的兩個問題

第一次 smoke test 只有 25% 成功。查出兩個原因（commit `09a5440`）：

1. **成功判定在盒底多扣了 margin**。錄製用的成功判定比評估多內縮 0.5 cm（安全邊際），但連 z 的下限（盒底）也內縮了。三角形放在盒底時，它的中心只比盒子原點高 0.0049–0.0050 m，剛好卡在 0.005 的邊界上，正確放好的三角形會被隨機判失敗。修正：只在四面牆和上緣內縮，盒底不縮。
2. **綠色 bridge 夾取時被轉出夾爪**。夾取角度有 ±0.15 rad 的隨機抖動；實測 128 次夾取：總角度在 0.295–0.461 rad 之間時 48 次成功 42 次，但在 0.378 ± 0.15 的兩端（0.228：3/8、0.495：5/8）夾爪合起來時會把積木轉出去。修正：綠色積木的抖動縮成 ±0.08 rad（其他積木不變）。

修正後同一個 seed 從 2/8 變 4/8，32 次的診斷是 78%，並確認 state machine 的判定和評估的判定在每次嘗試都一致。

### 3.6 補洞為什麼要改用 `v1_mix_perturb` 當基礎

`dataset_report.py` 產生補洞 profile 時，預設以 `v1_mix.json` 為基礎，會把 adaptive 和擾動都**關掉**。直接照指南 8.3 的指令跑，補進來的 episode 就跟其他 episode 不是同一種示範。所以改用 `--fill-base collection_profiles/toy_blocks/v1_mix_perturb.json` 產生（存成 `fill_v1_mix_perturb.json`，已在資料集的 `collection_logs/`），state machine 設定完全相同，只是把紅色積木指定放在缺的兩個 broad 格子。

---

## 4. 資料集有分類嗎？（`episodes.csv`）

資料集本身是一份（`lee3636/toyblocks-v1`），沒有切成多個資料集；但每個 episode 都可以歸到下面幾種類別，`episodes.csv` 一行一個 episode（`episode_index` 對應資料集的 episode 編號；由起點位置和 attempt log 一一配對，334 個全部對上）：

| 分類 | 欄位 | 數量 |
|---|---|---|
| 收集 profile | `profile` | `v1_mix_perturb` 322、`fill_v1_mix_perturb` 12 |
| 積木起點 scenario | `scenario` | `eval_dense` 175、`broad` 147、補洞 `red_block_object_pose_broad_c1_1` 4、`red_block_object_pose_broad_c4_1` 8 |
| 指令用語 | `reference_form`、`task` | name 186、color 148 |
| 子資料集 / seed | `sub_dataset`、`seed`、`attempt_log` | p1 89（episode 0–88）、p2 67（89–155）、p3 96（156–251）、p4 82（252–333） |
| 積木起點 | `green_x` … `red_y` | env 座標（m） |
| 燈光 | `light_intensity`、`light_color_temp_K` | 見 5.2 的格子分布 |

注意：

- episode 的順序是**按子資料集排的**（p1 → p4），每個子資料集內按錄製時間。四個子資料集是同一個分布，但補洞的 12 個集中在 episode 82–88 和 247–251。
- 做學習曲線（指南第 10 節：1/3、2/3、全部）時，建議**隨機抽**而不是取前面幾個，例如：

```python
import csv, random
rows = list(csv.DictReader(open("docs/toyblocks-v1/episodes.csv")))
ids = [int(r["episode_index"]) for r in rows]
random.Random(0).shuffle(ids)                    # 固定 seed，1/3 ⊂ 2/3 ⊂ 全部
third, two_thirds = sorted(ids[: len(ids) // 3]), sorted(ids[: 2 * len(ids) // 3])
eval_dense = [int(r["episode_index"]) for r in rows if r["scenario"] == "eval_dense"]
print(third)  # 貼到 lerobot-train --dataset.episodes='[...]'
```

- `scenario` 是「抽起點用的區域」，不是「起點有沒有在評估範圍內」：broad 也可能剛好落在評估附近。要看實際位置用 `green_x` 等欄位（或 5.2 的統計）。

---

## 5. 品質檢查

### 5.1 能不能 train（`check_trainable.py`）

全部 OK：fps 60；334 episodes / 807,195 frames；policy 輸入剛好是兩個相機 ＋ 9 維 state、輸出 8 維 action；action、state、影像都有正規化統計；episode 長度 39.6–40.4 s；抽第一、中間、最後一個 episode 解碼（形狀、數值、指令文字都正常）；50 步 `lerobot-train`（ACT）17 秒跑完。

### 5.2 涵蓋夠不夠（`verify.sh`、`dataset_report.py`）

| spec | 範圍 | 要求 | 結果 |
|---|---|---|---|
| `object_pose.ttl` | 評估位置 ±6 cm，4×4 格 | 每格 ≥ 3 | 三個積木都 16/16 格 ✅ |
| `object_pose_broad.ttl` | broad 區，5×5 格 | 每格 ≥ 2 | 三個積木都 25/25 格 ✅ |
| `image_augmentation.ttl` | 評估燈光範圍，3×3 格 | 每格 ≥ 8 | 9/9 格（16–29 個）✅ |
| `object_property.ttl` | 6 種說法 | 每種 ≥ 30 | name 186、color 148 ✅ |

其他數字：

- 起點三個積木**都**在評估範圍內的 episode：223/334；積木起點在公開評估 ±3 cm 方格內的：綠 48、藍 46、紅 47。
- 靜止畫面平均 6.6%／episode（≥ 0.5 秒的停頓 5.5%）。

![積木起點分布](figures/positions.png)

*積木起點：虛線框是公開評估的 ±3 cm，實線框是 `object_pose` spec 的範圍，點線框是 broad 範圍。*

![燈光分布](figures/lighting.png)

![spec 格子熱圖：綠色積木（評估區）](figures/object_pose__green_block.png)

（其他積木和 broad 區的熱圖：`figures/object_pose__*.png`、`figures/object_pose_broad__*.png`、`figures/image_augmentation__rect_light.png`。）

### 5.3 失敗分析（所有 432 次嘗試）

![每次嘗試的起點：成功（藍）與失敗（橘）](figures/attempts.png)

- 依 scenario：broad 77.8%、eval_dense 77.1%；依用語：color 75.1%、name 79.1%。正式收集時失敗沒有明顯集中在某一區（pilot 時 broad 偏低，正式量大之後差距消失）。
- 98 次失敗中 90 次是「跑完全程但積木沒全進盒子」。開錄前的診斷（32 次嘗試、逐一看每個積木和相機畫面）7 次失敗裡 6 次是**綠色 bridge 在夾爪合起時滑掉或轉出去**，1 次是紅色三角形。
- 另外 8 次是同一輪：有一個 env 的積木掉到地上，`generate.py` 的設計是這時整輪（8 個 env）一起放棄。全部約 100 輪只發生這一次。
- 失敗的嘗試不會被錄進去，所以只影響錄製時間，不影響資料品質。

### 5.4 合併與上傳的完整性

- 合併：1002 幀逐欄比對，0 個不一致（[3.4](#34-為什麼用-4-個行程平行錄製再合併)）。
- 上傳：Hub 上 56 個檔案和本機逐一比對大小，全部一致（5.491 GB）；從 Hub 讀回 metadata 是 334 episodes、807,195 frames、tag `v3.0`。
- 目視：`frames.png` 抽樣 8 個 episode，最後一幀三個積木都在盒子裡。課程要求的「用眼睛看幾個 episode」可以用 [LeRobot visualizer](https://huggingface.co/spaces/lerobot/visualize_dataset?dataset=lee3636/toyblocks-v1&episode=0)。

---

## 6. 怎麼用（給組員）

```bash
# 直接從 Hub（建議固定 revision，之後若有 v2 也不會混到）
lerobot-train --dataset.repo_id=lee3636/toyblocks-v1 --dataset.revision=v3.0 --policy.type=diffusion ...

# 或先下載
hf download lee3636/toyblocks-v1 --repo-type dataset --revision 057690a2df13b069aa5a80a922fe4f366503fe5b \
    --local-dir datasets/lee3636/toyblocks-v1
lerobot-train --dataset.repo_id=lee3636/toyblocks-v1 --dataset.root=datasets/lee3636/toyblocks-v1 ...

# 只用部分 episode（例如第 4 節算出來的 1/3）
lerobot-train ... --dataset.episodes='[0, 5, 9, ...]'
```

評估一律用 `eval/` 底下的設定（`scripts/rollout.py`）。rollout 之後請把 `outputs/rollout/<時間>.jsonl` 交回來，用指南第 10 節的 `store.py compare` 找資料裡的弱區，做 `toyblocks-v2`。也請記下每個 episode 最後**盒子裡有幾個積木**（評估要三個都進才算成功，放進兩個和零個成功率一樣是 0）。

---

## 7. 已知限制與 v2 可以改的地方

1. **夾爪「邊下降邊閉合」**：approach 階段（100 步）結束時手還離目標 9–12 cm，所以夾爪是在下降途中合起來；lower 階段（50 步）也沒降到設計高度，積木實際上是從比設計高約 13–17 cm 的地方放開。這可能就是綠色 bridge 夾取失敗的原因。拉長 approach／lower（或提高手臂速度）可能提高成功率和示範品質，但會改變示範內容，要重跑 pilot，留給 v2。
2. **adaptive 幾乎沒作用**（[3.3](#33-adaptive-開著但效果很小附診斷)）：要有效得先改手臂速度，同上。
3. **一個 env 掉積木，整輪都放棄**（`scripts/datagen/generate.py` 的 `_any_object_fell`）：只浪費時間，可以改成只放棄那個 env。
4. **平行錄製的暫存檔衝突**：`generate.py` 啟動時會開 `./datasets/dataset.hdf5`，兩個行程同時啟動會搶檔案鎖而失敗；平行錄製時每個行程用 `-- --dataset_file <自己的路徑>`（`merge_datasets.py` 的說明有範例）。
5. **補洞 profile 預設基礎是 `v1_mix`**（[3.6](#36-補洞為什麼要改用-v1_mix_perturb-當基礎)）：用 perturb 收集時記得加 `--fill-base`。
6. **GUI 預設鏡頭沒對著手臂**：`toy_blocks_collection_env_cfg.py` 的 `viewer.eye/lookat` 是從 cup stacking 抄來的，`--gui` 時畫面只看到地板；在 Stage 面板選 `World/envs/env_0/Robot` 後在畫面上按 F 對焦。只影響看，不影響資料（資料用的是另外的相機）。

---

## 8. 重現

```bash
# 錄製（simulator 環境，tmux 裡）：4 個行程，每個行程一個子資料集、每段一個新 seed
bash scripts/toy_blocks/collect.sh --name toyblocks-v1-p1 --profile v1_mix_perturb --attempts 56 --num-envs 8 \
    --seed 101 -- --dataset_file ./outputs/collection/toyblocks-v1-p1/recorder_placeholder.hdf5
#   p2..p4 用 seed 102..104；第 2 段用 --attempts 40 與 seed 105..108；之後依缺額補（seed 109..112）

# 合併與檢查（general 環境）
source .venv/bin/activate
python scripts/toy_blocks/merge_datasets.py toyblocks-v1 toyblocks-v1-p1 toyblocks-v1-p2 toyblocks-v1-p3 toyblocks-v1-p4
bash scripts/toy_blocks/verify.sh toyblocks-v1
python scripts/toy_blocks/dataset_report.py toyblocks-v1 --frames 8 \
    --fill-base collection_profiles/toy_blocks/v1_mix_perturb.json   # 有缺格時產生同設定的補洞 profile
python scripts/toy_blocks/check_trainable.py toyblocks-v1 --train-steps 50
python scripts/toy_blocks/upload_dataset.py toyblocks-v1
```

每個 session 的 seed、profile、每次嘗試（含失敗）的起點、燈光、用語、結果，都在資料集的 `collection_logs/` 裡。
