# Aliengo+Z1 溶接デモ(Nav2 + MoveIt 2)概要設計

作成: 2026-12-04 / ステータス: ドラフト(未実装)

## 0. 背景とねらい

- これまで: Aliengo+Z1 をフルボディ RL ポリシー(pose / twist tracking, PPO)で訓練していた。
- 想定用途は溶接。脚は土台を固定し、作業はアーム単体で行う。溶接の経路は事前に決まっていて不確実性が小さい。
  RL より「計画 + 軌道追従」の古典スタックが向いている。
- 参考: ANYmal + Duatic アーム(`doc/papers/Task-Oriented_Robot-Human_Handovers_on_Legged_Manipulators.md`)。
  脚は RL、アームは MoveIt、という分担。
- **今回の主目的: MoveIt 2 でアームを動かしてみること**。ただ動かすだけでなく、溶接っぽいことをさせる。
  実機デプロイは今は考えない(2026-12-04)。

## 1. デモの絵

```
環境(倉庫)に Aliengo+Z1 を置く
 └→ ランダムな場所に溶接ワーク(台 + 継ぎ目)を出す
     └→ Nav2 でワークの前(アプローチ姿勢)まで歩く        [WALK: 歩行ポリシー]
         └→ 止まって土台を固定                              [WORK]
             └→ アームを展開 → トーチを継ぎ目の始点へ → 継ぎ目をなぞる(ビードを描画)
                 └→ 退避 → 折り畳み → 固定解除 → 次のワークへ
```

合格ライン(検証段階): **TCP の経路誤差 1 cm 以下**(2026-12-04 決定。実運用はサブ mm だが今回は対象外)。

## 2. 役割分担

| 部位 | 担当 |
|---|---|
| 脚(移動中) | 既存の RL 歩行ポリシー `Aliengoz1-Locomotion-Phase2`(`logs/rsl_rl/aliengoz1_locomotion_phase2/2026-11-08_01-30-45/model_5998.pt`)。アームが動いても崩れないよう訓練済み |
| 脚(作業中) | ポリシー停止、立ち姿勢を PD 保持、土台固定(§6) |
| 移動 | Nav2(feat/vlfm の `vlfm_nav_bringup` を流用)→ `/cmd_vel` → 歩行ポリシー |
| アーム | MoveIt 2(Pilz 産業用プランナ)+ ros2_control JointTrajectoryController |
| 全体の流れ | `weld_demo` ノード(状態機械) |

脚と腕の制御は分ける(2026-12-04 決定)。

## 3. 全体アーキテクチャ

feat/vlfm と同じ構成: Isaac(py3.11、同梱 Humble)とシステムの ROS 2 Humble(py3.10)を DDS でつなぐ 2 プロセス。

```
┌───────────────────────────────────────────────┐
│               weld_demo(司令塔)               │
│       置く → 歩く → 固定 → 溶接 → 戻る        │
└──┬──────▲──────────────┬─────────────┬────────┘
   │A     │B             │C            │D
   │      │              ▼             ▼
   │      │       ┌─────────────┐ ┌─────────────┐
   │      │       │   移動系    │ │    腕系     │
   │      │       │    Nav2     │ │  MoveIt 2   │
   │      │       │   RKO-LIO   │ │ros2_control │
   │      │       │slam_toolbox │ │             │
   │      │       └──┬───────▲──┘ └──┬───────▲──┘
   │      │          │E      │F       │G      │H
   ▼      │          ▼       │        ▼       │
┌───────────────────────────────────────────────┐
│                   Isaac Sim                   │
│    脚: 歩行ポリシー   腕: PD   ターゲット     │
└───────────────────────────────────────────────┘
```

| 矢印 | 何を渡すか | トピック / アクション |
|---|---|---|
| A | ターゲットを置け、歩く/作業モードの切替 | `/sim/place_target`, `/sim/mode` |
| B | 胴体から見たターゲット位置(GT、知覚の代役) | `/sim/target_pose` |
| C | 行き先(ターゲットの正面) | Nav2 `NavigateToPose` |
| D | 溶接線、ターゲットの形(障害物) | Pilz `MoveGroupSequence`、プランニングシーン |
| E | 歩く速度 | `/cmd_vel` |
| F | 点群、IMU | `/utlidar/cloud`, `/utlidar/cloud_band`, `/sim/imu` |
| G | 腕の目標角度 | `/isaac_joint_commands` |
| H | 関節の角度・速度 | `/sim/joint_states` |

図に描いていないもの: `/clock`(Isaac → 全ノード)、評価用の `/sim/tcp_pose` と `/sim/gt_odom`、
robot_state_publisher(TF)、RViz(地図・ロボット・溶接線・ビードを表示)。

GT(シムだけが知る誤差ゼロの値)の使い道は 3 つに限る:

| GT | 役割 | 現実なら |
|---|---|---|
| `/sim/target_pose` | 溶接直前の、胴体から見たターゲット位置 | 近距離の知覚(手先カメラ等)やオペレーター |
| `/sim/tcp_pose` | 溶接精度の評価・ビード描画 | (なし。評価専用) |
| `/sim/gt_odom` | RKO-LIO の精度評価 | (なし。評価専用) |

### 3.0 詳細図

全体図の各ブロックを、ノード・トピック・型・周期まで分解したもの。図中は ASCII のみ、説明は表に書く。

#### (a) 移動系: 点群 → 自己位置 → 地図上の経路 → 歩く速度

```
 [Isaac]                                [ROS 2]
 MID-360 --/utlidar/cloud------------+---------------> RKO-LIO
           PointCloud2, 10Hz, frame  |                   |  in : cloud + imu
           "lidar"                   |                   |  out: TF odom->base
 IMU -----/sim/imu-------------------)---------------> --+       /odometry
           Imu, 50Hz, frame "imu_link"
                                     |
 MID-360 --/utlidar/cloud_band-------)--> pointcloud_to_laserscan --/scan (LaserScan)--+
           height band only          |                                                  |
                                     |       +------------------------------------------+
                                     |       v                                          |
                                     |   slam_toolbox (localization mode)               |
                                     |     load: saved posegraph (made once, M3)        |
                                     |     out : TF map->odom   (corrects LIO drift)    |
                                     |           /map (OccupancyGrid)                   |
                                     |       |                                          |
                                     |       v                                          v
                                     |   Nav2  planner_server   global costmap = /map + /scan obstacles
                                     |         controller_server(MPPI)  local costmap = /scan obstacles
                                     |         bt_navigator  <--NavigateToPose (goal in "map")-- weld_demo
                                     |              |
 legs policy <--/cmd_vel-------------)--------------+
   WALK only, clamp to training range, 0 after 0.5s timeout
```

| 部品 | 入力 | 出力 | 役割 |
|---|---|---|---|
| RKO-LIO | `/utlidar/cloud`, `/sim/imu` | TF `odom→base` | 動いた量を積み上げる(ドリフトする) |
| pointcloud_to_laserscan | `/utlidar/cloud_band` | `/scan` | 3D 点群を床に平行な 2D スキャンに潰す |
| slam_toolbox | `/scan`, 保存地図 | TF `map→odom`, `/map` | スキャンを地図と照合し、ドリフトを打ち消す |
| Nav2 | `/map`, `/scan`, TF | `/cmd_vel` | 地図上の経路を計画し、速度指令に変える |

#### (b) 腕系: 溶接線 → 軌道 → 関節目標

```
 weld_demo
   | (1) add collision box "target"      --> /planning_scene (PlanningScene)
   | (2) unfold / approach / fold (PTP)  --> /move_action (MoveGroup action, OMPL or Pilz PTP)
   | (3) weld seam LIN/CIRC items        --> /sequence_move_group (MoveGroupSequence action, Pilz)
   v
 move_group
   |  CurrentStateMonitor <-- /sim/joint_states (remapped; legs + arm)
   |  planning: Pilz LIN/CIRC/PTP, OMPL      collision: URDF + torch + "target" box
   |  execution: moveit_simple_controller_manager
   |
   |  /arm_controller/follow_joint_trajectory (FollowJointTrajectory action)
   v
 controller_manager (update_rate 100Hz, use_sim_time)
   +- arm_controller (JointTrajectoryController)
   |     interpolates the trajectory, writes position command every cycle
   +- joint_state_broadcaster --> /joint_states (arm only; nobody important reads it)
   +- hardware: TopicBasedSystem
         write(): --/isaac_joint_commands (JointState: joint1-6 position)--> [Isaac]
         read() : <--/sim/joint_states (JointState: position, velocity)---- [Isaac]
   v
 [Isaac] every env step (50Hz): latest command -> arm PD target
         WORK: legs PD hold + base fixed      WALK: arm held folded, command ignored
```

| ステップ | weld_demo が送るもの | 誰が処理 | 結果 |
|---|---|---|---|
| (1) | ターゲットの箱(サイズ、`base` 座標の姿勢) | move_group のプランニングシーン | 腕がターゲットにぶつからない計画になる |
| (2) | 目標の関節角 or TCP 姿勢 | OMPL / Pilz PTP | 展開・始点への接近・折り畳み |
| (3) | LIN/CIRC の列(各点の TCP 姿勢、速度、ブレンド半径) | Pilz → 1 本の軌道 | 溶接線を一定速度でなぞる |

#### (c) TF ツリー

```
 map
  +- odom                        (slam_toolbox)
      +- base                    (RKO-LIO)
          +- trunk, imu_link     (robot_state_publisher, fixed)
          +- lidar               (fixed; ADD to URDF: MID-360 mount)
          +- FR/FL/RR/RL_hip -> thigh -> calf -> foot   (rsp, from /sim/joint_states)
          +- link00 -> link01 -> ... -> link06          (rsp, from /sim/joint_states)
                                          +- torch -> tcp   (fixed; ADD to URDF, replaces gripper)
```

- `/sim/target_pose` は `base` 座標の PoseStamped。TF には載せない(weld_demo が内部で使い、RViz 用に Marker で出す)。
- 評価用 GT(`/sim/gt_odom`, `/sim/tcp_pose`)は Isaac のワールド座標。TF には載せない(載せると `odom→base` と親が衝突する)。

#### (d) 1 回の溶接の時系列

```
 weld_demo              Isaac                 Nav2            move_group
 ---------              -----                 ----            ----------
 pick spot+type
 /sim/place_target ---> place target box
 /sim/mode=walk ------> legs policy on
 NavigateToPose ------------------------->   plan+drive
                        <--/cmd_vel-------   ...
                    <------------------------ succeeded
 /sim/mode=work ------> wait still, fix base, legs PD hold
 read /sim/target_pose <-- GT target in base
 seam(work frame) x target_pose -> seam in base
 add collision box ------------------------------------------------> scene
 unfold + approach (PTP) ------------------------------------------> plan+exec
 torch ON (bead start)
 seam (MoveGroupSequence) -----------------------------------------> plan+exec
 torch OFF, retract (LIN), fold (PTP) -----------------------------> plan+exec
 remove collision box, log error (/sim/tcp_pose vs seam)
 /sim/mode=walk ------> release base, legs policy on
 -> next target
```

### 3.1 「中継部分」(ros2_control の hardware interface)

MoveIt は計画した軌道を ros2_control のコントローラ(JointTrajectoryController)に渡す。コントローラの指令を
実際のロボット(またはシム)に届け、関節状態を読み返す部品が hardware interface。

- シム: `topic_based_ros2_control`。Isaac との間を `sensor_msgs/JointState` のトピックだけでつなぐ。
  Isaac 同梱 ROS は標準メッセージしか使えないので、この方式がいちばん素直(Isaac Sim + MoveIt 2 の定番構成)。
- 実機: この部品を Z1 用に差し替えれば、MoveIt 側は変更不要。今回はやらない。

apt で入る(2026-12-04 確認、未インストール):
`ros-humble-moveit` `ros-humble-topic-based-ros2-control` `ros-humble-pilz-industrial-motion-planner`

### 3.2 なぜ Pilz か

溶接は「トーチ先端を直線や円弧に沿って一定速度で動かす」作業。Pilz は産業ロボットの命令体系そのもの:

- `PTP`(関節空間の移動)、`LIN`(直線)、`CIRC`(円弧)
- `MoveGroupSequence` で複数セグメントを 1 本の軌道にまとめる(角のブレンド半径も指定可)
- デカルト速度の上限(`pilz_cartesian_limits.yaml`)で溶接速度を直接指定できる

円は CIRC 1 本では 360° 描けないので 4 分割。四角は LIN 4 本で、角は一旦止める(ブレンド 0)。

CIRC の補助点(`center`)は `path_constraints` の位置拘束に入れる。Pilz はその位置だけを読む。ただし Humble の move_group は計画結果の全状態を `path_constraints` で検査する(`planning_pipeline.cpp` の `check_solution_paths`)。そのため半径の小さい球を使うと全状態が不正になる。球は大きく(10 m)しておく(M0 で確認済み)。

## 4. 環境

**第一候補: Isaac Sim 標準の倉庫** `Isaac/Environments/Simple_Warehouse/`
(`full_warehouse.usd` / `warehouse_multiple_shelves.usd` / `warehouse_with_forklifts.usd`。
5.1 のクラウドアセットで取得可能なことを確認済み 2026-12-04)。工場っぽく、床が平らで広い。
ブラインドの歩行ポリシーにも Nav2 にも楽な環境。

**予備: feat/vlfm の kujiale 家環境**(`Go2-Blind-GRU-Mid360-Kujiale`、実績あり)。

どちらも同じ処理が要る。kujiale で実装済みのものを汎用化して流用する:

- 静的コライダの付与(`_spawn_kujiale`: 全メッシュに triangle-mesh コライダ、RigidBody 除去)
- MID-360 のレイキャスト対象をシーン全体のメッシュにまとめる(`combine_scene_meshes`)
- 床と同じ高さに物理平面を置く、スポーン地点を決める

倉庫 USD にコライダが元から入っているか、床の高さ、ロード時間は M1 で確認する。だめなら kujiale に切り替える。
環境は env cfg 1 つの差し替えで済むようにしておく。

## 5. 溶接ワークとランダム配置

### 5.1 ワーク

ワーク台(箱、天面 0.4 × 0.6 m、**高さ 0.40 m**、M2 で決定)の上に部材を載せ、継ぎ目を溶接線とする。
形の定義は `ros2/weld_demo/weld_demo/workpieces.py` 1 か所(Isaac 側もこれを import して同じ形を置く)。

| 種類 | 形 | 溶接線 | Pilz |
|---|---|---|---|
| line | 台の上の薄板(5 mm)の手前の辺 | 直線 1 本(重ねすみ肉) | LIN × 1 |
| square | 台の上の薄い角板(120 mm 角、5 mm)の周囲 | 四角(重ねすみ肉) | LIN × 4 + 角でその場回転の LIN × 3 |
| circle | 台の上の薄い円板(半径 50 mm、5 mm)の周囲 | 円(重ねすみ肉) | CIRC × 4 |

**M2 で変えたこと(2026-12-07)**: 当初は line = T 継手、square = 角板、circle = 立てたパイプの根元で、トーチ 45°(二等分)だった。
到達性を調べると(`reach_check`)、一周する溶接線の向こう側は Z1 の手首の範囲外(トーチをロボット側に向け返す必要がある)で、
背の高いパイプは向こう側の角を隠す。そこで全部を**薄板の重ねすみ肉、トーチ 70°(鉛直から 20°、外側に傾ける)**にした。
鉛直に近いと一周してもトーチの向きがほとんど変わらず、残りはロール(丸いトーチなので自由)で吸収できる。
T 継手 45° は台をもう 0.1 m 高くすれば届くが、3 種類で台の高さを揃えるために line も重ねすみ肉にした。

**M3 で変えたこと(2026-12-08)**: square を 160 → 120 mm 角にした。歩いて止まる位置は前後に ±5 cm ばらつく(§7.1)。
160 mm 角だと届く距離の幅が 2〜4 cm しかなく、寄せが何度もやり直しになる。120 mm 角なら d = 0.46〜0.52 m で届く。

サイズ(角板の一辺、パイプ径)と台上での位置・向きも少しランダムにする。

### 5.2 ランダム配置と「どこをなぞるか」

- ターゲットの種類・サイズ・置き場所・向きは ROS 側の `weld_demo` が決める。地図の自由空間から、周囲に余裕
  (ターゲット + ロボットのアプローチ分)がある点をランダムに選ぶ。
- `weld_demo` は `/sim/place_target` で Isaac に置かせる。Isaac は言われた場所に置くだけで、形を ROS に返す必要はない
  (決めたのは `weld_demo` 自身なので最初から知っている)。
- **なぞる場所 = ワーク座標での溶接線**。現実の溶接で CAD や教示で事前に決まっている経路に相当し、`weld_demo` が
  種類とサイズから生成する(ワーク原点から見た点列: 直線・四角・円)。
- 溶接直前に「胴体から見たターゲット位置」× 溶接線 → 胴体座標の経路 → MoveIt に渡す。
- ターゲットの形は MoveIt のプランニングシーンに障害物として登録し、腕がぶつからないようにする。
- 地図は静的。ターゲット自体は Nav2 の局所コストマップが LiDAR で障害物として扱う。

**2 段階の位置情報**(重要): 移動と溶接で使う位置の精度が違う。

| 段階 | 使う位置 | 精度 |
|---|---|---|
| ナビ | 地図座標の置き場所 + RKO-LIO / slam_toolbox の自己位置 | 数 cm 誤差。アプローチには十分 |
| 溶接 | `/sim/target_pose`(胴体から見たターゲット、GT) | 誤差ゼロ。自己位置の誤差を溶接に持ち込まない |

自己位置の数 cm の誤差をそのまま溶接に使うと、1 cm の合格ラインを超える。現実でも溶接前に近くでワークを測り直すので、
その「近距離の知覚」をシムの GT で代役させる。後で知覚(手先カメラ)に差し替えられるよう、トピック 1 本に閉じ込めておく。

### 5.3 「溶接っぽさ」の演出

- **ビード**: トーチ ON 中の TCP の GT 軌跡を、RViz に太い線(Marker LINE_STRIP)として残す。Isaac 側にも debug draw で残せれば見栄えが良い。
- トーチ ON / OFF は経路の始点・終点で切り替える(アプローチ・退避中は OFF)。
- 余裕があれば TCP に点光源を付けてアークの光っぽくする。

### 5.4 トーチ(2026-12-04: おまかせで決定)

- **ストレート型、長さ 0.20 m、質量 0.5 kg(仮)**。グリッパを外し、`link06` のフランジに固定ジョイントで付ける
  (フランジ軸 = `link06` の +x = joint6 の回転軸。トーチ軸も +x)。TCP はトーチ先端、ワイヤ突き出し分 15 mm 先。
  - 実機の溶接トーチは曲がりネックが多いが、ストレートの方が姿勢を考えやすく MoveIt の到達性も良い。
    曲がりネックにするときは TCP フレームのオフセットと姿勢を変えるだけでよい。
- **形**: 本体 半径 15 mm × 0.16 m + 先端のノズル 半径 8 mm × 0.04 m(M2 で先細りにした)。TCP は先端から 15 mm 先なので、
  すみ肉の角に TCP を置くとノズル先端の軸は面から約 10 mm しか離れない。15 mm の円柱のままだとワークに食い込む。
  先細りにしたので、トーチとワークの衝突判定を ACM で外す必要はない(衝突判定は全部生かしたまま)。
- **ロール**: トーチは丸いので、トーチ軸回りの回転は自由。`weld_once` は要所ごとに「直前の IK 解に最も近いロール」を選び、
  一周しても手首が巻き込まれないようにする。
- **姿勢**: ~~v1 は「継ぎ目に対して 45°(すみ肉の二等分)、進行方向の傾き 0°」で固定。~~ → 重ねすみ肉で 70°(上の §5.1)。
  v2 で前進角 10〜15° を付ける(進行方向に合わせて姿勢が回るので、角での姿勢変更が要る)。
- 溶接速度: 10 mm/s から(実際の MIG 溶接と同程度のオーダー)。デモが冗長なら上げる。

## 6. 作業中の土台固定(2026-12-04 決定)

実際の溶接では何らかの方法で土台を固定する前提。作業中は歩行ポリシーを止めて土台を固定する。

| モード | 脚 | 土台 | 腕 |
|---|---|---|---|
| WALK | 歩行ポリシー(`/cmd_vel`) | 自由 | 折り畳み姿勢で保持 |
| WORK | 畳んでしゃがむ(`--work_pose crouch`、既定)/ 立ち姿勢を PD 保持(`clamp`、M3/M4) | 固定 | MoveIt |

切り替えは `/sim/mode`(`walk` / `work`)。WALK→WORK は静定(速度が閾値以下)を待ってから。
WORK→WALK は腕を折り畳み姿勢に戻してから。

シムでの固定方法:

| 方式 | 内容 | 使う場面 |
|---|---|---|
| F0 | `fix_root_link=True` で胴体をワールドに固定してスポーン(歩けない) | M1/M2: 腕と経路生成だけを切り出す(`play_ros2_arm.py --f0`) |
| F1 | 実行中に固定: WORK 中は静定時の胴体姿勢へ PID の外力(力 + トルク)で押さえる(クランプ相当) | M3 以降: 歩く → 固定 → 溶接 |
| F2 | 現実的な固定(伏せて胴体を接地など)を模擬 | 後回し(しゃがみ + F1 で代用、下記) |

F1 の実装(M3、2026-12-08):

- 当初案の「root pose を毎ステップ書き戻す」は使えなかった。瞬間移動が関節の駆動とかみ合わず、腕の関節が
  目標から 25〜77 mrad ずれたまま止まる(速度だけの書き戻しでも 10 mrad)。CIRC の始点がずれて Pilz が拒否した。
- 胴体に外力をかける方式にした。静定時の姿勢へ、並進・回転それぞれ PID(物理ステップごと、ワールド座標)。
  陽的にかけるのでゲインは安定限界より下に抑え(回転 2e4 / 300 は発散した)、腕の反力で残る定常のずれは積分で消す。
- 脚は**ポリシーの最後の目標角**を保持する。関節角そのもの(荷重で目標より縮んでいる)を保持すると脚が力を出さず、
  外力が体重を支えて 5 mm 沈んだ。
- 結果: 溶接中の胴体のずれは 0.3 mm 以下・0.23 mrad 以下。溶接線からの最大誤差は F0 と同程度(§12)。
- **M4 で直したこと(2026-12-08)**: 外力は**胴体座標で渡す**。Isaac Lab の `set_external_force_and_torque(is_global=True)` は
  ワールド → 胴体の変換に使う胴体姿勢を最初の 1 回だけ取ってキャッシュし、更新しない。1 回目の固定は正しく効くが、
  向きの違う 2 回目以降は見当違いの方向に押して、固定の 1〜2 秒後にロボットを投げ飛ばした(M3 の試験は 1 回ずつだったので出なかった)。
  あわせて回転ゲインを 2e3 / 10 に下げた(陽的な減衰は D dt / I < 2 で安定。胴体だけだと I_roll = 0.052 kg m² で 40 は 3.8)。
  溶接中の胴体の傾きは 0.5 mrad 以下。ずれが 3 cm / 0.15 rad を超えたら固定を外してログに残す。

しゃがみ(2026-12-09、台を 0.05 m に下げたのに合わせて):

- WALK→WORK は静定のあとポリシーを止め、脚の目標を 1.5 s かけて畳んだ姿勢(thigh 1.3 / calf -2.6 rad、足は股関節の真下)へ。
  胴体は 0.39 → 0.13 m、5.5 cm 後ろへ下がる(`approach` の `crouch_shift`)。WORK→WALK は逆向きに、ポリシーの最後の立ち目標へ戻してから再開。
- 畳んでいる間だけ脚のゲインを Kp 150 / Kd 4 に上げる。ポリシーの 40 / 1 だと膝が床に着くまで沈み、立ち上がりで横に転んだ。
  ポリシーの既定姿勢へ戻すと 0.27 m までしか上がらず、そこから再開したポリシーが転んだ。
- 畳んだ脚だけでは腕を伸ばしたときに胴体が 30 mrad 前に傾き、TCP が 9 mm ずれた。なので**しゃがんだあとも F1 で固定**する。
  溶接中の胴体のずれは 0.07 mm・0.7 mrad 以下。

土台を固定するので、WORK 中の腕は歩行ポリシーの学習分布(関節速度 ≤ 0.7 rad/s 等)を気にしなくてよい。
WALK 中は腕を折り畳み姿勢で止めるので、これも学習分布の中。

## 7. ナビゲーション

feat/vlfm の `vlfm_nav_bringup` はロボット非依存に作ってある(ロボット層がオドメトリ・LiDAR・`/cmd_vel`・config を提供する約束)。
新しいロボット層 `aliengo_z1_nav_bringup` を足すだけで流用する。

- **オドメトリ: RKO-LIO**(MID-360 点群 + IMU)。feat/vlfm と同じ標準経路。GT オドメトリは評価用に `/sim/gt_odom` で出すだけで、制御には使わない。
- **LiDAR**: MID-360 のシムセンサを Aliengo に載せる(play 時だけ。歩行ポリシーはブラインドなので影響なし)。
  取り付けは **Go2 と同じ考え方**(2026-12-07 決定): 胴体の鼻先、Go2 の L1 と同じピッチ 2.8782 rad(`GO2_L1_ROT`)。
  Aliengo の胴体は長さ 0.647 m(Go2 より長い)なので位置は前端に合わせて x ≈ 0.35 m, z ≈ -0.03 m(仮、`base` 基準)。
  Z1 の根元は胴体上面 x = 0.2535 m にあるので、折り畳んだ腕が視界に入る量を M1 で確認する。URDF にも同じ `lidar` リンクを足す。
  点群はシムのレイキャストによる計測値で、ノイズはオフ(feat/vlfm と同じ `enable_sensor_noise=False`)。
- **地図作り(準備、環境ごと)**: feat/vlfm の `vlfm_node` を **VLM なし**で動かし、フロンティア探索で自動作成(2026-12-07 決定)。
  転倒などで 1 回では埋まらない前提で、**複数回の走行を 1 枚の地図に積み上げる**:
  - slam_toolbox の「続きから地図作成」を使う。前回保存したポーズグラフを読み込み、同じ地図に追記していく。
  - 毎回同じスポーン姿勢から始める(シムなのでリセットで保証できる)。読み込んだ地図の上で開始位置が一致するので、位置合わせが要らない。
  - 走行中は数十秒ごとにポーズグラフを保存し、**転倒したらその走行の最後の健全な保存点まで戻す**(倒れかけの傾いたスキャンを地図に混ぜない)。
    転倒判定は IMU の傾き(ROS 側で完結)。
  - フロンティアが残らなくなるか、RViz で見て十分になったら完成。占有格子(`.pgm/.yaml`)とポーズグラフの両方を保存する。
  デモ本番は slam_toolbox のローカライゼーションモードで保存地図に対する自己位置(`map→odom`)を出す。
  **実装(M3、2026-12-08)**: `ros2 launch aliengo_z1_nav_bringup aliengo_z1_mapping.launch.py [continue:=true]`。
  - 点群: ブリッジが MID-360(`/utlidar/cloud`、5 スキャン積算で 10 Hz、`lidar` 座標)と、重力方向でワールド z 0.06〜0.85 m に絞った
    `/utlidar/cloud_band` を出す。後者を `pointcloud_to_laserscan` で `/scan_raw` にし、`scan_fill` が inf を `range_max - 0.05` に置き換えて `/scan`。
    inf のままだと slam_toolbox が「何も見えない方向」を空きとして塗らず、地図の大半が未知のまま残った。
    帯の下端は最初 0.15 m(feat/vlfm と同じ)だったが、Nav2 に見えない低い散らかりに突っ込んで転んだので 0.06 m に下げた。
  - slam_toolbox: `max_laser_range` 20 m(scan の range_max 30 m より短くして、埋めた読みは空きとしてだけ使う)。
    `map_file_name` + `map_start_at_dock` で前回のポーズグラフから続ける。
  - `map_keeper`: 20 s ごとにスナップショットを非同期で保存、`/sim/imu` の傾き 30° 超で転倒と判定。
    `/map_keeper/finish` で終了処理を始め、転倒の 5 s 以上前のスナップショット(転倒なしなら最新)を本命に昇格し、転倒なしのときだけ `.pgm/.yaml` も書く。
  - `pose_check`: 10 s ごとに odom / map の自己位置を GT(最初の GT からの相対)と比べてログに出す(評価用)。
  - 結果: 10 分の走行 3 回(1 回は 58 s で散らかりに突っ込んで転倒 → スナップショットで巻き戻し)。
    転倒なしの走行で GT との誤差は odom 0.47 m / 4.9°、map 0.39 m / 4.8° 以下。地図は倉庫の壁・棚 5 列が取れて、未知 3%。
    開いた出入口から inf の読みで外が空きとして塗られる漏れが残る(Nav2 の経路には影響しない)。
- **Nav2**: `nav.launch.py`(MPPI)。footprint はアーム折り畳み時の外形、速度範囲は歩行ポリシーの学習範囲から。
- **アプローチ姿勢**: ターゲットの正面、M2 で決める距離 d の位置でターゲットを向く。到達誤差は数 cm でよい(§5.2)。
  最後の寄せは Nav2 ではなく `weld_demo approach` が `/sim/target_pose` を見て行う(§7.1)。
- **地図座標とシムのワールド座標**: `weld_demo` は地図座標で置き場所を選ぶが、Isaac はワールド座標で置く。
  地図の原点はスポーン地点に固定されるので、既知のスポーン姿勢で変換する(`/sim/place_target` はワールド座標で送る)。
  **注意**: 指令の yaw 90° でスポーンしても、落とした直後の着地で **約 97°** に回って止まる(毎回ほぼ同じ)。
  地図の座標はこの止まった姿勢が基準なので、ワールドから見て約 7° 回っている。変換には指令値ではなく、ROS 側の起動時の GT 姿勢を使う。

### 7.1 最後の寄せ(`weld_demo approach`、M3)

歩行ポリシーは一歩単位でしか動かない。短いパルス指令でも 10 cm 前後動くので、数 cm 単位の微調整はできない。そこで:

1. ゴールの後ろから 0.2 m/s で前進し、横と向きは進みながら合わせる。惰性ぶん(5 cm)手前で指令を 0 にする
2. 静定を待って `/sim/target_pose` で測る。届く範囲に入っていれば `/sim/mode work`
3. 外れていれば 0.3 m 下がってやり直す

Phase1 ポリシー(既定、§12.2)は 0.2 m/s から止めたときの惰性が毎回 4〜5.5 cm なので、1 回目で ±1 cm に入る
(square で 5 回中 5 回)。Phase2 は 0.3 m/s 付近まで歩き出さず、惰性が ±5 cm ばらつくので 2〜8 回かかった。
届く範囲はワークごとに違うので、ゴールと幅もワークごとに持つ
(`approach.py` の `WINDOWS`、台 0.40 m、歩行中の胴体高さ 0.395 m での `reach_check`):

| ワーク | ゴール d | 幅 | 横 ±4 cm・向き ±0.08 rad でも届く |
|---|---|---|---|
| line | 0.52 m | ±6 cm | ○ |
| square(120 mm) | 0.49 m | ±2.5 cm | ○ |
| circle | 0.52 m | ±3.5 cm | ○ |


## 8. Isaac ⇔ ROS のトピック

**Isaac → ROS**

| トピック | 型 | 中身 |
|---|---|---|
| `/clock` | rosgraph_msgs/Clock | シム時刻。ROS 側は全ノード use_sim_time |
| `/sim/joint_states` | sensor_msgs/JointState | 脚 12 + 腕 6 の角度・速度(effort は空)。rsp・move_group・TopicBasedSystem 共通 |
| `/sim/imu` | sensor_msgs/Imu | 胴体の姿勢・角速度・加速度。RKO-LIO の入力 |
| `/utlidar/cloud` | sensor_msgs/PointCloud2 | MID-360 の全点群(10 Hz)。RKO-LIO の入力 |
| `/utlidar/cloud_band` | sensor_msgs/PointCloud2 | 高さ帯だけ切り出した点群。pointcloud_to_laserscan → `/scan` → slam_toolbox・Nav2 |
| `/sim/target_pose` | geometry_msgs/PoseStamped | 胴体から見たターゲットの位置・向き(GT、知覚の代役) |
| `/sim/tcp_pose` | geometry_msgs/PoseStamped | トーチ先端(GT、評価とビード描画専用) |
| `/sim/gt_odom` | nav_msgs/Odometry | 胴体の位置・速度(GT、RKO-LIO の評価専用。TF は出さない) |
| `/sim/mode_state` | std_msgs/String | `walk` / `settling` / `work` / `fallen`(transient local) |

**ROS → Isaac**

| トピック | 型 | 中身 |
|---|---|---|
| `/cmd_vel` | geometry_msgs/Twist | 歩く速度の指令。Nav2 が出す。WALK 中のみ有効、学習範囲でクランプ、タイムアウトで 0 |
| `/isaac_joint_commands` | sensor_msgs/JointState | 腕 6 関節の目標角度。MoveIt の軌道を ros2_control が刻んで送る |
| `/sim/mode` | std_msgs/String | `walk` / `work`。work で歩行ポリシー停止・土台固定 |
| `/sim/place_target` | std_msgs/String(JSON) | `{"kind", "x", "y", "yaw"}`: ワーク台とワーク W をワールド座標に置く(`--placeable`)。他の種類は床下に退避。`"none"` で全部退避 |
| `/sim/reset` | std_msgs/String | `stand`: 転倒後、その場で胴体を起こし脚を初期姿勢に戻して walk(§13) |

- move_group も `/sim/joint_states` を読む(remap)。joint_state_broadcaster が出す腕だけの `/joint_states` だと、
  脚関節が 0 扱いになって自己干渉チェックが狂う。
- TopicBasedSystem が余分な関節名(脚)を無視するかは要確認(`topic_based_system.cpp` を読む)。だめなら腕だけのトピックも出す。

## 9. 座標系と計画

- MoveIt のルートは `base`(SRDF の virtual joint は fixed)。腕の計画は常に胴体基準。
- `weld_demo` は WORK に入って固定した後、`/sim/target_pose`(胴体座標)と溶接線(ワーク座標)を掛けて胴体座標の経路を作り、
  1 回だけ計画する。F0/F1 で土台は動かないので、これで足りる。
- アーム動作の手順: 折り畳み → 展開(PTP、OMPL)→ 始点の手前 3 cm(PTP)→ 始点へ(LIN)→ トーチ ON →
  溶接線(MoveGroupSequence)→ トーチ OFF → 離脱(LIN)→ 折り畳み(PTP)。

## 10. 追従精度(先に分かっている論点)

- Isaac 側は env step(50 Hz)ごとに最新の指令を PD 目標に書く。精度が足りなければ物理サブステップ(200 Hz)で補間する。
- 位置指令だけの PD では、速度に比例した遅れが経路誤差になる。対策候補: 速度フィードフォワードも送る、ゲインを上げる
  (Z1 のシムのゲインはもともと推測値)。溶接速度 10 mm/s なら遅れは小さいはず。
- シムで出た精度はシムのゲイン次第で、実機の予測にはならない。シムで見るのは「経路生成と計画が正しいか」。

## 11. パッケージ構成

ブランチ: `feat/arm-moveit`(feat/arm から分岐)。feat/vlfm から ROS ブリッジ(`scripts/ros2/_bundled_ros.py`、`play_ros2.py`)、
`ros2/vlfm_nav_bringup`、MID-360 センサ・kujiale 環境の spawn 処理を取り込む。

```
ros2/
  aliengo_z1_description/      URDF をラップ(グリッパ → トーチ + tcp、<ros2_control> タグ)、メッシュ
  aliengo_z1_moveit_config/    MoveIt Setup Assistant の出力をベースに調整
      config/ aliengo_z1.srdf  (group "arm" = joint1-6、end effector = tcp、脚・胴体との ACM)
              kinematics.yaml / joint_limits.yaml / pilz_cartesian_limits.yaml
              ros2_controllers.yaml / moveit_controllers.yaml
  aliengo_z1_nav_bringup/      ロボット層: Nav2 用 config(footprint、速度、frame)、地図、launch
  weld_demo/                   Python
      workpieces.py            ターゲット種類・サイズ → 溶接線(ワーク座標の TCP 姿勢列)
      arm_executor.py          MoveIt 呼び出し(PTP / MoveGroupSequence)
      demo_node.py             状態機械: 配置 → ナビ → WORK → 溶接 → WALK
      bead.py / metrics.py     ビード描画、TCP 誤差
  weld_demo_bringup/launch/    arm.launch.py(rsp + ros2_control + move_group)、demo.launch.py(全部)
scripts/ros2/play_ros2_arm.py  Isaac 側ブリッジ
source/.../aliengo_z1/weld_env_cfg.py   Aliengoz1-Weld-{Flat,Warehouse,Kujiale}
```

URDF: `/home/tak/unitree/unitree_model_ort/AliengoZ1/urdf/aliengo_z1.urdf`(+ `meshes/{aliengo,z1}`)。
`unitree.py` の既定 `UNITREE_MODEL_DIR`(`~/unitree/unitree_model`)とは場所が違うので、Isaac 側は環境変数で合わせる。
メッシュは相対パスなので、description パッケージに取り込んで `package://` に書き換える。

## 12. マイルストーン

| M | 内容 | 完了条件 |
|---|---|---|
| M0 | apt 導入。description(トーチ付き)+ moveit_config。**Isaac なし**で mock hardware を使い RViz から計画・実行 | RViz で PTP / LIN / CIRC が動く。**完了 2026-12-07**:`scripts/smoke_test.py` が PTP→LIN 5 cm→円 r 3 cm(LIN+CIRC×4)→PTP を通す。終点の TCP 誤差は 0 mm(mock) |
| M1 | Isaac ブリッジ。平地、土台固定 F0、MoveIt で腕を PTP。倉庫 USD のロード確認 | 腕が追従する。倉庫が使えるか判明。**完了 2026-12-07**:`scripts/ros2/play_ros2_arm.py` + `arm.launch.py hardware:=isaac` で `smoke_test.py` が全部通る。終点の TCP 誤差は FK・Isaac GT とも 0.01 mm 以下(静止時)。倉庫は §14 |
| M2 | ワーク(line / square / circle)を固定位置に置き、なぞる(F0)。ビード描画。到達性からワーク台の高さとアプローチ距離 d を決める | **TCP 誤差 ≤ 1 cm**。**完了 2026-12-07**:`weld_once` で 3 種とも合格。溶接線からの最大誤差 line 0.20 / square 0.31 / circle 0.45 mm(Isaac GT、10 mm/s 指令、土台 F0) |
| M3 | WALK / WORK 切り替え(F1)、テレオペで歩いて溶接。MID-360 + RKO-LIO + slam_toolbox で地図を作って保存 | 歩く → 固定 → 溶接 → 歩く が通る。**前半完了 2026-12-08**:1.3 m 先のワークへ歩いて寄せ(`approach`)→ F1 → 溶接 → 歩いて離れる、が 3 種とも通る。寄せは 1 回、溶接線からの最大誤差 line 0.23 / square 0.30 / circle 0.36 mm(ワーク基準、Phase1 ポリシー、§12.2)。後半(地図作り)完了 2026-12-08:倉庫の地図を 3 回の走行で積み上げて保存(§7) |
| M4 | Nav2 + `weld_demo` 状態機械。ランダム配置 → ナビ → 溶接 → 次へ | デモ完成。**完了 2026-12-08**:倉庫でターゲット 3 個(square / circle / line をランダム配置)を 3/3 合格。溶接線からの最大誤差 0.32 / 0.51 / 0.25 mm、転倒 0、寄せは 1〜2 回(§12.3) |
| M4.1 | 台を 0.05 m(床の鋼板)に下げ、しゃがんで溶接(§6) | **完了 2026-12-09**:倉庫で 3/3 合格。最大誤差 square 1.01 / circle 0.75 / line 1.46 mm、転倒 0(§12.4) |
| 後 | 前進角付きトーチ姿勢、ワーク位置を知覚で推定(手先カメラ)、現実的な土台固定 F2 | — |

既存チェックポイントの再生だけで全部進められる。訓練が必要になった時点で止めて相談する。

### 12.1 M1 で分かったこと(シムの腕)

- **関節摩擦**: Unitree の URDF は Z1 の関節に `<dynamics friction="1〜2">` を持つ。PhysX はこれを
  「関節が伝える力 × 係数」の摩擦にするので、重力を受ける肩(joint2)では数十 Nm になり、10 Nm の
  フィードフォワードでも動かない。目標へは 0.05 rad/s ほどで這うように近づく。アクチュエータ cfg の
  `friction=0` での上書きは効かなかった(API の読み値は 0 になるが挙動は同じ)。溶接用 URDF を作る段階で
  腕の dynamics を 0 にした(`build_aliengo_z1_ros_description.py`)。重力なしでは起きないので気づきにくい。
  **全身ポリシーの学習(`UNITREE_ALIENGO_Z1_CFG`)も同じ URDF なので、腕に大きな摩擦が入ったまま学習していたはず。**
- **重力補償**: 腕の PD(kp 100)だけだと joint2 が 0.05 rad ほど垂れる(TCP で数 cm)。PhysX の
  `get_gravity_compensation_forces()` を関節トルクのフィードフォワードで足すと静止誤差 0.0003 rad 以下。
- **描画ステップ**: `sim.step(render=True)` は描画間隔ぶん物理も進めてしまう。Isaac Lab の env と同じく
  `sim.step(render=False)` + `sim.render()` にする。
- Kit 起動後は `print()` が端末に出ない。`sys.__stdout__` に書く。

### 12.2 M3 で分かったこと(歩行と固定)

- **歩行ポリシー**: 既定は **Phase1(平地)** `aliengoz1_locomotion_phase1/2026-11-08_00-34-00/exported/policy.pt`(脚 12 関節だけ、腕は観測のみ)。
  最初は Phase2(`aliengoz1_locomotion_phase2/2026-11-08_01-30-45`)を使ったが、低速が効かず最後の寄せが何度もやり直しになった。
  倉庫は平らなので Phase1 にした(2026-12-08)。低速の追従(指令 → 実際、4 秒保持):

  | 指令 | Phase1 | Phase2 |
  |---|---|---|
  | 前進 0.15 / 0.20 / 0.30 m/s | 0.08 / 0.15 / 0.27 | 0.00 / 0.00 / 0.18 |
  | 横 0.20 m/s | 0.16 | 0.02 |
  | 旋回 +0.20 / -0.20 rad/s | 0.19 / -0.02 | 0.06 / -0.13 |

  Phase1 も 0.10 m/s 以下と低速の右旋回は効かない(Nav2 の速度設定で考慮する)。
  どちらも同じ観測・行動なので `--policy` で差し替えられる。
  ブリッジで観測(273 次元: 角速度・重力・指令・脚+腕の関節角と関節速度・前回行動、各 5 ステップ履歴)を組み直す。
  訓練 env の観測と突き合わせて誤差 0 を確認した。
- **足先リンク**: 溶接用 URDF の生成で `dont_collapse` を消していたため、Isaac が足先リンクをふくらはぎに統合していた。
  その URDF ではスポーン直後に転ぶ(訓練 env に同じ URDF を入れると歩けるので、違いはこの点とブリッジ側)。`dont_collapse` を残して解決。
- **F1**: §6。**誤差の測り方**: `weld_once` は TCP を「ワークから見た位置」で記録する(計画時の W × 今の W⁻¹ × TCP)。
  胴体座標のままだと、固定した胴体が動いても誤差に出ない。

### 12.3 M4 で分かったこと(デモ)

起動: Isaac `play_ros2_arm.py --env warehouse --spawn -10 5 1.5708 --placeable` →
`ros2 launch aliengo_z1_nav_bringup aliengo_z1_demo.launch.py`(MoveIt + RKO-LIO + slam_toolbox の**ローカライゼーション**モード + Nav2)→
`ros2 run weld_demo demo`。状態機械(`weld_demo/demo.py`)はターゲットごとに:

1. **PICK**: 地図の空きから、台の周り 0.65 m・立ち位置と待機位置の周り 0.55 m が空いていて、壁の内側、ロボットから 3〜12 m、
   Nav2 が待機位置まで経路を引ける場所をランダムに選ぶ。向きもランダム
2. **PLACE**: `/sim/place_target`(地図 → ワールドは起動時の GT と `map→base` から求める。§7 の 7° のずれもここで吸収)
3. **NAV**: 立ち位置の 0.8 m 後ろ(待機位置)へ Nav2。ゴール判定は位置だけ(0.15 m)なので
4. **FACE**: その場で旋回して W の向きに合わせる(`/sim/target_pose`)
5. **APPROACH** / **WELD**: M3 の `approach` と `weld_once` をそのまま子プロセスで実行(`RESULT` 行が採点)
6. **LEAVE**: walk に戻して 0.7 m 下がる(台の前だと Nav2 が衝突扱いで動けないため)

転倒したら子プロセスを止め、`/sim/reset stand` → 腕を折り畳む → slam_toolbox に GT から `/initialpose` を送り、NAV からやり直す。
ただし転倒で RKO-LIO のオドメトリが壊れると(M4 の試行 2 で 13 m ずれた)戻らない。転倒は固定のバグ(§6)を直してから出ていない。

そのほかに直したこと:
- ワーク台は種類ごとに kinematic な剛体で用意し、置くときに姿勢を書き込む。LiDAR のレイキャスト用メッシュ(倉庫を 1 つにまとめたもの)に
  置いた台の三角形を足して作り直す(`RollingLivoxSensor.set_extra_geometry`)。台が `/scan` と Nav2 のコストマップに出る。
- `weld_once` は最初にプランニングシーンの物体を全部消す。プロセスごとに作り直すので、前のワークの `plate` が `disc` と重なって残っていた。

残っている課題: Nav2 が「進めない」(`Failed to make progress`)で中断することがある(試行 3 の line で 2 回。3 回目で到着)。
低速が効かない歩行ポリシーと MPPI の組み合わせ。デモの所要はシム時間で 1 ターゲット 2〜6 分。

### 12.4 M4.1 で分かったこと(しゃがみ、台 0.05 m)

- 届く距離(`reach_check`、胴体 0.13 m、ロール 12 刻み): line 0.48〜0.70、square 0.53〜0.59、circle 0.52〜0.59 m。
  0.53〜0.58 m は y ±3.5 cm × yaw ±0.07 rad でも全周届く。立ったとき(台 0.40 m)より遠い。
- `weld_once`: 始点のロールを先に決め、アプローチはそこからトーチ軸に沿って 3 cm 引いた姿勢にした(LIN は平行移動だけ)。
  LIN のゴールは関節角で渡す(姿勢で渡すと Pilz が終点を別の IK 解で解き、joint1 が 31 rad/s で拒否された)。
- プランニングシーンに床を足した(地面の 2 cm 下)。胴体が低いと PTP でトーチが床をかすめうる。
- トーチ先端から TCP までのワイヤ(15 mm)を見た目だけ描いた。描かないとノズルが宙に浮いて見える。
- 誤差の内訳を見るため、溶接線からの平均のずれベクトルも出す(しゃがむだけのときは z -8.6 mm で胴体の傾きと分かった)。
- `arm.launch.py` の spawner は `/clock` を 120 s 待つ。Isaac より先に起動すると既定の 10 s × 3 回で諦め、腕のコントローラが無かった。
- 自分の端末で動かすとき: `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`(Isaac 側と揃える)、`CYCLONEDDS_URI` は外す。

残っている課題: 0.05 m の台は `/scan` の高さ帯(0.06 m〜)より低く、Nav2 から見えない(3 回の試行では踏まなかった)。

## 13. 決定事項(2026-12-07)

| 項目 | 決定 |
|---|---|
| ブランチ | `feat/arm` から `feat/arm-moveit`。feat/vlfm から ROS ブリッジ・Nav2・MID-360・地図作りを取り込む |
| LiDAR 位置 | Go2 と同じ考え方で胴体の鼻先(§7) |
| デモ中の転倒 | シムをリセットしてやり直す |
| デモの長さ | ターゲット 3 回で終了、誤差を集計 |
| 地図作り | VLM なしのフロンティア探索、複数回の走行を積み上げ(§7) |
| apt | MoveIt / topic_based_ros2_control / Pilz はインストール済み(2.5.10 / 0.2.0) |

## 14. 未決事項(実装中の検証で決まる)

1. ~~倉庫 USD がそのまま使えるか~~ → **使える**(M1、2026-12-07): `full_warehouse.usd` は 3473 メッシュ全部に CollisionAPI 付き、
   床 z ≈ 0、範囲 x -28〜8 m / y -41〜33 m。初回ロード 151 s(クラウド取得込み)。スポーン地点の選定は M3
2. ~~TopicBasedSystem が余分な関節名を無視するか~~ → **無視する**(`topic_based_system.cpp` の read() が URDF の関節名で照合)。
   `/sim/joint_states` 1 本で足りる
3. ~~ワーク台の高さ、アプローチ距離~~ → **台 0.40 m、d = 0.50 m**(ワーク原点から胴体まで)。届く幅は d = 0.49〜0.53 m
   (`reach_check`、0.45 と 0.57 では square が半分しか届かない)。ナビの誤差(数 cm)はこの幅とほぼ同じなので、
   **M4 では到着後に `/sim/target_pose` で到達性を確かめ、外れていれば少し歩いて寄り直す**仕組みが要る。向き(yaw)の誤差も同様
4. ~~トーチ先端とターゲットの衝突判定の外し方(ACM)~~ → ACM は使わない。ノズルを先細りにした(§5.4)
5. ~~F1(実行中の土台固定)で 1 cm に収まるか~~ → **収まる**(M3、2026-12-08): 外力クランプで胴体のずれ 0.3 mm 以下、
   溶接線からの最大誤差 0.53 mm 以下(§6)
6. ~~Aliengo の歩行ポリシーが環境内で転ばずに歩けるか~~ → **平らな通路なら歩ける**(M3、2026-12-08)。
   床の低い散らかりは見えないと転ぶので、scan の帯を床 0.06 m まで下げた(§7)。転んだ走行は地図をスナップショットまで巻き戻す
