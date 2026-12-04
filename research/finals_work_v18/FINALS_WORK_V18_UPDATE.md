# 決勝戦専用AI — V18 条件196への更新指示
2026-12-05 / 既存アプリ更新。再学習禁止。

## 1. 対象と採用仕様
更新対象は https://keirin-finals-ai.kuwawa01.chatgpt.site/ の既存アプリだけ。
新規アプリを作り直さない。本家ハルキュー・ラボキュー・他のアプリを変更しない。
**3連単の現行買い目ロジックだけを第18回の条件196へ置換し、これを既定の表示・収支計算に使う。**
2車単の現行モデル・買い目・配分・設定は維持する。V18は3連単のみの研究。
3連単は均等100円/点が学習時の仕様。V11の旧買い目専用資金配分モデルを新しい集合へ流用しない。
現在の画面、日付、取得、並び、開催場、レース選択、進捗、結果、実オッズ、日合計収支、PWAは維持。旧3連単モデルの予測記録は履歴として残し、新モデルと収支を混在させない。
本指示にないUI変更、独自の点数制限、オッズ制限、フォーメーション制限、再学習、係数の変更、代理モデルは禁止。

## 2. 固定コード・成果物
repo https://github.com/yuhevita-wq/keirin-market-analysis-
V18研究ソース固定コミット: bafb4d5beea51d3d396d45f0a8ee046362ad8dc8
V17修正版コミット: ffd62c9fe1a054b09478777fcd6f915e1e937413
V11ソース固定コミット: 9ee9dc603bbe3564e27a2b2ede60c2b6f57398b9
新しい推論専用adapter固定コミット: 6cf3626e450fe8f2e3c3175747e42994999855f6
adapter: research/finals_work_v18/infer.py
https://github.com/yuhevita-wq/keirin-market-analysis-/blob/6cf3626e450fe8f2e3c3175747e42994999855f6/research/finals_work_v18/infer.py
Python 3.11 / numpy 1.26.4 / scipy 1.13.1 / scikit-learn 1.5.2 / joblib 1.4.2。
全import依存ディレクトリを構造を保持して配置。Pythonサーバー側で信頼済みjoblibをロードする。ブラウザ上の簡略モデルへの変換は不可。

| 段階 | run | artifact ID | artifact名 | 配置・用途 |
|---|---:|---:|---|---|
| V2 | 47125474998 | 15734577122 | finals-only-v2-research | 既存V2モデル |
| V2 fixture | 47125474998 | 15731554771 | finals-prepared | 研究用 |
| V5履歴 | 47290571011 | 15819662723 | finals-v12-repaired-history | pair_history.sqlite, manifest.json |
| V5 fixture | 47229293094 | 15785653780 | relationship-prepared | relationship_prepared/ |
| V5 OOF | 47229293094 | 15786111542 | relationship-role-conditional | v5_validation/ |
| V5 model | 47229293094 | 15786516736 | finals-v5-relationship-report | v5_final/ |
| V9 3連単 | 47269409030 | 15809554660 | relevant-3rentan | v9/3rentan/models.joblib |
| V10 3連単 | 47273319937 | 15812876039 | selection-3rentan | v10/3rentan/models.joblib |
| V17 | 47335654904 | 15840933480 | finals-v17-marginal-3rentan | v17/model.joblib |
| V18 | 47355030482 | 15853535976 | finals-v18-calibration-3rentan | v18/model.joblib, report.json, frozen.json, holdout_policy196.json |

V17 model.joblib SHA256: 76618aeb93fb77bda07cb3b276715ed2be59ba5cb1382b573e9fa62122b8e852
V18成果物取得: https://github.com/yuhevita-wq/keirin-market-analysis-/actions/runs/47355030482/artifacts/15853535976
V17成果物取得: https://github.com/yuhevita-wq/keirin-market-analysis-/actions/runs/47335654904/artifacts/15840933480
V18成果物のメタデータ上の有効期限は2027-03-04 14:32:30 UTC。早めに認証して取得し、実ファイルを永続ストレージへ保管する。zipと展開後のファイルhash・ソースコミットを記録。認証情報をログ/クライアント/リポジトリに含めない。
既存V2/V5/2車単資産の詳細:
https://github.com/yuhevita-wq/keirin-market-analysis-/blob/4b826abc678a055970b677b4025ffa57878f0012/research/finals_allocation_v11/FINALS_WORK_HANDOFF.md
履歴修復指示:
https://github.com/yuhevita-wq/keirin-market-analysis-/blob/c9f9cea71b3ee750cce737b292517c87222856c5/research/finals_allocation_v11/FINALS_WORK_DATA_REPAIR.md
V5加工済みDBを使用し、v5_expected 1,146,779件をサーバー上で確認する。古い未加工DBへ戻さない。

## 3. 正確な推論
現在の動作するV2/V5推論APIを利用し、結果確定前の実出走表・並び・履歴から全順列の a を作る。
a の必要なキー:
- r: rid,date,group,es,lm（学習時と同じ車番キー、選手特徴、実ライン位置）
- c: 全順序付き3着候補（配列の行順は p,q,pat,X と厳密一致）
- p: V2の全候補確率、q: V5 role-conditional補正確率、pat: V2 pattern番号
- X: role,duel,line,residual,triple の各V5特徴行列
V2/V5の前処理・特徴順・学習済み係数・履歴照合は既存修復版を保持。対象レースの結果や払戻が未取得でも予測可能。未来レースIDが履歴DBに存在しないことは欠損扱いにしない。
adapterの load_assets(base) を起動時に一度実行し、predict(a,assets) を呼ぶ。predictはV6/V9/V10を再構成し、V17/V18を学習なしで実行する。V17特徴190列、V18特徴265列。全合法組番を評価（7車210通り、9車504通り、実出走人数に応じた順列）。V10の旧2点policyはV17入力の互換に必要なため内部に残すが、**最終買い目の絞り込みには使用しない**。
V18 frozen.json の selected は条件196ではない。ユーザー指定の frontier ID=196 を明示的に固定し、specs()[196] == ("consensus","conditional:0.03","q99") を検証する。他の「selected」や回収率上位を自動選択しない。

厳密な計算:
- v17.make_input -> v17.predict (v17/model.joblib["model"])
- v18.calibration_input -> v18.predict (v18/model.joblib["model"])
- p = p["conditional:0.03"]
- g = g["learned:q99"]（q99補正モデル3種類と条件付き払戻tree7/15の中央値）
- d = d["learned:q99"]（q99のdirect/factor補正6種類と直接収益tree7/15の中央値）
- gross = minimum(p*g,d) （100円単位の推定総払戻）
- v17.select(gross) を変更せず呼ぶ。gross > 0.95 をすべて選択。2点未満なら gross 降順の未選択から必要数を補う。安定sort、重複なし、順序付き組番、最終出力は元の辞書順インデックス昇順。
0.95は5%還元を仮定した100円券の純費用。新たな利益閾値ではない。点数上限なし。2〜23点は研究実績であり制約ではない。平均7.97点も固定禁止。
実オッズは従来どおり表示用とし、V18推定値を実オッズと誤認させない。オッズによる追加カット、実オッズをモデル入力にする変更は禁止。
adapter出力には tickets,point_count,stake_yen,forced_minimum,probability_mass,candidates,model_hashes が含まれる。候補の内訳は必要なら詳細情報に使用し、最終買い目に追加しない。
フォーメーションへの圧縮は展開集合が厳密に同一のときだけ。余計な組番を生成しない。
資金配分はこの新しい買い目で未学習。均等100円/点を標準にし、既存投資額指定を残すなら均等倍額のみとし、最適配分を装わない。

## 4. 再現結果と制約
条件196の研究結果（324決勝戦、1点100円、還元5%）:
的中41/324、12.6543%、平均7.972222点、最少2/最大23、投資258300円、払戻354230円、還元12915円、純利益108845円、回収率142.1389857%、最大日次ドローダウン77300円。
還元なし回収率137.1389857%、最大払戻除外の純利益 -8615円、最良日除外 -12465円。
開発2期間は70.0084%、95.9333%。最終検証は既に繰り返し使用した期間であり、未見の独立検証ではない。採用はユーザーの研究判断であり、頑健な黒字モデルとして確定したわけではない。G1/G2/G3への有効性未検証。
推論adapterの固定fixture照合:
https://github.com/yuhevita-wq/keirin-market-analysis-/actions/runs/47363231588
このジョブはラベル無しV2/V5出力からV6/V9/V10/V17/V18を呼び、324Rの保存済み組番と収支を照合する。成果物 finals-v18-work-parity の parity.json を取得し、結果を確認する。初回はV10 policyのtuple/list型の比較で停止。値や学習モデルを変えずJSON正規化する修正を適用済み。修正版は起動確認のみ、完了未確認。これはライブ出走表取得からV5までの完全再現ではない。差異は記録し、公開の追加必須監査条件は設けない（モデルを実際にロードできず全件未計算の状態は正常動作としない）。

## 5. 既存アプリ更新時の確認
1. 現行アプリのソースとデプロイを特定し、更新前のコミット、モデル、画面動作を控える。既存V2/V5の履歴修復と未来レースの取得処理を壊さない。
2. V18成果物を実サーバーの推論プロセスが読めるようにし、hashと実ロードを確認。
3. 過去・当日・出走表が公開されている未来の決勝を対象に、実出走表→V2→V5→V9→V10→V17→V18→表示まで段階別の件数と失敗理由を確認。結果未確定のままで予測するテストを行う。fixtureの保存済み買い目を表示するだけの実装は不可。
4. 3連単はV18-196の組番と実点数、均等投資・実オッズ・結果・収支を表示する。旧V11の3連単2点を最終表示しない。2車単は変更しない。過去日再計算と発走前予測の区別、モデル別の収支記録を維持。
5. 当日合計の投資・払戻・回収率・収支は新3連単の実点数で計算。未確定を外れ扱いしない。5%還元は別表示。PWA・日付・並び・進捗・レース選択の既存機能を維持。
6. 完了報告に公開URL、ソースcommit、モデルhash、採用policy、実推論例、処理件数、未計算理由、照合差異、2車単と既存サイトの不変更を含める。未確認の稼働を成功と報告しない。
