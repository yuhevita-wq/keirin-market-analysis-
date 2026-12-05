# 決勝戦専用AI — V20棚卸し反映・均等配分固定
対象: https://keirin-finals-ai.kuwawa01.chatgpt.site/
ユーザー決定: 第20回の棚卸し結果を反映し、資金配分は均等。V21の学習配分は採用しない。新規アプリではなく既存の決勝戦アプリを更新する。

## 1. 更新範囲
3連単のみV18-196からV20の v18_head_context 除外refit（V19 factor_offset除外とV18 race_context除外を含む）へ置換する。
2車単・画面・日付・実出走表・並び・過去当日未来取得・進捗・実オッズ表示・結果/収支/PWAは維持する。本家ハルキュー、ラボキュー、別アプリは変更禁止。
全対象決勝、全合法順序付き3着候補、最低2点、上限なしを維持。平均6.44点は結果であって制約ではない。均等100円/点が研究仕様。現行の1点金額指定を維持する場合は全点同額の100円単位倍額のみ。選択・点数に資金額を反映しない。V21 allocation_model.joblib、払戻平準化・旧V11配分モデルはこの3連単に組み込まない。
再学習、係数簡略化、独自ルール、オッズ閾値、固定点数、買い目の上限は追加しない。

## 2. 固定資産（取得するファイルを取り違えない）
repo: yuhevita-wq/keirin-market-analysis-
固定ソース: eb92d2a776e91324ffdf29e50a8997833783a5af
推論adapter: research/finals_work_v20/infer.py
https://github.com/yuhevita-wq/keirin-market-analysis-/blob/6f59962c6ba03c2a79878edf5e8b9dee37b335b4/research/finals_work_v20/infer.py
Python 3.11, numpy 1.26.4, scipy 1.13.1, scikit-learn 1.5.2, joblib 1.4.2。ディレクトリ構造を維持してimport依存（前回V18 adapter、V2/V5/V6/V9/V10/V11/V17/V18）も配置。
V20の最終モデルは第21回の資金配分比較時に同じ学習コード・特徴マスクで再生成され、V20保存組番324/324完全一致を確認して保存されたもの。**V21 artifactの composition_model.joblib だけが今回の新規モデル資産。allocation_model.joblib は不要。** V18の旧 model.joblib と取り違えない。

| 資産 | run | artifact ID / 名称 | 必要ファイル・配置 |
|---|---|---|---|
| V9 3連単 | 47269409030 | 15809554660 relevant-3rentan | v9/3rentan/models.joblib |
| V10 3連単 | 47273319937 | 15812876039 selection-3rentan | v10/3rentan/models.joblib |
| V17 | 47335654904 | 15840933480 finals-v17-marginal-3rentan | v17/model.joblib |
| V20棚卸し済みモデル | 47463412470 | 15908302528 finals-v21-allocation | v21/composition_model.joblib, composition_parity.json |
| V20照合用結果 | 47460378442 | 15907500691 v20-refit-v18_head_context | v20_expected/refit_v18_head_context_rows.json |
| V5修復済み履歴 | 47290571011 | 15819662723 finals-v12-repaired-history | 現行 pair_history.sqlite, manifest.json |

新モデル取得URL:
https://github.com/yuhevita-wq/keirin-market-analysis-/actions/runs/47463412470/artifacts/15908302528
照合用結果:
https://github.com/yuhevita-wq/keirin-market-analysis-/actions/runs/47460378442/artifacts/15907500691
ファイルSHA256（展開後）:
- v9: d0327cb63e97a16aaf3b1f33980e5be0a2cfa0bd0677fe89ed40baa28e861592
- v10: b999231a8297433a11edd0aa24137434383c902e087d8bed37c3ad0f0fd26a76
- v17: 76618aeb93fb77bda07cb3b276715ed2be59ba5cb1382b573e9fa62122b8e852
- composition: f91b9137a355368197bc9992ebe427b3dd1ee3c9f8078e95fec69eebd9547920
成果物の有効期限: 新モデルartifactは2027-03-05T01:45:48Z。認証取得・展開し、サーバー永続ストレージへ保管。秘密情報を公開しない。取得不能なら代替学習・偽モデルに置き換えず明示。
既存V2/V5データ復元、入力契約、履歴照合は前回の指示を維持:
https://github.com/yuhevita-wq/keirin-market-analysis-/blob/aca7027a72fea9ba90cd57a38ff058d631d26788/research/finals_work_v18/FINALS_WORK_V18_UPDATE.md
https://github.com/yuhevita-wq/keirin-market-analysis-/blob/c9f9cea71b3ee750cce737b292517c87222856c5/research/finals_allocation_v11/FINALS_WORK_DATA_REPAIR.md
V5期待値履歴 v5_expected 1,146,779件を含む復元済みDBを維持。現行レースがDBにないことと過去履歴がないことを混同しない。

## 3. 厳密な推論
既存V2/V5のラベル無し出力 a をそのまま使用。新 adapter の load_assets(base) で4つの実モデルのhashを検証して一度ロードし、predict(a,assets,unit_yen=100) を呼ぶ。既存V18 adapter の clean_v5 / v10_live を再利用する。
V17.make_input 190特徴→V17.predict→V18.calibration_input 265特徴までは従来通り。
V18の最終補正入力から0始まり列228:235 と256:265（終端含まず）の16列のみを除外、249列とする。V18.group_featuresを同じマスク適用済みXと元の確率・順序付き1,2着groupで再計算する。GXは499列。GPは変更なし。全265列を学習した旧V18モデルに削除した特徴を入れない。V20 composition_model.joblib の model に入れる。
- p = p["conditional:0.03"]（1,2着prefix補正および3着条件付き補正は両方維持）
- payout = g["learned:q99"] = q99:0.03, q99:0.15, q99:0.75, tree:q99:7, tree:q99:15 の中央値
- direct = d["direct:q99:0.03"], d["direct:q99:0.15"], d["direct:q99:0.75"], d["tree:q99:7"], d["tree:q99:15"] の中央値
- 旧 d["learned:q99"] は factor:q99:0.03/.15/.75 を含むため使用禁止
- gross = minimum(p*payout,direct)
- v17.select(gross) をそのまま使用。gross>.95 の全候補、2点未満なら安定順位で補完。点数上限なし。最終組番は元のインデックス順。
- 全組番同額。購入額=点数×1点金額。結果/実払戻は予測後だけ使用。実オッズをモデル入力・追加フィルタにしない。推定払戻は実オッズと明確に区別。
- V10の旧2点policyはV17の入力互換用のみであり最終候補を制限しない。
- 組番フォーメーション表記は展開集合一致の場合のみ。重複排除・順序保持。
- 新モデルID V20-head-context-uniform で記録し、旧V18予測履歴を上書きしない。新旧モデル収支の混在禁止。

## 4. 研究の期待結果と照合
324決勝戦、均等100円、5%還元仮定:
2085点、平均6.435185点、40的中、的中率12.345679%、投資208500円、払戻369690円、還元10425円、純利益171615円、回収率182.3093525%、還元なし177.3093525%、最大日次ドローダウン47120円、最大払戻除外54155円。
第21回で上記の組番324/324一致を確認済み。
新しいラベル無し推論adapterの再現確認:
https://github.com/yuhevita-wq/keirin-market-analysis-/actions/runs/47464806452
parity.json の結果を取得する。指示書作成時は起動確認のみ。fixtureからV6/V9/V10/V17/V20までを比較する検証であり、ライブデータ取得やV2/V5の再構築は別途実アプリで確認する。
開発期間で相対改善したが、旧検証期間を反復利用しており独立した未知期間の利益は未確認。検証成績を保証と表示しない。G1/G2/G3の有効性は未検証。

## 5. 実アプリ作業
まず現行稼働版のcommitと設定・モデルIDを記録し復旧可能にする。既存の正常なデータ取得/V2/V5/2車単を保持し、新モデルとadapterを3連単APIのみへ接続する。
日付選択、当日進捗、開催場、レース番号、出走表と並び、未来公開済み決勝の取得、確定前の買い目、結果後の配当と日合計収支、PWAを実データで確認。結果のないレースに架空着順・配当を入れない。過去の再計算と発走前予測を区別。
旧3連単のキャッシュで新モデルの結果を代用しない。モデルID/hash付きキャッシュに分離、更新前の予測履歴は保持。新3連単の実点数で均等投資と収支を計算、還元を別表示。未確定は外れ扱いしない。
過去・当日・未来の対象全決勝を確認し、実対象数・段階別処理数・未計算理由を記録する。照合差異は記録し、公開の追加必須監査条件とはしないが、モデル未ロードや全件未計算を正常と報告しない。
完了報告は公開URL、commit、実ロードしたhash、採用モデルID、買い目/均等金額の実例、照合結果、実データ処理件数、未確認点、2車単/既存サイト不変更を含める。
