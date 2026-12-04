# 決勝戦専用システム — Work実装引継ぎ（2026-12-04）

## 1. 目的と変更範囲
新規の決勝戦専用Webアプリ。対象券種は2車単・3連単のみ。全対象決勝戦を推論対象とする。既存本家ハルキュー https://haruq-rider-bank.kuwawa01.chatgpt.site/ とラボキュー https://laboq.kuwawa01.chatgpt.site/ を画面・日付取得・並び・レース選択・収支・PWA実装の参考とし、既存サイト、本番ブランチ、既存デプロイ、学習済みモデルは変更しない。新規アプリの名称・公開先はユーザー指定に従う。未指定なら別プロジェクトのプレビューを作り、既存サイトに上書きしない。自動投票は対象外。

## 2. 固定する研究資産
リポジトリ: https://github.com/yuhevita-wq/keirin-market-analysis-
ソース基点: research/finals-allocation-v11 （ワークフロー作成コミット 9ee9dc603bbe3564e27a2b2ede60c2b6f57398b9）
このコミットに含まれる研究コードを使用する。再学習、独自の競輪予想ルール、閾値・係数・候補生成ロジックの改変は禁止。

| 段階 | Actions run | artifact ID / name | 使用内容 |
|---|---|---|---|
| V2 | 47125474998 | 15734577122 finals-only-v2-research | model.joblib, frozen.json, report.json |
| V2 fixture | 47125474998 | 15731554771 finals-prepared | items.joblib, manifest等 |
| 対戦・連係履歴 | 47226118015 | 15784650456 finals-pair-history-sqlite | pair_history.sqlite |
| V5 特徴量 | 47229293094 | 15785653780 relationship-prepared | folds.joblib, manifest.json |
| V5 時系列予測 | 47229293094 | 15786111542 relationship-role-conditional | role-conditional/validation.joblib |
| V5 モデル | 47229293094 | 15786516736 finals-v5-relationship-report | candidate_model.joblib, frozen.json, holdout_predictions.joblib |
| V9 2車単 | 47269409030 | 15810117070 relevant-2shatan | 2shatan/models.joblib, frozen.json, ranked_hypotheses_*.json, 候補群 |
| V9 3連単 | 47269409030 | 15809554660 relevant-3rentan | 3rentan/models.joblib, frozen.json, ranked_hypotheses_*.json, 候補群 |
| V10 2車単 | 47273319937 | 15811358941 selection-2shatan | 2shatan/models.joblib, frozen.json, report.json, *_tickets.json |
| V10 3連単 | 47273319937 | 15812876039 selection-3rentan | 3rentan/models.joblib, frozen.json, report.json, *_tickets.json |
| V11 2車単 | 47279521135 | 15814024575 allocation-2shatan | 2shatan/policy*/model.joblib, report.json, allocations_budget*.json |
| V11 3連単 | 47279521135 | 15814507158 allocation-3rentan | 3rentan/policy*/model.joblib, report.json, allocations_budget*.json |
| V11 総括 | 47279521135 | 15814878887 finals-v11-allocation-summary | summary.json |

Actions URL: https://github.com/yuhevita-wq/keirin-market-analysis-/actions/runs/<run ID>
取得後、zip実体・内部ファイル一覧・ハッシュ・ライブラリバージョン・モデル対応を記録。成果物が失効/取得不能なら明示し、架空のモデルや代替学習で補わない。モデルのダウンロードには認証が必要。秘密・トークン・個人情報を公開ソース/クライアント/ログに含めない。pickle/joblibは上記の信頼済み成果物のみサーバーでロードする。

## 3. 推論パイプライン
Python 3.11 / numpy 1.26.4 / scipy 1.13.1 / scikit-learn 1.5.2 / joblib 1.4.2（V9〜V11ワークフローと同じ。V2/V5は各ワークフローも照合）。
1. 出走表から競走ID、日付、場、級班、レース種別、車番、選手識別情報、得点、脚質、期別、決まり手、S/B、着回数、着内率、宣言並びを正規化。開催内の既終了レース履歴を推論時点以前のものだけ使用。ライン不明を勝手に単騎扱いしない。
2. research/finals_only_20261203/research_v2.py: make_features の特徴量順序、全3着順列、pattern、ctxを再現。model.joblibのpodium_model、structure_model、temperature、structure_mixを logits / structure_prob / adjust に適用。
3. research/finals_relationship_v5/prepare.py: feature_raceの対戦/ライン/役割/残差/3者特徴量を再現。candidate_model.joblibのcandidateとfrozenから選択済みblock/kind/strengthを取得し、learn.py predict / combine_probs を適用。選択はrole-conditionalの学習済み補正。数値を手書きで置換しない。履歴は厳密に過去日、同級班、同一識別ルール。
4. research/finals_joint_v6/train.py build の券種別周辺確率と特徴量を再現（V6の購入判定は使わない）。
5. research/finals_relevant_v9/learn.py: build, mass_prefix, 学習済みpreprocessor/coefficients/selectedを使い、V9補正確率を生成。selected.modelがbaselineなら補正しない。それ以外はsoftmax(log(q_ticket)+変換済み特徴量@係数)とmerge_prob。V10の凍結policyが指定するcore/addプロファイルに従い、V5コアとV9追加候補の和集合を生成。候補数やプロファイルを独自変更しない。
6. research/finals_selection_v10/train.py: features / predictions / sequence / count_for。models.joblibのmodelとfrozenをロード。policy=[profile,[pn,gn,mode],k]を使用。整数kまたはev*方式を忠実に再現。V9候補群の外から車券を足さない。着順の順序は厳密に保持する。
7. research/finals_allocation_v11/train.py: 同一policyのモデルをaliasesとrecord.policyで照合。features / pad / weights / integer_allocateにより、指定のbudget multiplier (2,3,5) と凍結selectedのname/shrinkで配分。selected=nullなら均等購入。1点100円の場合は均等のみ。全買い目を残し100円単位、総額一致。未学習の予算に外挿しない。研究用1点相当100/200/300/500円の選択と総額表示。投票機能は作らない。
8. 表示用の実オッズはページ取得時点のものを別フィールドに表示。V2/V5/V9/V10/V11は締切前オッズを特徴量に使っていないため、オッズで買い目・配分・閾値を再計算しない。推定配当・推定価値と実オッズを混同しない。
9. 結果確定後、別経路で正解組番・実払戻額を取得し、車券×投資額の収支を計算する。順序付き券種として扱い、100円当たりの配当×購入単位。還元なし/5%仮定を分け、未確定結果を外れとしない。

### 重要：研究コードの未来レース対応
研究関数は教師ラベル/配当を要求するものがある。make_features の combos.index(r["podium"])、V5 feature_race の現在レースのDB照合、V6 buildのy/pay、V9 buildのtargetなどをそのまま未来入力に適用できない。実装は学習と推論を分離し、同じ特徴量計算・順序・欠損処理の推論専用関数にする。正解着順や払戻のダミー値を入れて通すことは禁止。
V5は過去データベース内の当該レース出走者照合に依存するため、未来レースの識別は実出走表の選手識別キー/級班を検証して過去履歴と照合する必要がある。未来レースの現行DB未収録だけで全選手の履歴を欠損にしてはいけない。過去履歴の取得・更新は既存許諾済みデータ源を確認し、日付・識別・級班の整合と推論時点を守る。推論用adapterを作る場合は研究との違いを監査記録に残す。履歴が不足する場合は不足を表示し、根拠のない値や現在結果を使わない。
V2 開催内の前走履歴やV5対戦履歴については、ライブデータの完全な同等性はまだ未確認。これらは実装時の重要作業であり、単なるUI置換ではない。

## 4. モデルの選択・成績表示
各券種のV10 frozen の selected / highest_hit_profitable / diagnostic_best_by_count を明示的な実験モデルとして登録し、V11のrecord.policy/aliasesに紐付ける。ユーザーは最終採用モデルを指定していないため、最終期間の成績だけで勝手に一つを採用しない。既定選択は開発期間で凍結した selected（ただし「推奨購入」「黒字モデル」と呼ばず実験モデル）。別モデルはユーザーが選択できるようにする。切替は画面上で見えるボタン、同じ券種のモデルは同時合算しない。以下は比較表示する主要研究モデル（最終期間324R、5%還元仮定）。

| モデル | V10 policy / alias | 的中率 | 回収率 | V11結果 |
|---|---|---:|---:|---|
| 2車単開発選択 | selected/countev0.75, core0.85-add0.25, tree_blend/poisson0.99/value, ev0.75 | 15.74% | 86.67% | 均等 |
| 2車単3点（開発最高的中黒字候補） | highest_hit, core0.7-add0.75, tree_blend/poisson0.99/value, 3 | 20.99% | 88.44% | 2倍予算で91.41% |
| 3連単開発選択 | selected/count2, core0.25-add0.25, log0.03_blend/poisson0.99/value, 2 | 9.57% | 96.99% | 均等 |
| 3連単3点 | count3, core0.25-add0.25, log0.15_blend/poisson0.99/value, 3 | 11.11% | 107.67% | 均等（最大配当除外で赤字） |
| 3連単平均6.78点 | countev1.0, core0.55-add0.5, log0.03_blend/gamma/value, ev1.0 | 18.83% | 100.65% | 均等（最大配当除外で赤字） |
| 3連単4点 | count4, core0.7-add0.25, log0.03_blend/ensemble/value, 4 | 12.35% | 93.72% | 2倍予算で96.49% |

3連単3点の最終収支は1点100円で+7,460円、最大配当除外−22,650円。平均6.78点は+1,425円、最大配当除外−21,195円。2車単は最終黒字なし。資金配分自体で黒字化した条件なし。V11では2車単54条件中15が開発通過、8が最終で改善、3連単54条件中28が開発通過、23が最終で改善。上記の成績を利益保証とみなさない。独立した未知期間ではない。G1/G2/G3について最終検証の裏付けがないので、対応可能であれば参考表示に分け、F1/F2と成績を混ぜない。未検証レース種別を「学習済み」と表現しない。

## 5. Web画面 — ハルキュー/ラボキューの良い部分を再現
既存サイトを実際に確認し、許可されたソースが利用可能なら取得・並び・配当・日付/PWA実装を参考にする。見た目だけの仮データアプリは不可。
- モバイル優先。日付選択（過去・当日・取得可能な未来）でその日の決勝一覧を取得し、自動計算。進捗=完了件数/対象件数、取得・推論・結果エラーを区別。未来日データ未公開と取得エラーを区別。
- 開催場ボタン、決勝のレース番号ボタン。選択したレースだけ詳細表示。当日全Rの買い目を縦に並べない。
- 上部に日付/開催場/レース種別/発走時刻/並び/出走表。出走表は車番順、ラインは実際の順序。
- 2車単、3連単の両ブロックを同一画面で見せる。車番は順序付き「1-2」「1-2-3」。フォーメーション表記する場合は展開済み組番集合が完全一致する場合のみ、誤った組合せを増やさない。重複排除、実点数、各100円単位の配分・総額、推定確率（推定であることを明示）、取得済み実オッズと取得時刻を表示。研究候補群は別の詳細欄で確認可能、購入点数に加算しない。
- モデル選択・資金配分選択を画面上で明示。未学習予算に独自配分しない。
- 結果確定後も同じ予測を表示し、的中/不的中・実払戻を反映。過去レースで結果を見た後の推論は「過去再計算」と表示し、当時の発走前予測を装わない。発走前予測はモデルバージョン・入力時刻・入力ハッシュ付きで保存。再計算は元記録を上書きしない。
- 場別と日合計の実証収支（モデル別/券種別、投資・払戻・純利益・回収率・的中R数）。未確定/データ欠損は分母と未計上数を明記。還元なし/5%仮定を区別。異なる実験モデルの収支は混ぜない。
- 既存本家の印、バンク条件タブ、過去データ切替は移植しない（本研究に存在しない）。
- PWA：manifest、適切なアイコン、start_url、scope、HTTPS、service worker、更新処理、実機インストール可能性を確認。予測APIの古いキャッシュを誤表示しない。
- 実データ取得・推論API・結果照合を独立させ、Pythonモデルはサーバー側に配置。必要に応じてフロントと推論サービスを分け、モデルのサイズ/依存関係/実行環境に合う配置を採用。Vercel等の制約を確認し、無理なクライアント移植や係数簡略化はしない。

## 6. 再現確認（公開の必須条件にはしない）
V2/V5/V9/V10/V11 の実成果物と固定過去レースを照合し、parity.json に差異・原因・未確認を記録する。研究コードと同じバージョンのモデルで、確率ベクトル、候補集合、順序付き買い目、点数、資金配分、投資・払戻を検証。V11の既存324Rの買い目再現監査は成功済みだが、Web版実データ取得からの完全再現は未実施。
未来レースの推論テスト（正解・配当なし）、当日、過去、並び欠損、取得失敗、締切前/結果確定、再取得、重複防止、予算総額一致、モバイルPWAをテストする。
監査上の差異は明示し、監査自体を公開の新たな必須条件にしない。ただし実データ/モデル未取得、推論不能時は正常動作と偽らず、該当機能を明示的に未稼働にする。

## 7. Work完了時の納品
新規アプリのURLまたはプレビュー、実装ソース/コミット、取得データ源、モデル資産/ハッシュ、実際に動いたレース例（未来/過去）、未実装・差異、parity.json、日合計収支とPWA動作の確認結果。既存2サイトには変更なしと確認。収益性の保証はしない。
