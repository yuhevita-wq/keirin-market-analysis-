# HARUQ ATLAS v1.0

HARUQ CORE（予測エンジン）に対する独立した競輪データ基盤の名称。原本データ、暗号化オッズ、既存モデル、本番アプリは変更しない。対象範囲は2021年1月1日以降。秘密鍵不要のデータは2027年1月1日まで収録（下記、確定オッズ付き原本の期間は `full_archive_index.json` を参照）。ガールズ除外方針。

## 源泉と監査済み実数（2026-12-30）

* `../result_universe_v2/` と `../audits/result_universe_merged_v2.json`: 2021〜2026年6月の検証済み着順136,906R。新規48,739R、既存との矛盾0。
* `../odds_ciphertext/` と `../audits/odds_seven_bet_archive_count.json`: 2021〜2026年6月、暗号化7券種保存134,336R以上（厳密なユニーク件数は復号照合が必要）。
* `../odds_universe_v1/`, `../audits/odds_census_coverage.json`: 2021〜2026年6月、完全な3連単・3連複の価格グリッド99,310R（監査時点）。
* `../audits/historical_training_coverage_v1.json`: 旧監査時点で着順+使用可能な出走表92,035R、公開ラインが出走選手をカバー88,077R、全員得点87,862R、数値払戻87,201R。
* `../rider_condition_2025_202610_full/`: 2025年1月〜2026年10月、出走表45,680R、選手出走325,495行。氏名・県・期による選手キーは暫定。
* `../all_classes/`: S級・A1/A2・A3・グレード別原本への整理入口。原本との重複を加算しない。
* **2026年11月を含むフルレース保存庫をATLASの正式ソースに統合。** [機械可読インデックス](full_archive_index.json) は、GitHub Actions run 47316832262 により暗号化ファイルの読み戻し・完全な日付・ユニーク race_id を検証済みの23か月カタログを参照する。2025-01〜2026-11で46,000R（未取得2,271R、重複0）。11月は30日・1,931R、未取得117R。原本は暗号化したまま非公開ドラフトリリースに保持。各件数は重なりがあり足し算禁止。

## スキーマ

- race: race_id, race_date, track, meeting_grade, race_no, race_type, start_time, deadline, entry_count, predicted_line_formation, line_status, provenance.
- entrant: race_id + car_no, player_name, prefecture, age, term, class, style, gear, score, s_count, b_count, nige_count, makuri_count, sashi_count, mark_count, first_count, second_count, third_count, outside_count, win_rate, top2_rate, top3_rate, line_id, line_position, line_size, line_role, prediction_mark, evaluation.
- result: race_id + car_no, finish_position, finish_text, margin, last200, winning_method, sb, result_comment, provenance.
- odds: race_id + ticket_type + combination + odds_phase, odds, market_rank, odds_status, total_votes, odds_as_of, provenance. 7券種は2枠単/複、2車単/複、ワイド、3連単/複。未発売・取消・幅のある価格を通常の単一数値に捏造変換しない。
- payout: race_id + ticket_type + combination, payout_yen, popularity, status, provenance.

## 勾配ブースティング入口

`python data/haruq_atlas/build_rider_matrix.py --source data/2025/s_class_f1_all_parts/2025_q1 --out /tmp/atlas`

--source は races.csv, entries.csv, results.csv（.csv.gzも可）が揃う正規ソースを明示して繰り返せる。出力 features.csv.gz / labels.csv.gz。1行1選手、race_id+car_noで照合、同一レース内の相対スコアと順位、明示した特徴量のみを作る。着順・払戻・確定オッズは独立。矛盾する重複は停止し、欠損を0に変換しない。標準的1〜3着と出走者集合が一致しないものは除外。レース種別が明確に男子対象と判定できないものも除外する。この入口は一部スキーマに対応する初版であり、全アーカイブ統合・全期間の行数確認・復号・学習は未実施。

学習時は race_id/car_no/date を識別または時系列分割にのみ使い、カテゴリをCatBoost等に明示。ランダムな選手行分割をせず時系列かつレース単位で分割する。過去カードの取得時点は発走前のスナップショットと証明されていないため、フィールドは候補であって本番利用前に時点監査を通す。履歴特徴量は当該レースより前の記録のみで計算。予測印・外部評価・確定オッズは独立モデルから除外し、確定オッズは事後の市場評価専用とする。

代表サンプル: 2025-01-01 伊東F1 8R, 9R、14選手で出力テスト済み。各レースの1/2/3着ラベル各1件を確認。

## 正式な暗号化フルレースソース（2026-12-31更新）

`full_archive_index.json` : 23か月の検証済み原本索引、11月全日ファイルの実ハッシュとアセットID。原本をコピー・公開しない参照型統合。
`import_full_archive.py` : 認証された GitHub API から索引・日別原本を取得し SHA-256 と race_id を照合する。秘密鍵は所有者のオフライン環境に保持する。ローカルの復号出力はGit作業ツリー外の0700ディレクトリに限定。

```bash
# GitHub CLIに正規ログイン済みの環境で暗号化原本の照合（秘密鍵不要）
python data/haruq_atlas/import_full_archive.py --month 2026-11 --verify-only
# 所有者の鍵があるローカル環境でのみ実行
python data/haruq_atlas/import_full_archive.py --month 2026-11 \
  --key /private/recipient-key.pem --cert /private/recipient-cert.pem \
  --out /private/atlas-export
python data/haruq_atlas/build_rider_matrix.py \
  --source /private/atlas-export/2026-11 --out /private/atlas-training
```

出力はフルレコードJSONL（全券種確定オッズを含む）・race/entry/result/payout CSV。予測用行列と結果は既存の変換器で分離。選手履歴は未結合、時点検証は未完了。復号鍵が利用できない環境では実データの復号と学習を行ったと主張しない。

未取得117Rの再取得は `recover_november.py` が元の失敗台帳の race_id だけを対象にし、成功分を既存のドラフトリリース内の追加暗号化ファイルと監査台帳として追記する。既存の1,931Rを再取得・上書きしない。インポートは追加台帳のID重複、元の失敗対象への所属、ハッシュを検証してから取り込む。

## 11月の秘密鍵不要データ（再取得）

暗号化原本の索引・整合性検証は、学習可能な現物の取得とは異なる。別経路で公開出走表、ライン予想、全選手着順、払戻を収集し、`readable/2026-11/2026-11-DD/` に日別の races.csv.gz / entries.csv.gz / results.csv.gz / payouts.csv.gz / summary.json としてコミットする。秘密鍵・復号処理は不要。公開ソースの明示的なアクセス拒否・レート制限で停止する。取得済み日・成功したrace_idを再取得しない。未取得、非標準着順、ライン欠損、女子除外を区別する。

[GitHub Actions](https://github.com/yuhevita-wq/keirin-market-analysis-/actions/workflows/haruq-atlas-november-readable.yml) が収集・監査し、`readable/2026-11/coverage.json` と `readable/2026-11/training/{features,labels}.csv.gz` を生成する。完了日は台帳による実測値のみ。11月全日が埋まるまで完了扱いしない。公開カード等の再取得であり、暗号化された7券種確定オッズはこの経路に含めず、暗号化原本を変更しない。発走前時点の監査とCORE学習は別工程。

## 2026年12月・2027年1月の統合（2027-01-02確認）

- `readable/2026-12/coverage.json`：男子1,896R、13,530出走・着順行、ライン1,892R、払戻17,114行、標準1〜3着1,880R。
- 2026-12-24/25は収集台帳上43件未取得（競輪システム障害の既知の期間）。取得した結果を捏造しない。12/26〜31は収録済み。
- `readable/2027-01/coverage.json`：1月1日男子84R・581出走行。毎日自動収集。
- `core_feed/index.json` は12月・1月の日別データ（1,980R）を参照。CORE 1.1 の日次同期入力。学習済みモデル重みは変更しない。
- これらの日別公開カード・結果・払戻には全組番の確定オッズは含まれない。全7券種確定オッズ付きの原本の収集・検証・登録は別途実施し、最新の検証済み範囲は `full_archive_index.json` に記録する。
