# 15学術理論・半期評価
独立研究。既存三本柱・公開アプリ・競輪統合データに変更を加えない。
固定原本：競輪統合データ83,593R。2021–22年の偏った収録は今回使わない。2023年モデル学習、2024年確率較正（2025年以降はROIで最適化しない）。2025年1–6月・7–12月・2026年1–6月を主評価。2026年7–9月・疎な10月は参考のみ。2023–24年の役割分割は実装上の選択。完全未知期間ではない。
15種類+市場3連単からの射影対照。全7券種。ただし枠券は9車で実際に発売された場合のみ。原本のレース数・期間別券種件数と照合。すべて確定オッズによる仮想検証。事前運用の利益は保証されない。
## 数式と原理
- HodgeRank: Jiang et al. 2011, https://arxiv.org/abs/0811.1067 — 2023年の順位から対比較辺流、重み付きグラフLaplacian最小二乗、縮小した循環残差。競輪用の逐次選択への適用。
- Ising: Schneidman et al. 2006, https://www.nature.com/articles/nature04701 — 3人固定の外部場＋ペア結合、全組番の条件付き尤度で学習。市場3連単を基準とした補正。
- k-DPP: Kulesza & Taskar 2011, https://proceedings.mlr.press/r9/kulesza11a.html — RBF PSD kernel、3人集合の行列式と市場入着周辺確率の品質項、集合内の順序は市場条件付分布。帯域を2023年の対数損失で選択。
- Blade-Chest: Chen & Joachims 2016, https://www.cs.cornell.edu/people/tj/publications/chen_joachims_16b.pdf — 低次元の反対称内積を持つ対比較ロジットを最適化、逐次選択に射影。
- Shin: Shin 1993、https://link.springer.com/article/10.1007/s10479-022-04722-3 — 排他的券種の逆オッズから方程式の根を探索。ワイドは排他的でないので3連単から射影。非オーバーラウンド/根なしは基準への明示フォールバック。
- Rank Centrality: Negahban et al., https://arxiv.org/abs/1209.1688 — 対比較のMarkov chainの定常分布、テレポート付き。逐次選択に使用。
- TrueSkill: Herbrich et al., https://www.microsoft.com/en-us/research/publication/trueskilltm-a-bayesian-skill-rating-system/ — 公開Python trueskillの全順位更新。2023年のみ更新、事後能力と分散から固定Sobol標本で上位3人分布。未登場者は事前分布。
- Mallows: Mallows 1957, Non-null ranking models — 市場1着周辺確率による中心順位、Kendall距離の上位3着周辺分布、2023年尤度で濃度選択。
- CDM: Seshadri et al. 2019, https://proceedings.mlr.press/v97/seshadri19a.html — 選手属性と相手集合の相互作用を逐次3着選択として尤度学習。実際の既出着順は訓練時の条件のみに使用し、予測時は全組番。
- Dirichlet calibration: Kull et al. 2019, https://arxiv.org/abs/1910.12656 — 場ごとの組番数が変わるため、確率順位ビンで共有する制約付きW log(p)+b（原論文の完全自由行列ではない）。
- Information projection / IPF: 全券種の周辺分布が矛盾する場合のKL目的、latent joint EM反復16回。厳密な最適輸送や整合の保証ではない。周辺残差を記録。
- Yager evidence rule: Yager 1987, On the Dempster-Shafer framework and new combination rules — 各市場を単集合＋無知のmass、衝突を無知へ戻しpignisticに配分。相互依存する証拠を独立と仮定することの限界を明示。
- Sparsemax: Martins & Astudillo 2016, https://proceedings.mlr.press/v48/martins16.html — 市場ログ確率の単体射影、尤度による温度選択、数値安定の1e-4混合。
- DMA: Raftery et al. 2010, https://stat.uw.edu/research/preprints/tech-report/online-prediction-under-model-uncertainty-dynamic-model-averaging — 固定5専門モデル、過去の日の平均対数尤度と忘却係数で更新。DMAのみ事前指定のprequential方式（当日の結果は同日の予測へ不使用）。
- DRO: 月グループの損失に対するentropic worst-group objective、月間移動に対するロバストなmarket-offsetモデル。Wasserstein DROの厳密な再現ではない。
- 対照: market_projection_control, 3連単市場の周辺射影、直接市場と比較。
## 評価
2024年の対数損失のみで直接市場と各理論の確率分布を混合する比率(0,.25,.5,.75,1)を選定。元理論単独と較正版を併記。予測確率×下限オッズの固定閾値0,.75,.85,.95,1,1.05,1.1,1.2,1.35,1.5,2で過去の発生率、参加率、回収率を集計。購入推奨ではなく過去比較。点数上限なし。ワイド実的中3組・下限オッズ・実払戻。市場確率は逆オッズを正規化したproxyで真の確率ではない。
主評価3期間すべてで回収率75%超かつ実的中/市場期待的中>1を点推定の候補とする。100%超は別項目。日単位クラスタ近似・多重比較補正した下限を別に報告する。少数データ、最適化未収束、2024較正の市場混合比0は採用根拠にしない。第4期は合否判定に入れない。過去期間の再利用による選択バイアス、確定オッズの制約、複合選手IDの同名・表記変動、対象外レースの偏りを明記。
