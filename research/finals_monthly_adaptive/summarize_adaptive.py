"""Render GitHub's job summary from the actual chronological ledger output."""
import json
from pathlib import Path
import sys

m=json.loads(Path(sys.argv[1]).read_text())
print("# 決勝戦の月次適応学習")
print()
print("2025年7〜12月を初期校正に使用。2026年1月〜12月6日を月順に照合。確定払戻を全額集計。")
for k,d in m["modes"].items():
    print(f"\n## {k}\n")
    print("| 方式 | レース数 | 的中 | 投資 | 払戻 | 収支 | 回収率 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name,r in d["overall"].items():
        print(f"| {name} | {r['races']} | {r['hits']} | {r['stake']:,} | {r['payout']:,} | {r['profit']:+,} | {r['roi']:.2f}% |")
    print("\n| 月 | レース数 | 固定方式 | 適応方式 | 前月までの成績で選んだ更新方法 |")
    print("|---|---:|---:|---:|---|")
    for month,value in d["by_month"].items():
        rs=value["results"]
        print(f"| {month} | {rs['frozen']['races']} | {rs['frozen']['roi']:.2f}% | {rs['online_selector']['roi']:.2f}% | {value['rule']} |")
