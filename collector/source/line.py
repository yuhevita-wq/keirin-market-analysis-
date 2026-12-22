from __future__ import annotations

import argparse
import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup, Tag
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

USER_AGENT = (
    "Mozilla/5.0 (compatible; keirin-market-analysis/0.1; "
    "+https://github.com/yuhevita-wq/keirin-market-analysis-)"
)
LINE_LABEL = "並び予想"
LINE_SOURCE_LABEL = "楽天Kドリームス 並び予想"


class LineFormationError(RuntimeError):
    pass


def normalize_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        status=5,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "ja,en;q=0.8"})
    return session


def fetch_html(session: requests.Session, url: str, timeout: float = 30.0) -> str:
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    if not response.encoding or response.encoding.lower() == "iso-8859-1":
        response.encoding = response.apparent_encoding
    return response.text


def find_line_container(soup: BeautifulSoup) -> Tag | None:
    for dl in soup.select("dl.racecard_footer-contents"):
        dt = dl.find("dt", recursive=False)
        if dt is None or normalize_text(dt.get_text(" ", strip=True)) != LINE_LABEL:
            continue
        dd = dl.find("dd", recursive=False)
        if dd is None:
            continue
        container = dd.select_one("div.line_position")
        if container is not None:
            return container
    return None


def extract_provider(soup: BeautifulSoup) -> str:
    for dl in soup.select("dl.tipster"):
        children = list(dl.find_all(["dt", "dd"], recursive=False))
        for index, node in enumerate(children):
            if node.name != "dt":
                continue
            if normalize_text(node.get_text(" ", strip=True)) != "並び提供：":
                continue
            for later in children[index + 1 :]:
                if later.name == "dd":
                    return normalize_text(later.get_text(" ", strip=True))
    return ""


def parse_line_formation_html(html: str) -> dict[str, object]:
    """Parse KDreams' published '並び予想'.

    Returns status='not_published' when the page does not publish a line forecast.
    A published but malformed/duplicated formation raises LineFormationError so it
    cannot silently become missing data.
    """
    soup = html if isinstance(html, BeautifulSoup) else BeautifulSoup(html, "lxml")
    container = find_line_container(soup)
    provider = extract_provider(soup)
    if container is None:
        return {
            "status": "not_published",
            "formation": "",
            "provider": provider,
            "groups": [],
            "riders": {},
        }

    groups: list[list[dict[str, object]]] = []
    current: list[dict[str, object]] = []

    def flush() -> None:
        nonlocal current
        if current:
            groups.append(current)
            current = []

    for icon in container.find_all(recursive=False):
        if icon.name!='span' or 'icon_p' not in icon.get('class',[]):
            raise LineFormationError('不明な区切り')
        if 'space' in icon.get('class',[]) and icon.get_text(strip=True):
            raise LineFormationError('区切りに車番あり')
        classes = set(icon.get("class", []))
        if "space" in classes:
            flush()
            continue

        nested = icon.find_all("span", recursive=False)
        car_no: int | None = None
        role = ""
        for node in nested:
            text = normalize_text(node.get_text(" ", strip=True))
            if re.fullmatch(r"[1-9]", text):
                if car_no is not None:raise LineFormationError('同じ位置に複数の車番')
                car_no = int(text)
                icons=[s for s in node.get('class',[]) if re.fullmatch('p00[1-9]',s)]
                if icons and icons != ['p00'+text]:raise LineFormationError('車番アイコン不一致')
            elif text and text != "←":
                role = text

        if car_no is None and normalize_text(icon.get_text(strip=True))!='←':
            raise LineFormationError('車番・区切りが不明')
        if car_no is not None:
            current.append({"car_no": car_no, "role": role})

    flush()
    if not groups:
        raise LineFormationError("line container exists but no rider groups were parsed")

    seen: set[int] = set()
    riders: dict[int, dict[str, object]] = {}
    for line_id, group in enumerate(groups, start=1):
        for position, rider in enumerate(group, start=1):
            car_no = int(rider["car_no"])
            if car_no in seen:
                raise LineFormationError(f"duplicate car number in line formation: {car_no}")
            seen.add(car_no)
            riders[car_no] = {
                "line_id": line_id,
                "line_position": position,
                "line_size": len(group),
                "line_role": str(rider.get("role", "")),
            }

    formation = "/".join(
        "-".join(str(int(rider["car_no"])) for rider in group)
        for group in groups
    )
    return {
        "status": "published",
        "formation": formation,
        "provider": provider,
        "groups": groups,
        "riders": riders,
    }




def checked_lines(parsed, entries, comments):
    """Preserve the published groups; never reconstruct by entry number."""
    if parsed['status'] != 'published':
        raise LineFormationError('並び未掲載')
    lines=[]
    for group in parsed['groups']:
        if not group or any('競' in item['role'] for item in group):
            raise LineFormationError('競り・位置未確認')
        lines.append([int(item['car_no']) for item in group])
    cars=[n for g in lines for n in g]
    if len(cars)!=len(set(cars)) or sorted(cars)!=sorted(entries):
        raise LineFormationError('車番の重複・不足')
    names={}
    for k,entry in entries.items():
        parts=entry['player_name'].split()
        if len(parts)>=2:names.setdefault(parts[0],[]).append(k)
    for g in lines:
        for j,k in enumerate(g):
            phrase=re.sub(r'[。．.\s]+','',comments.get(k,''))
            if '単騎' in phrase and len(g)>1:
                raise LineFormationError(f'{k}番の単騎コメントと掲載図が不一致')
            match=re.fullmatch(r'(.+?)(?:君|選手|さん)(?:へ|に|マーク|の番手|に付く)?',phrase)
            if match:
                candidates=names.get(match[1],[])
                if len(candidates)==1 and (not j or g[j-1]!=candidates[0]):
                    raise LineFormationError(f'{k}番の連係コメントと掲載図が不一致')
    return lines

def read_card_lines(soup, rows):
    comments={}
    for cell in soup.select('td.comment'):
        tr=cell.find_parent('tr')
        num=tr.select_one('td.num') if tr else None
        if num and re.fullmatch('[1-9]',num.get_text(strip=True)):
            comments[int(num.get_text(strip=True))]=normalize_text(cell.get_text(' ',strip=True))
    out=dict(lines=[],line_comments=comments,line_provider=extract_provider(soup))
    try:
        entries={int(r['car_no']):r for r in rows}
        if len(entries)!=len(rows):raise LineFormationError('出走表の車番が重複')
        parsed=parse_line_formation_html(soup)
        out['lines']=checked_lines(parsed,entries,comments)
        out['line_status']='published'
    except LineFormationError as exc:
        out.update(line_status='hold',line_issue=str(exc) if not str(exc).isascii() else '掲載図の読み取り異常')
    except Exception:
        out.update(line_status='hold',line_issue='ライン未確認')
    return out
