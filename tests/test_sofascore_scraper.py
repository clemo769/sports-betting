from bs4 import BeautifulSoup
from pytest import MonkeyPatch

from src.scrapers import sofascore_scraper


def test_match_list_skips_non_string_href(monkeypatch: MonkeyPatch) -> None:
    scraper = sofascore_scraper.SofaScoreScraper(rate_limit_sec=0)
    html = '<a href="/match/ /other">Example</a>'

    def fake_get(_url: str) -> str:
        return html

    def fake_soup(value: str, parser: str) -> BeautifulSoup:
        return BeautifulSoup(value, parser, multi_valued_attributes={"a": ["href"]})

    monkeypatch.setattr(scraper, "_get", fake_get)
    monkeypatch.setattr(sofascore_scraper, "BeautifulSoup", fake_soup)

    assert scraper.fetch_match_list("league", "season") == []
