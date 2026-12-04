"""Public market-data endpoints. Both venues speak the same Binance protocol.

Note: binance.com geo-blocks US IP addresses (HTTP 451). From the US use
``binanceus``; elsewhere ``binance`` has far deeper books.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Venue:
    name: str
    rest: str
    ws: str
    taker_fee_bps: float  # default per-side taker cost; check your fee tier and override with --fee-bps

    def snapshot_url(self, symbol: str, limit: int = 1000) -> str:
        return f"{self.rest}/api/v3/depth?symbol={symbol.upper()}&limit={limit}"

    def stream_url(self, symbol: str) -> str:
        s = symbol.lower()
        return f"{self.ws}/stream?streams={s}@depth@100ms/{s}@aggTrade"


VENUES = {
    "binance": Venue("binance", "https://api.binance.com", "wss://stream.binance.com:9443", 10.0),
    "binanceus": Venue("binanceus", "https://api.binance.us", "wss://stream.binance.us:9443", 10.0),
}


def get_venue(name: str) -> Venue:
    try:
        return VENUES[name]
    except KeyError:
        raise SystemExit(f"unknown venue {name!r}; choose from {sorted(VENUES)}") from None
